# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/predict_seg.py (SHA-256 fec7af6bae3bdfde310e2ad0546b18fda713fa7c6490aced44cc5f61b8193524)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (2 occurrence(s)); everything else is unchanged.


import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import csv
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import yaml

from ultralytics import YOLO


# ============================================================
# 1. 路径配置
# ============================================================

ROOT = Path(os.environ.get("IVIEW_DATA_ROOT", "."))

# 修改为实际训练好的权重路径
WEIGHTS = ROOT / (
    os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "runs/segment/runs/segment_20261123_organelle7_instance/yolo26m_1280/scheme_B_yolo26m_1280/weights/best.pt")
)

# 数据集路径
DATA_ROOT = ROOT / "20261123_organelle7_instance"

# 测试集图片和真实标签
IMAGE_DIR = DATA_ROOT / "images/test"
LABEL_DIR = DATA_ROOT / "labels/test"

# 输出目录
OUTPUT_DIR = ROOT / (
    "runs/predict_organelle7/test_compare_metrics"
)


# ============================================================
# 2. 推理参数
# ============================================================

IMGSZ = 1280
DEVICE = 0
MAX_DET = 500

# NMS IoU阈值
NMS_IOU = 0.7

# 默认置信度
DEFAULT_CONF = 0.1

# 每个类别独立设置置信度
CLASS_CONF = {
    "chloroplast": 0.5,
    "mitochondria": 0.5,
    "nucleus": 0.5,
    "starch_granule": 0.5,
    "thylakoid": 0.5,
    "endoplasmic_reticulum": 0.3,
    "plastoglobule": 0.5,
}

# None表示预测全部类别
TARGET_CLASSES = None

# 只分析内质网时：
# TARGET_CLASSES = ["endoplasmic_reticulum"]

# 分析多个类别时：
# TARGET_CLASSES = [
#     "mitochondria",
#     "endoplasmic_reticulum"
# ]


# ============================================================
# 3. 评价参数
# ============================================================

# Mask IoU达到该阈值才算正确预测
EVAL_IOU = 0.50

# 保存逐张图像、逐类别的评价信息
SAVE_IMAGE_METRICS = True

# 是否跳过缺少真实TXT的图像
# False：直接报错，避免影响测试集评价
# True：跳过，并记录到报告
SKIP_MISSING_LABEL = False


# ============================================================
# 4. 可视化参数
# ============================================================

ALPHA = 0.35

SHOW_LABELS = True
SHOW_CONF = True
SHOW_CONTOUR = True

LINE_WIDTH = 2
FONT_SCALE_FACTOR = 1.0

# 是否使用类别缩写
USE_SHORT_NAMES = False

# 是否在图像上显示TP、FP、FN
SHOW_METRICS_ON_IMAGE = True

# 左右图片分隔线宽度
SEPARATOR_WIDTH = 15

# 输出格式
OUTPUT_EXT = ".jpg"
JPEG_QUALITY = 98

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}


# ============================================================
# 5. 类别颜色及缩写
# ============================================================

# OpenCV使用BGR颜色顺序
CLASS_COLORS = {
    "cell_wall": (80, 180, 180),
    "chloroplast": (60, 200, 60),
    "mitochondria": (255, 210, 0),
    "nucleus": (60, 60, 255),
    "starch_granule": (0, 190, 255),
    "thylakoid": (255, 100, 60),
    "endoplasmic_reticulum": (220, 80, 220),
    "plastoglobule": (0, 130, 255),
}

SHORT_NAMES = {
    "cell_wall": "CW",
    "chloroplast": "Chl",
    "mitochondria": "Mito",
    "nucleus": "Nucleus",
    "starch_granule": "Starch",
    "thylakoid": "Thylakoid",
    "endoplasmic_reticulum": "ER",
    "plastoglobule": "PG",
}


# ============================================================
# 6. 工具函数
# ============================================================

def normalize_names(names):

    if isinstance(names, list):
        return dict(enumerate(names))

    return {
        int(k): str(v)
        for k, v in names.items()
    }


def get_class_conf(class_name):

    return CLASS_CONF.get(
        class_name,
        DEFAULT_CONF
    )


def safe_divide(numerator, denominator):

    if denominator == 0:
        return None

    return numerator / denominator


def rounded(value):

    if value is None:
        return ""

    return round(value, 6)


def save_csv(path, rows):

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV已保存: {path}")


# ============================================================
# 7. 将完整Mask转换为局部Mask
# ============================================================

def compact_mask(mask, class_id, confidence=None):

    mask = np.ascontiguousarray(
        mask,
        dtype=np.uint8
    )

    x, y, w, h = cv2.boundingRect(mask)

    if w == 0 or h == 0:

        return {
            "class_id": class_id,
            "confidence": confidence,
            "bbox": (0, 0, 0, 0),
            "mask": np.zeros(
                (0, 0),
                dtype=bool
            ),
            "area": 0
        }

    local_mask = mask[
        y:y + h,
        x:x + w
    ].astype(bool)

    area = int(
        np.count_nonzero(local_mask)
    )

    return {
        "class_id": class_id,
        "confidence": confidence,
        "bbox": (x, y, x + w, y + h),
        "mask": local_mask,
        "area": area
    }


# ============================================================
# 8. 读取真实YOLO分割标签
# ============================================================

def read_ground_truth(
    label_path,
    width,
    height,
    names,
    target_ids
):

    objects = []

    if not label_path.is_file():

        raise FileNotFoundError(label_path)

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line_number, line in enumerate(lines, 1):

        parts = line.strip().split()

        if not parts:
            continue

        # YOLO实例分割格式：
        # class_id x1 y1 x2 y2 x3 y3 ...
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:

            raise ValueError(
                f"非法分割标签: "
                f"{label_path}:{line_number}"
            )

        class_id = int(parts[0])

        if class_id not in names:

            raise ValueError(
                f"非法类别ID: {class_id}"
            )

        if (
            target_ids is not None
            and class_id not in target_ids
        ):
            continue

        points = np.asarray(
            parts[1:],
            dtype=np.float64
        ).reshape(-1, 2)

        # 检查坐标
        if (
            not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points > 1)
        ):

            raise ValueError(
                f"非法多边形坐标: "
                f"{label_path}:{line_number}"
            )

        # 恢复到原始图像像素坐标
        points[:, 0] *= width
        points[:, 1] *= height

        points = np.rint(points)

        points[:, 0] = np.clip(
            points[:, 0], 0, width - 1
        )

        points[:, 1] = np.clip(
            points[:, 1], 0, height - 1
        )

        points = points.astype(np.int32)

        if (
            len(np.unique(points, axis=0)) < 3
            or cv2.contourArea(points) <= 0
        ):

            raise ValueError(
                f"无效真实多边形: "
                f"{label_path}:{line_number}"
            )

        # 只创建实例所在区域的局部Mask
        x, y, w, h = cv2.boundingRect(points)

        local_mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        local_points = points.copy()

        local_points[:, 0] -= x
        local_points[:, 1] -= y

        cv2.fillPoly(
            local_mask,
            [local_points],
            color=1
        )

        local_mask = local_mask.astype(bool)

        area = int(
            np.count_nonzero(local_mask)
        )

        objects.append({
            "class_id": class_id,
            "confidence": None,
            "bbox": (
                x, y,
                x + w, y + h
            ),
            "mask": local_mask,
            "area": area
        })

    return objects


# ============================================================
# 9. 获取预测Mask并按类别置信度过滤
# ============================================================

def get_prediction_objects(result, names):

    objects = []

    if result.boxes is None:
        return objects

    if len(result.boxes) == 0:
        return objects

    if result.masks is None:

        raise RuntimeError(
            "模型存在检测框但没有Mask，"
            "请确认加载的是实例分割模型"
        )

    class_ids = result.boxes.cls.cpu().numpy()

    confidences = result.boxes.conf.cpu().numpy()

    masks = result.masks.data

    if len(masks) != len(class_ids):

        raise ValueError(
            "预测Mask数量与类别数量不一致"
        )

    height, width = result.orig_img.shape[:2]

    for i, (class_id, confidence) in enumerate(
        zip(class_ids, confidences)
    ):

        class_id = int(class_id)
        confidence = float(confidence)

        class_name = names[class_id]

        # 获取该类别独立的置信度阈值
        threshold = get_class_conf(
            class_name
        )

        if confidence < threshold:
            continue

        # 逐个Mask转移到CPU，减少额外内存占用
        mask = (
            masks[i]
            .detach()
            .cpu()
            .numpy()
        )

        mask = (
            mask > 0.5
        ).astype(np.uint8)

        # retina_masks=True时应为原始图像尺寸
        if mask.shape != (height, width):

            raise ValueError(
                f"预测Mask尺寸异常: {mask.shape}, "
                f"图像尺寸: {(height, width)}"
            )

        # 转换为局部Mask，减少后续评价内存
        obj = compact_mask(
            mask=mask,
            class_id=class_id,
            confidence=confidence
        )

        objects.append(obj)

    return objects


# ============================================================
# 10. 计算两个实例的Mask IoU
# ============================================================

def calculate_mask_iou(obj1, obj2):

    if obj1["area"] == 0 or obj2["area"] == 0:
        return 0.0

    ax1, ay1, ax2, ay2 = obj1["bbox"]
    bx1, by1, bx2, by2 = obj2["bbox"]

    # 两个实例包围框的交集区域
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    # 完全不重叠
    if x2 <= x1 or y2 <= y1:
        return 0.0

    # 提取对应局部Mask
    mask1 = obj1["mask"][
        y1 - ay1:y2 - ay1,
        x1 - ax1:x2 - ax1
    ]

    mask2 = obj2["mask"][
        y1 - by1:y2 - by1,
        x1 - bx1:x2 - bx1
    ]

    intersection = int(
        np.count_nonzero(mask1 & mask2)
    )

    union = (
        obj1["area"]
        + obj2["area"]
        - intersection
    )

    if union == 0:
        return 0.0

    return intersection / union


# ============================================================
# 11. 对单张图像进行实例分割评价
# ============================================================

def evaluate_image(
    pred_objects,
    gt_objects,
    names,
    active_names
):

    image_stats = {
        name: Counter()
        for name in active_names
    }

    for class_id, class_name in names.items():

        if class_name not in active_names:
            continue

        preds = [
            obj
            for obj in pred_objects
            if obj["class_id"] == class_id
        ]

        gts = [
            obj
            for obj in gt_objects
            if obj["class_id"] == class_id
        ]

        # 高置信度实例优先进行匹配
        preds.sort(
            key=lambda obj: obj["confidence"],
            reverse=True
        )

        matched_gt = set()

        tp = 0
        fp = 0

        iou_sum = 0.0
        dice_sum = 0.0

        for pred in preds:

            best_iou = 0.0
            best_gt_index = -1

            for gt_index, gt in enumerate(gts):

                # 每个真实实例只能匹配一次
                if gt_index in matched_gt:
                    continue

                iou = calculate_mask_iou(
                    pred,
                    gt
                )

                if iou > best_iou:

                    best_iou = iou
                    best_gt_index = gt_index

            # 匹配成功：类别一致且Mask IoU达标
            if (
                best_gt_index >= 0
                and best_iou >= EVAL_IOU
            ):

                tp += 1

                matched_gt.add(
                    best_gt_index
                )

                iou_sum += best_iou

                dice = (
                    2 * best_iou
                    / (1 + best_iou)
                )

                dice_sum += dice

            else:

                fp += 1

        fn = len(gts) - tp

        image_stats[class_name].update({
            "gt": len(gts),
            "pred": len(preds),
            "tp": tp,
            "fp": fp,
            "fn": fn,

            "iou_sum": iou_sum,
            "dice_sum": dice_sum,

            # 当前图像绝对计数误差
            "abs_count_error": abs(
                len(preds) - len(gts)
            ),

            "evaluated_images": 1
        })

    return image_stats


# ============================================================
# 12. 计算各项评价指标
# ============================================================

def calculate_metrics(class_name, stats):

    tp = int(stats["tp"])
    fp = int(stats["fp"])
    fn = int(stats["fn"])

    gt = int(stats["gt"])
    pred = int(stats["pred"])

    evaluated_images = int(
        stats["evaluated_images"]
    )

    # 精确率
    precision = safe_divide(
        tp,
        tp + fp
    )

    # 召回率
    recall = safe_divide(
        tp,
        tp + fn
    )

    # F1-score
    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    # 实例级Jaccard
    # 不等于像素级Mask IoU
    instance_jaccard = safe_divide(
        tp,
        tp + fp + fn
    )

    # 成功匹配实例的平均Mask IoU
    mean_iou = safe_divide(
        stats["iou_sum"],
        tp
    )

    # 成功匹配实例的平均Dice
    mean_dice = safe_divide(
        stats["dice_sum"],
        tp
    )

    # 净计数误差
    count_error = pred - gt

    # 整个数据集计数相对误差
    abs_count_error_rate = safe_divide(
        abs(pred - gt),
        gt
    )

    # 逐张图像平均绝对计数误差
    count_mae = safe_divide(
        stats["abs_count_error"],
        evaluated_images
    )

    return {
        "class_name": class_name,

        "conf_threshold": get_class_conf(
            class_name
        ),

        "iou_threshold": EVAL_IOU,

        "evaluated_images": evaluated_images,

        "gt_count": gt,
        "pred_count": pred,

        "TP": tp,
        "FP": fp,
        "FN": fn,

        "precision": rounded(precision),
        "recall": rounded(recall),
        "f1_score": rounded(f1),

        "instance_jaccard": rounded(
            instance_jaccard
        ),

        "mean_mask_iou": rounded(mean_iou),
        "mean_dice": rounded(mean_dice),

        "count_error": count_error,

        "abs_count_error_rate": rounded(
            abs_count_error_rate
        ),

        "count_mae_per_image": rounded(
            count_mae
        )
    }


# ============================================================
# 13. 绘制类别文字
# ============================================================

def draw_text(image, text, x, y, color):

    height, width = image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = (
        max(0.5, width / 3000)
        * FONT_SCALE_FACTOR
    )

    thickness = max(
        1,
        round(font_scale)
    )

    (tw, th), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    padding = 4

    x = max(
        0,
        min(
            x,
            width - tw - padding * 2
        )
    )

    y = max(
        th + padding * 2,
        min(
            y,
            height - baseline - padding
        )
    )

    # 标签背景颜色
    cv2.rectangle(
        image,
        (x, y - th - padding * 2),
        (
            x + tw + padding * 2,
            y + baseline
        ),
        color,
        -1
    )

    brightness = (
        0.114 * color[0]
        + 0.587 * color[1]
        + 0.299 * color[2]
    )

    text_color = (
        (0, 0, 0)
        if brightness > 160
        else (255, 255, 255)
    )

    cv2.putText(
        image,
        text,
        (x + padding, y - padding),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# 14. 绘制Mask及标签
# ============================================================

def draw_objects(image, objects, names):

    overlay = image.copy()

    annotations = []

    # 大目标先绘制，小目标后绘制
    objects = sorted(
        objects,
        key=lambda obj: obj["area"],
        reverse=True
    )

    for obj in objects:

        if obj["area"] == 0:
            continue

        class_id = obj["class_id"]
        class_name = names[class_id]

        confidence = obj["confidence"]

        color = CLASS_COLORS.get(
            class_name,
            (200, 200, 200)
        )

        x1, y1, x2, y2 = obj["bbox"]

        mask = obj["mask"]

        # 在局部区域内填充颜色
        roi = overlay[
            y1:y2,
            x1:x2
        ]

        roi[mask] = color

        # 获取轮廓，包括内部孔洞
        contours = []

        if SHOW_CONTOUR:

            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # 将局部轮廓恢复到原始坐标
            offset = np.array(
                [[[x1, y1]]],
                dtype=np.int32
            )

            contours = [
                contour + offset
                for contour in contours
            ]

        # 类别名称
        display_name = class_name

        if USE_SHORT_NAMES:

            display_name = SHORT_NAMES.get(
                class_name,
                class_name
            )

        # 预测结果显示置信度
        if (
            SHOW_CONF
            and confidence is not None
        ):

            label = (
                f"{display_name} "
                f"{confidence:.2f}"
            )

        else:

            label = display_name

        annotations.append({
            "contours": contours,
            "color": color,
            "label": label,
            "x": x1,
            "y": y1
        })

    # 半透明Mask叠加
    result = cv2.addWeighted(
        overlay,
        ALPHA,
        image,
        1 - ALPHA,
        0
    )

    # 绘制轮廓
    if SHOW_CONTOUR:

        for item in annotations:

            cv2.drawContours(
                result,
                item["contours"],
                contourIdx=-1,
                color=item["color"],
                thickness=LINE_WIDTH,
                lineType=cv2.LINE_AA
            )

    # 最后绘制文字
    if SHOW_LABELS:

        for item in annotations:

            draw_text(
                result,
                item["label"],
                item["x"],
                item["y"] - 5,
                item["color"]
            )

    return result


# ============================================================
# 15. 添加图像标题
# ============================================================

def add_header(image, title, subtitle=None):

    height, width = image.shape[:2]

    header_height = max(
        90,
        round(width * 0.045)
    )

    canvas = np.full(
        (
            height + header_height,
            width,
            3
        ),
        35,
        dtype=np.uint8
    )

    canvas[header_height:, :] = image

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = max(
        0.8,
        width / 2200
    )

    thickness = max(
        2,
        round(font_scale)
    )

    # 第一行标题
    (tw, th), _ = cv2.getTextSize(
        title,
        font,
        font_scale,
        thickness
    )

    title_y = (
        header_height // 3 + th // 2
        if subtitle
        else (header_height + th) // 2
    )

    cv2.putText(
        canvas,
        title,
        (
            max(0, (width - tw) // 2),
            title_y
        ),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    # 第二行指标
    if subtitle:

        sub_scale = font_scale * 0.7

        (sw, sh), _ = cv2.getTextSize(
            subtitle,
            font,
            sub_scale,
            thickness
        )

        cv2.putText(
            canvas,
            subtitle,
            (
                max(0, (width - sw) // 2),
                header_height * 3 // 4
            ),
            font,
            sub_scale,
            (220, 220, 220),
            thickness,
            cv2.LINE_AA
        )

    return canvas


# ============================================================
# 16. 生成左右对比图
# ============================================================

def create_comparison(
    image,
    pred_objects,
    gt_objects,
    image_stats,
    names
):

    pred_image = draw_objects(
        image,
        pred_objects,
        names
    )

    gt_image = draw_objects(
        image,
        gt_objects,
        names
    )

    tp = sum(
        stats["tp"]
        for stats in image_stats.values()
    )

    fp = sum(
        stats["fp"]
        for stats in image_stats.values()
    )

    fn = sum(
        stats["fn"]
        for stats in image_stats.values()
    )

    precision = safe_divide(
        tp, tp + fp
    )

    recall = safe_divide(
        tp, tp + fn
    )

    precision_text = (
        f"{precision:.3f}"
        if precision is not None
        else "N/A"
    )

    recall_text = (
        f"{recall:.3f}"
        if recall is not None
        else "N/A"
    )

    pred_subtitle = None
    gt_subtitle = None

    if SHOW_METRICS_ON_IMAGE:

        pred_subtitle = (
            f"TP={tp} | FP={fp} | "
            f"Precision={precision_text}"
        )

        gt_subtitle = (
            f"FN={fn} | "
            f"Recall={recall_text}"
        )

    # 左侧预测
    pred_image = add_header(
        pred_image,
        f"Prediction | N = {len(pred_objects)}",
        pred_subtitle
    )

    # 右侧真实标签
    gt_image = add_header(
        gt_image,
        f"Ground Truth | N = {len(gt_objects)}",
        gt_subtitle
    )

    # 白色分隔线
    separator = np.full(
        (
            pred_image.shape[0],
            SEPARATOR_WIDTH,
            3
        ),
        255,
        dtype=np.uint8
    )

    comparison = np.concatenate(
        [
            pred_image,
            separator,
            gt_image
        ],
        axis=1
    )

    return comparison


# ============================================================
# 17. 保存最终评价结果
# ============================================================

def save_final_metrics(
    total_eval_stats,
    image_metrics_rows,
    active_names,
    saved_count,
    skipped_images,
    capped_images
):

    rows = []

    overall = Counter()

    # 各类别统计
    for class_name in active_names:

        stats = total_eval_stats[class_name]

        row = calculate_metrics(
            class_name,
            stats
        )

        rows.append(row)

        overall.update(stats)

    # Micro整体指标的图像数量
    # 避免重复累加不同类别的图像数量
    overall["evaluated_images"] = saved_count

    overall_row = calculate_metrics(
        "ALL_MICRO",
        overall
    )

    overall_row["conf_threshold"] = "per_class"

    rows.append(overall_row)

    # --------------------------------------------------------
    # Macro平均指标
    # 对每个类别赋予相同权重
    # --------------------------------------------------------

    macro_metrics = {}

    metric_keys = [
        "precision",
        "recall",
        "f1_score",
        "instance_jaccard",
        "mean_mask_iou",
        "mean_dice"
    ]

    for key in metric_keys:

        valid_values = [
            row[key]
            for row in rows[:-1]
            if row[key] != ""
        ]

        macro_metrics[key] = (
            round(
                float(np.mean(valid_values)),
                6
            )
            if valid_values
            else ""
        )

    macro_row = {
        key: ""
        for key in rows[0].keys()
    }

    macro_row.update({
        "class_name": "ALL_MACRO",
        "conf_threshold": "per_class",
        "iou_threshold": EVAL_IOU,
        "evaluated_images": saved_count,

        **macro_metrics
    })

    rows.append(macro_row)

    # --------------------------------------------------------
    # 保存类别汇总CSV
    # --------------------------------------------------------

    save_csv(
        OUTPUT_DIR / "class_metrics.csv",
        rows
    )

    # --------------------------------------------------------
    # 保存逐张图像CSV
    # --------------------------------------------------------

    if SAVE_IMAGE_METRICS:

        save_csv(
            OUTPUT_DIR / "image_metrics.csv",
            image_metrics_rows
        )

    # --------------------------------------------------------
    # 生成TXT汇总报告
    # --------------------------------------------------------

    report_lines = []

    report_lines.append("=" * 130)
    report_lines.append("Instance Segmentation Evaluation")
    report_lines.append("=" * 130)

    report_lines.append(
        f"Weights: {WEIGHTS}"
    )

    report_lines.append(
        f"Dataset: {DATA_ROOT}"
    )

    report_lines.append(
        f"Images: {IMAGE_DIR}"
    )

    report_lines.append(
        f"Input size: {IMGSZ}"
    )

    report_lines.append(
        f"Mask IoU threshold: {EVAL_IOU}"
    )

    report_lines.append(
        f"Max detections: {MAX_DET}"
    )

    report_lines.append(
        f"Evaluated images: {saved_count}"
    )

    report_lines.append(
        f"Skipped images: {len(skipped_images)}"
    )

    report_lines.append(
        f"Images reaching max_det: "
        f"{len(capped_images)}"
    )

    report_lines.append("")
    report_lines.append(
        "Class-specific confidence thresholds:"
    )

    for name in active_names:

        report_lines.append(
            f"  {name:30s}: "
            f"{get_class_conf(name):.3f}"
        )

    report_lines.append("")
    report_lines.append("-" * 130)

    header = (
        f"{'Class':28s}"
        f"{'GT':>7s}"
        f"{'Pred':>7s}"
        f"{'TP':>7s}"
        f"{'FP':>7s}"
        f"{'FN':>7s}"
        f"{'Precision':>12s}"
        f"{'Recall':>10s}"
        f"{'F1':>10s}"
        f"{'Mask IoU':>12s}"
        f"{'Dice':>10s}"
    )

    report_lines.append(header)
    report_lines.append("-" * 130)

    def fmt_int(value):

        if value == "":
            return "-"

        return str(value)

    def fmt_float(value):

        if value == "":
            return "N/A"

        return f"{value:.4f}"

    for row in rows:

        line = (
            f"{row['class_name']:28s}"
            f"{fmt_int(row['gt_count']):>7s}"
            f"{fmt_int(row['pred_count']):>7s}"
            f"{fmt_int(row['TP']):>7s}"
            f"{fmt_int(row['FP']):>7s}"
            f"{fmt_int(row['FN']):>7s}"
            f"{fmt_float(row['precision']):>12s}"
            f"{fmt_float(row['recall']):>10s}"
            f"{fmt_float(row['f1_score']):>10s}"
            f"{fmt_float(row['mean_mask_iou']):>12s}"
            f"{fmt_float(row['mean_dice']):>10s}"
        )

        report_lines.append(line)

    report_lines.append("-" * 130)

    report_lines.append("")
    report_lines.append(
        f"Total GT instances: {overall['gt']}"
    )

    report_lines.append(
        f"Total predicted instances: "
        f"{overall['pred']}"
    )

    report_lines.append(
        f"Total TP: {overall['tp']}"
    )

    report_lines.append(
        f"Total FP: {overall['fp']}"
    )

    report_lines.append(
        f"Total FN: {overall['fn']}"
    )

    report_lines.append("")
    report_lines.append(
        "Matching: confidence-ordered greedy "
        "one-to-one matching by Mask IoU."
    )

    report_lines.append(
        "Mean Mask IoU and Dice are calculated "
        "only for matched true positives."
    )

    report_lines.append(
        "Undefined metrics are reported as N/A."
    )

    if skipped_images:

        report_lines.append("")
        report_lines.append("Skipped images:")

        report_lines.extend(
            skipped_images
        )

    if capped_images:

        report_lines.append("")
        report_lines.append(
            "Warning: the following images reached "
            "max_det and predictions may be truncated:"
        )

        report_lines.extend(
            capped_images
        )

    report = "\n".join(report_lines)

    # 保存TXT
    report_path = (
        OUTPUT_DIR
        / "evaluation_summary.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    # 终端打印
    print("\n" + report)

    print(f"\n汇总报告已保存: {report_path}")


# ============================================================
# 18. 主函数
# ============================================================

def main():

    # --------------------------------------------------------
    # 检查输入路径
    # --------------------------------------------------------

    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(LABEL_DIR)

    if not 0 < EVAL_IOU <= 1:

        raise ValueError(
            "EVAL_IOU必须大于0且不超过1"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    print("正在加载模型...")

    model = YOLO(str(WEIGHTS))

    if model.task != "segment":

        raise ValueError(
            f"当前模型任务为 {model.task}，"
            "需要实例分割模型"
        )

    names = normalize_names(
        model.names
    )

    # --------------------------------------------------------
    # 读取真实标签类别配置
    # --------------------------------------------------------

    with open(
        DATA_ROOT / "data.yaml",
        encoding="utf-8"
    ) as f:

        data_cfg = yaml.safe_load(f)

    gt_names = normalize_names(
        data_cfg["names"]
    )

    # 确认模型与真实标注类别顺序完全一致
    if names != gt_names:

        raise ValueError(
            f"模型与真实标签类别不一致！\n"
            f"模型类别: {names}\n"
            f"标签类别: {gt_names}"
        )

    print("\n模型类别:")

    for class_id, class_name in names.items():

        print(
            f"{class_id}: {class_name}"
        )

    # --------------------------------------------------------
    # 筛选需要预测的类别
    # --------------------------------------------------------

    if TARGET_CLASSES is None:

        target_ids = None

        active_names = list(
            names.values()
        )

    else:

        unknown = (
            set(TARGET_CLASSES)
            - set(names.values())
        )

        if unknown:

            raise ValueError(
                f"未知目标类别: {unknown}"
            )

        target_ids = [
            cid
            for cid, name in names.items()
            if name in TARGET_CLASSES
        ]

        active_names = [
            names[cid]
            for cid in target_ids
        ]

    if not active_names:
        raise ValueError("没有需要预测的类别")

    # --------------------------------------------------------
    # 检查类别阈值
    # --------------------------------------------------------

    unknown_conf = (
        set(CLASS_CONF)
        - set(names.values())
    )

    if unknown_conf:

        print(
            f"[WARNING] 以下置信度配置"
            f"不属于当前模型，将忽略: "
            f"{unknown_conf}"
        )

    thresholds = [
        get_class_conf(name)
        for name in active_names
    ]

    if any(
        not 0 < value <= 1
        for value in thresholds
    ):

        raise ValueError(
            "置信度必须大于0且不超过1"
        )

    # 使用所有目标类别中的最低置信度
    global_conf = min(thresholds)

    print("\n" + "=" * 70)
    print("类别置信度设置")
    print("=" * 70)

    for name in active_names:

        print(
            f"{name:30s} "
            f"conf = {get_class_conf(name):.3f}"
        )

    print(
        f"\n全局推理置信度: {global_conf}"
    )

    print(
        f"评价Mask IoU阈值: {EVAL_IOU}"
    )

    # --------------------------------------------------------
    # 获取测试图像
    # --------------------------------------------------------

    images = sorted(
        p
        for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
    )

    if not images:

        raise RuntimeError(
            f"没有找到测试图像: {IMAGE_DIR}"
        )

    # 提前检查真实标签是否存在
    missing_labels = []

    seen_outputs = set()

    for image_path in images:

        relative_path = image_path.relative_to(
            IMAGE_DIR
        )

        label_path = (
            LABEL_DIR
            / relative_path.with_suffix(".txt")
        )

        if not label_path.is_file():

            missing_labels.append(
                str(relative_path)
            )

        output_name = relative_path.with_suffix(
            OUTPUT_EXT
        )

        if output_name in seen_outputs:

            raise ValueError(
                f"输出文件名重复: {output_name}"
            )

        seen_outputs.add(output_name)

    if missing_labels and not SKIP_MISSING_LABEL:

        raise FileNotFoundError(
            f"存在 {len(missing_labels)} 张"
            f"图像缺少真实TXT标签，例如："
            f"\n{missing_labels[:5]}"
        )

    print(
        f"\n测试图像数量: {len(images)}"
    )

    print(
        f"输出目录: {OUTPUT_DIR}"
    )

    # --------------------------------------------------------
    # 初始化累计评价信息
    # --------------------------------------------------------

    total_eval_stats = {
        name: Counter()
        for name in active_names
    }

    image_metrics_rows = []

    skipped_images = []

    capped_images = []

    saved_count = 0

    # ========================================================
    # 19. 逐张图像推理及评价
    # ========================================================

    for index, image_path in enumerate(images, 1):

        relative_path = image_path.relative_to(
            IMAGE_DIR
        )

        label_path = (
            LABEL_DIR
            / relative_path.with_suffix(".txt")
        )

        # 缺少标签时跳过
        if not label_path.is_file():

            skipped_images.append(
                str(relative_path)
            )

            print(
                f"[WARNING] 缺少标签: "
                f"{label_path}"
            )

            continue

        # ----------------------------------------------------
        # 模型推理
        # ----------------------------------------------------

        result = model.predict(
            source=str(image_path),

            imgsz=IMGSZ,

            # 使用最低置信度推理
            conf=global_conf,

            iou=NMS_IOU,
            max_det=MAX_DET,

            device=DEVICE,
            batch=1,

            classes=target_ids,

            # 原始分辨率Mask
            retina_masks=True,

            save=False,
            verbose=False

        )[0]

        # 检查是否达到预测数量上限
        if (
            result.boxes is not None
            and len(result.boxes) >= MAX_DET
        ):

            capped_images.append(
                str(relative_path)
            )

            print(
                f"[WARNING] {image_path.name} "
                f"达到MAX_DET={MAX_DET}"
            )

        # 原始图像
        image = result.orig_img

        height, width = image.shape[:2]

        # ----------------------------------------------------
        # 获取预测实例
        # ----------------------------------------------------

        pred_objects = get_prediction_objects(
            result,
            names
        )

        # 释放完整预测Mask
        # 后续使用CPU局部Mask进行评价和绘图
        del result

        # ----------------------------------------------------
        # 获取真实实例
        # ----------------------------------------------------

        gt_objects = read_ground_truth(
            label_path=label_path,
            width=width,
            height=height,
            names=names,
            target_ids=target_ids
        )

        # ----------------------------------------------------
        # 实例分割评价
        # ----------------------------------------------------

        image_stats = evaluate_image(
            pred_objects=pred_objects,
            gt_objects=gt_objects,
            names=names,
            active_names=active_names
        )

        # ----------------------------------------------------
        # 累计每个类别的评价结果
        # ----------------------------------------------------

        for class_name in active_names:

            stats = image_stats[class_name]

            total_eval_stats[class_name].update(
                stats
            )

            if SAVE_IMAGE_METRICS:

                metrics_row = calculate_metrics(
                    class_name,
                    stats
                )

                image_metrics_rows.append({
                    "image_name": str(relative_path),

                    **metrics_row
                })

        # ----------------------------------------------------
        # 生成预测与真实标注对比图
        # ----------------------------------------------------

        comparison = create_comparison(
            image=image,
            pred_objects=pred_objects,
            gt_objects=gt_objects,
            image_stats=image_stats,
            names=names
        )

        # ----------------------------------------------------
        # 保存对比图
        # ----------------------------------------------------

        output_path = (
            OUTPUT_DIR
            / relative_path.with_suffix(
                OUTPUT_EXT
            )
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        params = []

        if OUTPUT_EXT.lower() in {
            ".jpg", ".jpeg"
        }:

            params = [
                cv2.IMWRITE_JPEG_QUALITY,
                JPEG_QUALITY
            ]

        success = cv2.imwrite(
            str(output_path),
            comparison,
            params
        )

        if not success:

            raise IOError(
                f"保存失败: {output_path}"
            )

        saved_count += 1

        # ----------------------------------------------------
        # 打印当前图像评价信息
        # ----------------------------------------------------

        print(
            f"\n[{index}/{len(images)}] "
            f"{image_path.name}"
        )

        print(
            f"预测实例: {len(pred_objects)} | "
            f"真实实例: {len(gt_objects)}"
        )

        for class_name in active_names:

            stats = image_stats[class_name]

            if (
                stats["gt"] == 0
                and stats["pred"] == 0
            ):
                continue

            row = calculate_metrics(
                class_name,
                stats
            )

            print(
                f"  {class_name:28s} | "
                f"GT={row['gt_count']:4d} | "
                f"Pred={row['pred_count']:4d} | "
                f"TP={row['TP']:4d} | "
                f"FP={row['FP']:4d} | "
                f"FN={row['FN']:4d} | "
                f"F1={row['f1_score']}"
            )

        # 释放当前图像相关变量
        del pred_objects
        del gt_objects
        del comparison
        del image

    # ========================================================
    # 20. 保存整个测试集的评价结果
    # ========================================================

    if saved_count == 0:

        raise RuntimeError(
            "没有成功完成评价的图像"
        )

    save_final_metrics(
        total_eval_stats=total_eval_stats,
        image_metrics_rows=image_metrics_rows,
        active_names=active_names,
        saved_count=saved_count,
        skipped_images=skipped_images,
        capped_images=capped_images
    )

    print("\n" + "=" * 80)
    print("全部预测及评价完成")
    print("=" * 80)

    print(
        f"成功处理图像: {saved_count}"
    )

    print(
        f"跳过图像: {len(skipped_images)}"
    )

    print(
        f"输出目录: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
