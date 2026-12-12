# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/predict_sem.py (SHA-256 f55945c399cd026992e583d6e07d33085863cd3f47045c435cffdfe2831e2f51)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (2 occurrence(s)); everything else is unchanged.


import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import csv
from pathlib import Path
from datetime import datetime
from collections import Counter

import cv2
import numpy as np
import yaml

from PIL import Image
from ultralytics import YOLO


# ============================================================
# 1. 路径配置
# ============================================================

ROOT = Path(os.environ.get("IVIEW_DATA_ROOT", "."))

# 修改为实际训练好的细胞壁语义分割权重
WEIGHTS = ROOT / (
    os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "runs/semantic/runs/semantic/20261123_cell_wall_semantic/20261123_cell_wall_yolo26m_1280/weights/best.pt")
)

# 细胞壁语义分割数据集
DATA_ROOT = ROOT / "20261123_cell_wall_semantic"

# 可以切换为 val
SPLIT = "test"

IMAGE_DIR = DATA_ROOT / "images" / SPLIT
MASK_DIR = DATA_ROOT / "masks" / SPLIT

TIME_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = ROOT / (
    f"runs/predict_cell_wall/{SPLIT}_{TIME_TAG}"
)


# ============================================================
# 2. 推理参数
# ============================================================

IMGSZ = 1280

DEVICE = 0

BATCH = 1

HALF = True

# 细胞壁类别名称
TARGET_CLASS = "cell_wall"

# 背景像素值
BACKGROUND_ID = 0

# 忽略区域像素值
IGNORE_ID = 255

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}


# ============================================================
# 3. 可视化参数
# ============================================================

# OpenCV BGR格式
# 绿色细胞壁
MASK_COLOR = (70, 220, 60)

# Mask不透明度
ALPHA = 0.35

# 是否绘制轮廓
SHOW_CONTOUR = True

LINE_WIDTH = 2

# 是否保存原始预测Mask
# 像素值为0和1
SAVE_RAW_MASK = True

# 是否保存黑白Mask
# 像素值为0和255
SAVE_MASK_PREVIEW = True

# 是否保存误差分布图
SAVE_ERROR_MAP = True

# 是否单独保存预测图和真实标注图
SAVE_SEPARATE_IMAGES = False

# 左右图片分隔线
SEPARATOR_WIDTH = 15

JPEG_QUALITY = 98


# ============================================================
# 4. 工具函数
# ============================================================

def normalize_names(names):

    if isinstance(names, list):

        return dict(enumerate(names))

    return {
        int(k): str(v)
        for k, v in names.items()
    }


def safe_divide(a, b):

    if b == 0:
        return None

    return a / b


def format_metric(value):

    if value is None:
        return "N/A"

    return f"{value:.4f}"


def rounded(value):

    if value is None:
        return None

    return round(float(value), 6)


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


def save_image(path, image):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    params = []

    if path.suffix.lower() in {".jpg", ".jpeg"}:

        params = [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY
        ]

    success = cv2.imwrite(
        str(path),
        image,
        params
    )

    if not success:

        raise IOError(
            f"保存失败: {path}"
        )


# ============================================================
# 5. 读取真实语义分割Mask
# ============================================================

def read_ground_truth(
    mask_path,
    height,
    width,
    wall_id
):

    if not mask_path.is_file():

        raise FileNotFoundError(
            f"缺少真实Mask: {mask_path}"
        )

    # PIL可保留PNG索引类别值
    with Image.open(mask_path) as image:

        gt_mask = np.asarray(image).copy()

    # 必须为单通道类别图
    if gt_mask.ndim != 2:

        raise ValueError(
            f"真实Mask必须为单通道: "
            f"{mask_path}, shape={gt_mask.shape}"
        )

    # 检查原图与Mask尺寸是否一致
    if gt_mask.shape != (height, width):

        raise ValueError(
            f"真实Mask尺寸不一致: {mask_path}\n"
            f"Mask: {gt_mask.shape}\n"
            f"Image: {(height, width)}"
        )

    allowed_values = {
        BACKGROUND_ID,
        wall_id,
        IGNORE_ID
    }

    unique_values = set(
        np.unique(gt_mask).tolist()
    )

    invalid_values = (
        unique_values - allowed_values
    )

    if invalid_values:

        raise ValueError(
            f"真实Mask存在非法像素类别: "
            f"{invalid_values}"
        )

    # 防止误用0/255预览图
    if (
        IGNORE_ID in unique_values
        and wall_id not in unique_values
    ):

        print(
            f"[WARNING] {mask_path.name} "
            "含255像素但没有前景类别，"
            "请确认不是误用了mask_preview"
        )

    # 细胞壁区域
    gt_binary = gt_mask == wall_id

    # 有效评价区域
    valid_mask = gt_mask != IGNORE_ID

    return gt_binary, valid_mask


# ============================================================
# 6. 提取模型预测语义Mask
# ============================================================

def get_prediction_mask(
    result,
    wall_id
):

    semantic_mask = getattr(
        result,
        "semantic_mask",
        None
    )

    if semantic_mask is None:

        raise RuntimeError(
            "预测结果没有semantic_mask。\n"
            "请确认使用YOLO26语义分割模型，"
            "而不是实例分割模型。"
        )

    class_map = semantic_mask.data

    if hasattr(class_map, "detach"):

        class_map = (
            class_map
            .detach()
            .cpu()
            .numpy()
        )

    else:

        class_map = np.asarray(class_map)

    height, width = (
        result.orig_img.shape[:2]
    )

    if class_map.ndim != 2:

        raise ValueError(
            f"预测类别图尺寸异常: "
            f"{class_map.shape}"
        )

    # 官方语义预测通常已恢复到原图尺寸
    if class_map.shape != (height, width):

        raise ValueError(
            f"预测Mask尺寸与原图不一致：\n"
            f"Mask: {class_map.shape}\n"
            f"Image: {(height, width)}"
        )

    unique_values = set(
        np.unique(class_map).tolist()
    )

    invalid_values = unique_values - {
        BACKGROUND_ID,
        wall_id
    }

    if invalid_values:

        raise ValueError(
            f"预测Mask包含意外类别: "
            f"{invalid_values}"
        )

    # 转换为二值细胞壁Mask
    pred_binary = class_map == wall_id

    return pred_binary


# ============================================================
# 7. 计算像素级TP、FP、FN、TN
# ============================================================

def calculate_pixel_stats(
    pred_mask,
    gt_mask,
    valid_mask
):

    tp = np.count_nonzero(
        pred_mask & gt_mask & valid_mask
    )

    fp = np.count_nonzero(
        pred_mask & ~gt_mask & valid_mask
    )

    fn = np.count_nonzero(
        ~pred_mask & gt_mask & valid_mask
    )

    tn = np.count_nonzero(
        ~pred_mask & ~gt_mask & valid_mask
    )

    ignored_pixels = np.count_nonzero(
        ~valid_mask
    )

    return Counter({
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "ignored_pixels": int(ignored_pixels)
    })


# ============================================================
# 8. 计算语义分割评价指标
# ============================================================

def calculate_metrics(stats):

    tp = stats["TP"]
    fp = stats["FP"]
    fn = stats["FN"]
    tn = stats["TN"]

    total = tp + fp + fn + tn

    gt_pixels = tp + fn
    pred_pixels = tp + fp

    # 细胞壁前景IoU
    iou = safe_divide(
        tp,
        tp + fp + fn
    )

    # Dice，与像素级F1等价
    dice = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    specificity = safe_divide(
        tn,
        tn + fp
    )

    pixel_accuracy = safe_divide(
        tp + tn,
        total
    )

    # 背景IoU
    background_iou = safe_divide(
        tn,
        tn + fp + fn
    )

    valid_ious = [
        v
        for v in [iou, background_iou]
        if v is not None
    ]

    # 前景、背景两个类别的平均IoU
    miou = (
        float(np.mean(valid_ious))
        if valid_ious
        else None
    )

    # 面积占比
    gt_area_ratio = safe_divide(
        gt_pixels,
        total
    )

    pred_area_ratio = safe_divide(
        pred_pixels,
        total
    )

    # 面积相对误差
    area_relative_error = safe_divide(
        abs(pred_pixels - gt_pixels),
        gt_pixels
    )

    area_ratio_error = (
        pred_area_ratio - gt_area_ratio
        if gt_area_ratio is not None
        and pred_area_ratio is not None
        else None
    )

    return {
        "valid_pixels": total,

        "ignored_pixels": stats[
            "ignored_pixels"
        ],

        "gt_wall_pixels": gt_pixels,
        "pred_wall_pixels": pred_pixels,

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,

        "precision": rounded(precision),
        "recall": rounded(recall),

        "f1_score": rounded(dice),

        "iou": rounded(iou),
        "dice": rounded(dice),

        "background_iou": rounded(
            background_iou
        ),

        "miou": rounded(miou),

        "pixel_accuracy": rounded(
            pixel_accuracy
        ),

        "specificity": rounded(
            specificity
        ),

        "gt_area_ratio": rounded(
            gt_area_ratio
        ),

        "pred_area_ratio": rounded(
            pred_area_ratio
        ),

        "area_error_pixels": (
            pred_pixels - gt_pixels
        ),

        "area_ratio_error": rounded(
            area_ratio_error
        ),

        "abs_area_relative_error": rounded(
            area_relative_error
        )
    }


# ============================================================
# 9. 绘制细胞壁Mask
# ============================================================

def draw_wall_mask(image, mask):

    overlay = image.copy()

    overlay[mask] = MASK_COLOR

    result = cv2.addWeighted(
        overlay,
        ALPHA,
        image,
        1 - ALPHA,
        0
    )

    if SHOW_CONTOUR:

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            result,
            contours,
            contourIdx=-1,
            color=MASK_COLOR,
            thickness=LINE_WIDTH,
            lineType=cv2.LINE_AA
        )

    return result


# ============================================================
# 10. 绘制误差区域
# ============================================================

def draw_error_map(
    image,
    pred_mask,
    gt_mask,
    valid_mask
):

    overlay = image.copy()

    # 正确分割：绿色
    tp_mask = (
        pred_mask & gt_mask & valid_mask
    )

    # 误分割：红色
    fp_mask = (
        pred_mask & ~gt_mask & valid_mask
    )

    # 漏分割：蓝色
    fn_mask = (
        ~pred_mask & gt_mask & valid_mask
    )

    overlay[tp_mask] = (50, 220, 50)

    overlay[fp_mask] = (30, 30, 255)

    overlay[fn_mask] = (255, 130, 30)

    # 忽略区域：灰色
    overlay[~valid_mask] = (128, 128, 128)

    result = cv2.addWeighted(
        overlay,
        0.65,
        image,
        0.35,
        0
    )

    return result


# ============================================================
# 11. 添加顶部标题
# ============================================================

def add_header(
    image,
    title,
    subtitle=None
):

    height, width = image.shape[:2]

    header_height = max(
        100,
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
        0.7,
        width / 2200
    )

    thickness = max(
        2,
        round(font_scale)
    )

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
            (230, 230, 230),
            thickness,
            cv2.LINE_AA
        )

    return canvas


# ============================================================
# 12. 创建左右对比图
# ============================================================

def create_comparison(
    image,
    pred_mask,
    gt_mask,
    valid_mask,
    metrics
):

    # 忽略区域不参与对比显示
    pred_image = draw_wall_mask(
        image,
        pred_mask & valid_mask
    )

    gt_image = draw_wall_mask(
        image,
        gt_mask & valid_mask
    )

    pred_subtitle = (
        f"IoU={format_metric(metrics['iou'])} | "
        f"Dice={format_metric(metrics['dice'])}"
    )

    gt_ratio = metrics["gt_area_ratio"]

    gt_ratio_text = (
        f"{gt_ratio * 100:.2f}%"
        if gt_ratio is not None
        else "N/A"
    )

    gt_subtitle = (
        f"Wall area={gt_ratio_text} | "
        f"Recall={format_metric(metrics['recall'])}"
    )

    # 左侧预测图
    pred_image = add_header(
        pred_image,
        "Prediction - Cell Wall",
        pred_subtitle
    )

    # 右侧真实标签
    gt_image = add_header(
        gt_image,
        "Ground Truth - Cell Wall",
        gt_subtitle
    )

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
# 13. 保存评价汇总报告
# ============================================================

def save_summary(
    total_stats,
    image_rows
):

    # 全部有效像素合并后计算指标
    global_metrics = calculate_metrics(
        total_stats
    )

    global_row = {
        "evaluation_type": "GLOBAL_PIXEL",
        "evaluated_images": len(image_rows),
        **global_metrics
    }

    # 逐图平均指标
    mean_keys = [
        "precision",
        "recall",
        "f1_score",
        "iou",
        "dice",
        "background_iou",
        "miou",
        "pixel_accuracy",
        "specificity",
        "gt_area_ratio",
        "pred_area_ratio",
        "area_ratio_error",
        "abs_area_relative_error"
    ]

    mean_row = {
        key: None
        for key in global_row
    }

    mean_row["evaluation_type"] = (
        "MEAN_PER_IMAGE"
    )

    mean_row["evaluated_images"] = len(
        image_rows
    )

    metric_image_counts = {}

    for key in mean_keys:

        values = [
            row[key]
            for row in image_rows
            if row[key] is not None
        ]

        metric_image_counts[key] = len(values)

        mean_row[key] = (
            rounded(np.mean(values))
            if values
            else None
        )

    # 保存整体统计
    save_csv(
        OUTPUT_DIR / "class_metrics.csv",
        [
            global_row,
            mean_row
        ]
    )

    # 保存逐图统计
    save_csv(
        OUTPUT_DIR / "image_metrics.csv",
        image_rows
    )

    # --------------------------------------------------------
    # 计算面积占比MAE
    # --------------------------------------------------------

    ratio_errors = [
        abs(row["area_ratio_error"])
        for row in image_rows
        if row["area_ratio_error"] is not None
    ]

    area_ratio_mae = (
        float(np.mean(ratio_errors))
        if ratio_errors
        else None
    )

    # --------------------------------------------------------
    # 生成TXT报告
    # --------------------------------------------------------

    report_lines = [
        "=" * 90,
        "Cell Wall Semantic Segmentation Evaluation",
        "=" * 90,

        f"Weights: {WEIGHTS}",
        f"Dataset: {DATA_ROOT}",
        f"Split: {SPLIT}",
        f"Input size: {IMGSZ}",
        f"Evaluated images: {len(image_rows)}",

        "",
        "Pixel statistics:",
        f"TP: {total_stats['TP']}",
        f"FP: {total_stats['FP']}",
        f"FN: {total_stats['FN']}",
        f"TN: {total_stats['TN']}",

        "",
        "-" * 90,
        f"{'Metric':30s}"
        f"{'Global Pixel':>18s}"
        f"{'Mean Per Image':>20s}",
        "-" * 90
    ]

    display_metrics = {
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
        "iou": "Cell Wall IoU",
        "dice": "Dice",
        "background_iou": "Background IoU",
        "miou": "mIoU",
        "pixel_accuracy": "Pixel Accuracy",
        "specificity": "Specificity",
        "gt_area_ratio": "GT Wall Area Ratio",
        "pred_area_ratio": "Pred Wall Area Ratio",
        "abs_area_relative_error": (
            "Relative Area Error"
        )
    }

    for key, label in display_metrics.items():

        report_lines.append(
            f"{label:30s}"
            f"{format_metric(global_row[key]):>18s}"
            f"{format_metric(mean_row[key]):>20s}"
        )

    report_lines.extend([
        "-" * 90,

        "",
        f"Area ratio MAE: "
        f"{format_metric(area_ratio_mae)}",

        "",
        f"Images with defined foreground IoU: "
        f"{metric_image_counts['iou']}",

        f"Images with defined Dice: "
        f"{metric_image_counts['dice']}",

        "",
        "Global Pixel: aggregate all valid pixels.",
        "Mean Per Image: average defined image metrics.",
        "Pixels with label 255 are ignored.",
        "Undefined metrics are reported as N/A.",

        "",
        f"Output directory: {OUTPUT_DIR}"
    ])

    report = "\n".join(
        report_lines
    )

    report_path = (
        OUTPUT_DIR
        / "evaluation_summary.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    return global_metrics


# ============================================================
# 14. 主函数
# ============================================================

def main():

    # --------------------------------------------------------
    # 检查路径
    # --------------------------------------------------------

    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not MASK_DIR.is_dir():
        raise FileNotFoundError(MASK_DIR)

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    print("正在加载细胞壁分割模型...")

    model = YOLO(str(WEIGHTS))

    if model.task != "semantic":

        raise ValueError(
            f"当前模型任务: {model.task}\n"
            "需要加载细胞壁语义分割权重，"
            "而不是实例分割权重。"
        )

    names = normalize_names(
        model.names
    )

    # --------------------------------------------------------
    # 检查数据集类别
    # --------------------------------------------------------

    with open(
        DATA_ROOT / "data.yaml",
        encoding="utf-8"
    ) as f:

        cfg = yaml.safe_load(f)

    gt_names = normalize_names(
        cfg["names"]
    )

    if names != gt_names:

        raise ValueError(
            f"模型和数据集类别不一致：\n"
            f"模型: {names}\n"
            f"数据集: {gt_names}"
        )

    expected_names = {
        BACKGROUND_ID: "background",
        1: TARGET_CLASS
    }

    if names != expected_names:

        raise ValueError(
            f"该脚本要求类别配置为"
            f"{expected_names}，实际为{names}"
        )

    wall_id = 1

    print("模型类别:", names)
    print("细胞壁类别ID:", wall_id)

    # --------------------------------------------------------
    # 获取全部测试图像
    # --------------------------------------------------------

    images = sorted(
        p
        for p in IMAGE_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
    )

    if not images:

        raise RuntimeError(
            f"没有找到图像: {IMAGE_DIR}"
        )

    # 提前检查真实Mask和输出重名
    seen_outputs = set()

    for image_path in images:

        relative_path = (
            image_path.relative_to(IMAGE_DIR)
        )

        mask_relative = (
            relative_path.with_suffix(".png")
        )

        mask_path = MASK_DIR / mask_relative

        if not mask_path.is_file():

            raise FileNotFoundError(
                f"缺少真实Mask: {mask_path}"
            )

        if mask_relative in seen_outputs:

            raise ValueError(
                f"输出文件名重复: {mask_relative}"
            )

        seen_outputs.add(mask_relative)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\n" + "=" * 80)
    print("开始细胞壁语义分割预测")
    print("=" * 80)

    print("数据集:", SPLIT)
    print("图像数量:", len(images))
    print("输入尺寸:", IMGSZ)
    print("输出目录:", OUTPUT_DIR)

    # --------------------------------------------------------
    # 初始化统计变量
    # --------------------------------------------------------

    total_stats = Counter()

    image_rows = []

    # ========================================================
    # 15. 逐张图像推理
    # ========================================================

    for index, image_path in enumerate(
        images, 1
    ):

        relative_path = (
            image_path.relative_to(IMAGE_DIR)
        )

        mask_path = (
            MASK_DIR
            / relative_path.with_suffix(".png")
        )

        # ----------------------------------------------------
        # 模型预测
        # ----------------------------------------------------

        result = model.predict(
            source=str(image_path),

            imgsz=IMGSZ,
            device=DEVICE,

            batch=BATCH,
            half=HALF,

            save=False,
            verbose=False
        )[0]

        image = result.orig_img.copy()

        height, width = image.shape[:2]

        # 获取预测二值Mask
        pred_mask = get_prediction_mask(
            result,
            wall_id
        )

        del result

        # ----------------------------------------------------
        # 读取真实Mask
        # ----------------------------------------------------

        gt_mask, valid_mask = (
            read_ground_truth(
                mask_path=mask_path,
                height=height,
                width=width,
                wall_id=wall_id
            )
        )

        # ----------------------------------------------------
        # 计算评价指标
        # ----------------------------------------------------

        stats = calculate_pixel_stats(
            pred_mask,
            gt_mask,
            valid_mask
        )

        if not np.any(valid_mask):

            raise ValueError(
                f"图像没有可评价的有效像素: "
                f"{image_path}"
            )

        metrics = calculate_metrics(
            stats
        )

        total_stats.update(stats)

        image_rows.append({
            "image_name": str(relative_path),
            **metrics
        })

        # ----------------------------------------------------
        # 保存左右对比图
        # ----------------------------------------------------

        comparison = create_comparison(
            image=image,
            pred_mask=pred_mask,
            gt_mask=gt_mask,
            valid_mask=valid_mask,
            metrics=metrics
        )

        comparison_path = (
            OUTPUT_DIR
            / "comparison"
            / relative_path.with_suffix(".jpg")
        )

        save_image(
            comparison_path,
            comparison
        )

        # ----------------------------------------------------
        # 保存预测原始Mask：0/1
        # ----------------------------------------------------

        if SAVE_RAW_MASK:

            raw_mask_path = (
                OUTPUT_DIR
                / "pred_masks"
                / relative_path.with_suffix(".png")
            )

            save_image(
                raw_mask_path,
                pred_mask.astype(np.uint8)
            )

        # ----------------------------------------------------
        # 保存黑白预览Mask：0/255
        # ----------------------------------------------------

        if SAVE_MASK_PREVIEW:

            preview_path = (
                OUTPUT_DIR
                / "pred_masks_preview"
                / relative_path.with_suffix(".png")
            )

            save_image(
                preview_path,
                pred_mask.astype(np.uint8) * 255
            )

        # ----------------------------------------------------
        # 保存误差分布图
        # ----------------------------------------------------

        if SAVE_ERROR_MAP:

            error_image = draw_error_map(
                image,
                pred_mask,
                gt_mask,
                valid_mask
            )

            error_image = add_header(
                error_image,
                "Segmentation Error Map",
                "Green: TP | Red: FP | Blue: FN"
            )

            error_path = (
                OUTPUT_DIR
                / "error_maps"
                / relative_path.with_suffix(".jpg")
            )

            save_image(
                error_path,
                error_image
            )

        # ----------------------------------------------------
        # 保存单独预测图和真实标注图
        # ----------------------------------------------------

        if SAVE_SEPARATE_IMAGES:

            save_image(
                OUTPUT_DIR
                / "prediction"
                / relative_path.with_suffix(".jpg"),

                draw_wall_mask(
                    image,
                    pred_mask
                )
            )

            save_image(
                OUTPUT_DIR
                / "ground_truth"
                / relative_path.with_suffix(".jpg"),

                draw_wall_mask(
                    image,
                    gt_mask
                )
            )

        # ----------------------------------------------------
        # 终端打印当前图像结果
        # ----------------------------------------------------

        print(
            f"\n[{index}/{len(images)}] "
            f"{image_path.name}"
        )

        print(
            f"IoU="
            f"{format_metric(metrics['iou'])} | "
            f"Dice="
            f"{format_metric(metrics['dice'])}"
        )

        print(
            f"Precision="
            f"{format_metric(metrics['precision'])} | "
            f"Recall="
            f"{format_metric(metrics['recall'])}"
        )

        print(
            f"GT area: "
            f"{metrics['gt_wall_pixels']} px | "
            f"Pred area: "
            f"{metrics['pred_wall_pixels']} px"
        )

    # ========================================================
    # 16. 保存整体评价报告
    # ========================================================

    save_summary(
        total_stats,
        image_rows
    )

    # 按IoU从低到高排序
    # 方便快速查找预测失败的图像
    ranked_rows = sorted(
        image_rows,
        key=lambda row: (
            row["iou"] is None,
            row["iou"]
            if row["iou"] is not None
            else 0
        )
    )

    save_csv(
        OUTPUT_DIR / "image_metrics_ranked.csv",
        ranked_rows
    )

    print("\n" + "=" * 80)
    print("细胞壁预测和评价完成")
    print("=" * 80)

    print(f"处理图像: {len(image_rows)}")
    print(f"结果目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
