# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/get_best_conf.py (SHA-256 0feb3adf102972aef06840cfec4968b85024489b6547c8c7d59859dd8fa8aeca)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (2 occurrence(s)); everything else is unchanged.


import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ultralytics import YOLO


# ============================================================
# 1. 路径配置
# ============================================================

ROOT = Path(os.environ.get("IVIEW_DATA_ROOT", "."))

# 修改为实际训练好的权重路径
WEIGHTS = ROOT / (
    os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "runs/segment/runs/segment_20261123_organelle7_instance/yolo26m_1280/scheme_B_yolo26m_1280/weights/best.pt")
)

DATA_ROOT = ROOT / "20261123_organelle7_instance"

# 使用验证集搜索最优置信度
SPLIT = "val"

IMAGE_DIR = DATA_ROOT / "images" / SPLIT
LABEL_DIR = DATA_ROOT / "labels" / SPLIT

# 每次运行生成独立目录
TIME_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = ROOT / (
    f"runs/conf_search/{SPLIT}_{TIME_TAG}"
)


# ============================================================
# 2. 推理参数
# ============================================================

IMGSZ = 1280
DEVICE = 0

# 低置信度推理，保留候选预测
BASE_CONF = 0.01

NMS_IOU = 0.7

# 尽可能避免密集目标被截断
MAX_DET = 1000

# 使用原始分辨率Mask
RETINA_MASKS = True


# ============================================================
# 3. 阈值搜索参数
# ============================================================

CONF_MIN = 0.01
CONF_MAX = 0.99

# 搜索步长
CONF_STEP = 0.005

# 正确匹配的Mask IoU阈值
EVAL_IOU = 0.50

# F-beta指标：
# BETA=1.0：Precision和Recall同等重要
# BETA=2.0：更加重视Recall
# BETA=0.5：更加重视Precision
BETA = 1.0

# 无法确定最佳阈值的类别使用此默认值
FALLBACK_CONF = 0.25

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

# 是否保存每个类别独立的曲线
SAVE_SINGLE_CLASS_CURVES = True

# 是否保存每个预测实例的匹配记录
SAVE_PREDICTION_RECORDS = True


# ============================================================
# 4. 类别颜色（Matplotlib RGB）
# ============================================================

CLASS_COLORS = {
    "cell_wall": "#B5A642",
    "chloroplast": "#2CA02C",
    "mitochondria": "#17BECF",
    "nucleus": "#D62728",
    "starch_granule": "#BCBD22",
    "thylakoid": "#1F77B4",
    "endoplasmic_reticulum": "#9467BD",
    "plastoglobule": "#FF7F0E",
}


# ============================================================
# 5. 工具函数
# ============================================================

def normalize_names(names):

    if isinstance(names, list):
        return dict(enumerate(names))

    return {
        int(k): str(v)
        for k, v in names.items()
    }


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

    print(f"已保存: {path}")


# ============================================================
# 6. 将预测Mask压缩为局部Mask
# ============================================================

def compact_mask(mask, class_id, confidence):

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

    return {
        "class_id": class_id,
        "confidence": confidence,
        "bbox": (x, y, x + w, y + h),
        "mask": local_mask,
        "area": int(local_mask.sum())
    }


# ============================================================
# 7. 读取真实YOLO分割标签
# ============================================================

def read_ground_truth(
    label_path,
    width,
    height,
    names
):

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    objects = []

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line_number, line in enumerate(lines, 1):

        parts = line.strip().split()

        if not parts:
            continue

        if len(parts) < 7 or (len(parts) - 1) % 2:

            raise ValueError(
                f"非法分割标签: "
                f"{label_path}:{line_number}"
            )

        class_id = int(parts[0])

        if class_id not in names:

            raise ValueError(
                f"非法类别ID: {class_id}"
            )

        points = np.asarray(
            parts[1:],
            dtype=np.float64
        ).reshape(-1, 2)

        if (
            not np.isfinite(points).all()
            or np.any(points < 0)
            or np.any(points > 1)
        ):

            raise ValueError(
                f"非法坐标: "
                f"{label_path}:{line_number}"
            )

        points[:, 0] *= width
        points[:, 1] *= height

        points = np.rint(points)

        points[:, 0] = np.clip(
            points[:, 0],
            0,
            width - 1
        )

        points[:, 1] = np.clip(
            points[:, 1],
            0,
            height - 1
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

        # 只创建目标局部区域的Mask
        x, y, w, h = cv2.boundingRect(points)

        local_points = points.copy()

        local_points[:, 0] -= x
        local_points[:, 1] -= y

        local_mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        cv2.fillPoly(
            local_mask,
            [local_points],
            color=1
        )

        local_mask = local_mask.astype(bool)

        objects.append({
            "class_id": class_id,
            "confidence": None,
            "bbox": (x, y, x + w, y + h),
            "mask": local_mask,
            "area": int(local_mask.sum())
        })

    return objects


# ============================================================
# 8. 获取低置信度预测结果
# ============================================================

def get_prediction_objects(result):

    objects = []

    if result.boxes is None:
        return objects

    if len(result.boxes) == 0:
        return objects

    if result.masks is None:

        raise RuntimeError(
            "预测结果不存在Mask，"
            "请确认使用实例分割模型"
        )

    class_ids = (
        result.boxes.cls.cpu().numpy()
    )

    confidences = (
        result.boxes.conf.cpu().numpy()
    )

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

        # 逐个Mask转移到CPU
        mask = (
            masks[i]
            .detach()
            .cpu()
            .numpy()
        )

        mask = (
            mask > 0.5
        ).astype(np.uint8)

        if mask.shape != (height, width):

            raise ValueError(
                f"Mask尺寸不一致: {mask.shape}, "
                f"原图尺寸: {(height, width)}"
            )

        obj = compact_mask(
            mask,
            class_id,
            confidence
        )

        objects.append(obj)

    return objects


# ============================================================
# 9. 计算两个实例的Mask IoU
# ============================================================

def calculate_mask_iou(obj1, obj2):

    if obj1["area"] == 0 or obj2["area"] == 0:
        return 0.0

    ax1, ay1, ax2, ay2 = obj1["bbox"]
    bx1, by1, bx2, by2 = obj2["bbox"]

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    # 包围框没有交集
    if x2 <= x1 or y2 <= y1:
        return 0.0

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
# 10. 对单张图像进行实例匹配
# ============================================================

def match_image(
    pred_objects,
    gt_objects,
    names,
    image_name
):

    records = []

    gt_counts = Counter(
        obj["class_id"]
        for obj in gt_objects
    )

    for class_id, class_name in names.items():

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

        # 按照置信度从高到低匹配
        preds.sort(
            key=lambda obj: obj["confidence"],
            reverse=True
        )

        matched_gt = set()

        for pred in preds:

            best_iou = 0.0
            best_gt_index = -1

            for gt_index, gt in enumerate(gts):

                if gt_index in matched_gt:
                    continue

                iou = calculate_mask_iou(
                    pred,
                    gt
                )

                if iou > best_iou:

                    best_iou = iou
                    best_gt_index = gt_index

            is_tp = int(
                best_gt_index >= 0
                and best_iou >= EVAL_IOU
            )

            if is_tp:

                matched_gt.add(
                    best_gt_index
                )

            records.append({
                "image_name": image_name,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": pred["confidence"],
                "is_tp": is_tp,
                "is_fp": 1 - is_tp,
                "best_mask_iou": best_iou
            })

    return records, gt_counts


# ============================================================
# 11. 生成置信度搜索区间
# ============================================================

def build_thresholds():

    count = int(
        np.floor(
            (CONF_MAX - CONF_MIN)
            / CONF_STEP + 1e-9
        )
    )

    thresholds = (
        CONF_MIN
        + np.arange(count + 1) * CONF_STEP
    )

    thresholds = np.round(
        thresholds,
        8
    )

    if thresholds[-1] < CONF_MAX:

        thresholds = np.append(
            thresholds,
            CONF_MAX
        )

    return thresholds


# ============================================================
# 12. 搜索单个类别的最佳置信度
# ============================================================

def search_class_conf(
    class_id,
    class_name,
    records,
    gt_count,
    thresholds
):

    scores = np.asarray(
        [r["confidence"] for r in records],
        dtype=np.float64
    )

    tp_flags = np.asarray(
        [r["is_tp"] for r in records],
        dtype=np.int64
    )

    matched_ious = np.asarray(
        [
            r["best_mask_iou"] * r["is_tp"]
            for r in records
        ],
        dtype=np.float64
    )

    matched_dices = np.asarray(
        [
            (
                2 * r["best_mask_iou"]
                / (1 + r["best_mask_iou"])
            ) * r["is_tp"]

            for r in records
        ],
        dtype=np.float64
    )

    # 从高置信度到低置信度排序
    order = np.argsort(
        -scores,
        kind="stable"
    )

    scores = scores[order]
    tp_flags = tp_flags[order]

    matched_ious = matched_ious[order]
    matched_dices = matched_dices[order]

    # 计算累计TP
    tp_cumsum = np.concatenate([
        [0],
        np.cumsum(tp_flags)
    ])

    iou_cumsum = np.concatenate([
        [0.0],
        np.cumsum(matched_ious)
    ])

    dice_cumsum = np.concatenate([
        [0.0],
        np.cumsum(matched_dices)
    ])

    rows = []

    beta2 = BETA ** 2

    # ========================================================
    # 遍历每一个候选置信度
    # ========================================================

    for threshold in thresholds:

        # 统计 confidence >= threshold 的预测数量
        # 已排序，因此无需重复遍历所有预测
        pred_count = int(
            np.searchsorted(
                -scores,
                -threshold,
                side="right"
            )
        )

        tp = int(
            tp_cumsum[pred_count]
        )

        fp = pred_count - tp

        fn = gt_count - tp

        precision = (
            tp / pred_count
            if pred_count > 0
            else 0.0
        )

        recall = (
            tp / gt_count
            if gt_count > 0
            else 0.0
        )

        f1 = (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn > 0
            else 0.0
        )

        fbeta_denominator = (
            (1 + beta2) * tp
            + beta2 * fn
            + fp
        )

        fbeta = (
            (1 + beta2) * tp
            / fbeta_denominator
            if fbeta_denominator > 0
            else 0.0
        )

        mean_iou = (
            float(
                iou_cumsum[pred_count] / tp
            )
            if tp > 0
            else None
        )

        mean_dice = (
            float(
                dice_cumsum[pred_count] / tp
            )
            if tp > 0
            else None
        )

        rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": float(threshold),

            "gt_count": int(gt_count),
            "pred_count": pred_count,

            "TP": tp,
            "FP": fp,
            "FN": fn,

            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "fbeta_score": fbeta,

            "mean_mask_iou": mean_iou,
            "mean_dice": mean_dice,

            "count_error": pred_count - gt_count
        })

    # ========================================================
    # 寻找最佳阈值
    # ========================================================

    if gt_count == 0:

        # 验证集中没有真实目标
        best = None

        status = "no_ground_truth"

    elif not records:

        best = None

        status = "no_predictions"

    elif max(r["TP"] for r in rows) == 0:

        best = None

        status = "no_true_positive"

    else:

        # 优先最大F-beta
        # 如果分数完全相同，优先较高置信度
        best = max(
            rows,
            key=lambda r: (
                r["fbeta_score"],
                r["confidence"]
            )
        )

        status = "ok"

    return rows, best, status


# ============================================================
# 13. 绘制所有类别的F1-Confidence曲线
# ============================================================

def plot_all_class_curves(
    all_rows,
    best_rows,
    names
):

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    best_map = {
        row["class_name"]: row
        for row in best_rows
        if row["status"] == "ok"
    }

    for class_name in names.values():

        rows = [
            row for row in all_rows
            if row["class_name"] == class_name
        ]

        if not rows:
            continue

        x = [
            row["confidence"]
            for row in rows
        ]

        y = [
            row["fbeta_score"]
            for row in rows
        ]

        color = CLASS_COLORS.get(
            class_name
        )

        best = best_map.get(
            class_name
        )

        if best is not None:

            label = (
                f"{class_name} | "
                f"conf={best['best_conf']:.3f}, "
                f"F{BETA:g}={best['fbeta_score']:.3f}"
            )

        else:

            label = class_name

        ax.plot(
            x,
            y,
            color=color,
            linewidth=2,
            label=label
        )

        if best is not None:

            ax.scatter(
                best["best_conf"],
                best["fbeta_score"],
                color=color,
                s=60,
                zorder=5
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel(
        "Confidence threshold",
        fontsize=13
    )

    ax.set_ylabel(
        f"F{BETA:g}-score",
        fontsize=13
    )

    ax.set_title(
        f"Class-specific Confidence Optimization\n"
        f"Mask IoU >= {EVAL_IOU}",
        fontsize=15
    )

    ax.grid(
        alpha=0.25,
        linestyle="--"
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=10
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "all_classes_f1_conf.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 14. 绘制单个类别详细曲线
# ============================================================

def plot_single_class_curve(
    class_name,
    rows,
    best
):

    if best is None:
        return

    x = [
        row["confidence"]
        for row in rows
    ]

    precision = [
        row["precision"]
        for row in rows
    ]

    recall = [
        row["recall"]
        for row in rows
    ]

    fbeta = [
        row["fbeta_score"]
        for row in rows
    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.plot(
        x,
        precision,
        color="#1F77B4",
        linewidth=2,
        label="Precision"
    )

    ax.plot(
        x,
        recall,
        color="#2CA02C",
        linewidth=2,
        label="Recall"
    )

    ax.plot(
        x,
        fbeta,
        color="#FF7F0E",
        linewidth=2.5,
        label=f"F{BETA:g}-score"
    )

    best_conf = best["confidence"]

    best_score = best["fbeta_score"]

    ax.axvline(
        best_conf,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Best conf = {best_conf:.3f}"
    )

    ax.scatter(
        best_conf,
        best_score,
        color="red",
        s=70,
        zorder=5
    )

    info = (
        f"Best conf: {best_conf:.3f}\n"
        f"Precision: {best['precision']:.4f}\n"
        f"Recall: {best['recall']:.4f}\n"
        f"F1: {best['f1_score']:.4f}\n"
        f"TP: {best['TP']}\n"
        f"FP: {best['FP']}\n"
        f"FN: {best['FN']}"
    )

    ax.text(
        0.98,
        0.98,
        info,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="right",
        fontsize=10,
        bbox={
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "gray"
        }
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.set_xlabel(
        "Confidence threshold"
    )

    ax.set_ylabel(
        "Score"
    )

    ax.set_title(
        class_name
    )

    ax.grid(
        alpha=0.25,
        linestyle="--"
    )

    ax.legend(
        loc="lower center"
    )

    fig.tight_layout()

    curve_dir = (
        OUTPUT_DIR / "class_curves"
    )

    curve_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        curve_dir / f"{class_name}.png",
        dpi=200
    )

    plt.close(fig)


# ============================================================
# 15. 保存最优置信度配置
# ============================================================

def save_best_config(
    best_rows,
    weights,
    capped_images
):

    best_conf = {}

    for row in best_rows:

        if row["status"] == "ok":

            best_conf[row["class_name"]] = (
                row["best_conf"]
            )

        else:

            # 无法寻优的类别使用默认值
            best_conf[row["class_name"]] = (
                FALLBACK_CONF
            )

    # --------------------------------------------------------
    # 保存JSON
    # --------------------------------------------------------

    json_data = {
        "weights": str(weights),
        "dataset": str(DATA_ROOT),
        "split": SPLIT,

        "imgsz": IMGSZ,
        "base_conf": BASE_CONF,
        "max_det": MAX_DET,

        "eval_iou": EVAL_IOU,
        "beta": BETA,

        "default_conf": FALLBACK_CONF,

        "class_conf": best_conf,

        "class_status": {
            row["class_name"]: row["status"]
            for row in best_rows
        },

        "capped_images": capped_images
    }

    json_path = (
        OUTPUT_DIR / "best_conf.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            json_data,
            f,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # 生成可以直接复制到之前脚本的Python配置
    # --------------------------------------------------------

    config_lines = [
        "# 自动搜索得到的类别置信度",
        f"# Validation split: {SPLIT}",
        f"# Mask IoU: {EVAL_IOU}",
        f"# Optimization: F{BETA:g}",
        "",
        f"DEFAULT_CONF = {FALLBACK_CONF}",
        "",
        "CLASS_CONF = {"
    ]

    for row in best_rows:

        name = row["class_name"]

        confidence = best_conf[name]

        if row["status"] == "ok":

            comment = (
                f"F1={row['f1_score']:.4f}"
            )

        else:

            comment = (
                f"fallback: {row['status']}"
            )

        config_lines.append(
            f'    "{name}": '
            f'{confidence:.8f},'
            f'  # {comment}'
        )

    config_lines.extend([
        "}",
        "",
        "# 与寻优时保持相同的候选预测设置",
        f"MAX_DET = {MAX_DET}",
        f"BASE_CONF = {BASE_CONF}",
        ""
    ])

    config_text = "\n".join(
        config_lines
    )

    config_path = (
        OUTPUT_DIR / "best_conf_config.py"
    )

    config_path.write_text(
        config_text,
        encoding="utf-8"
    )

    print("\n" + "=" * 80)
    print("最优置信度配置")
    print("=" * 80)

    print(config_text)

    print(f"已保存: {json_path}")
    print(f"已保存: {config_path}")


# ============================================================
# 16. 主函数
# ============================================================

def main():

    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.is_dir():
        raise FileNotFoundError(LABEL_DIR)

    if not (
        0 < BASE_CONF
        <= CONF_MIN
        <= CONF_MAX
        <= 1
    ):

        raise ValueError(
            "置信度搜索参数不合法"
        )

    if CONF_STEP <= 0:
        raise ValueError("CONF_STEP必须大于0")

    if not 0 < EVAL_IOU <= 1:
        raise ValueError("EVAL_IOU不合法")

    if BETA <= 0:
        raise ValueError("BETA必须大于0")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    # --------------------------------------------------------
    # 加载模型
    # --------------------------------------------------------

    print("加载模型:", WEIGHTS)

    model = YOLO(str(WEIGHTS))

    if model.task != "segment":

        raise ValueError(
            "必须使用实例分割模型"
        )

    names = normalize_names(
        model.names
    )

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
            f"模型和数据集类别不一致\n"
            f"模型: {names}\n"
            f"标签: {gt_names}"
        )

    # --------------------------------------------------------
    # 获取验证集图像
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

    # 提前检查标签
    for image_path in images:

        relative_path = (
            image_path.relative_to(IMAGE_DIR)
        )

        label_path = (
            LABEL_DIR
            / relative_path.with_suffix(".txt")
        )

        if not label_path.is_file():

            raise FileNotFoundError(
                f"缺少真实标签: {label_path}"
            )

    print("\n" + "=" * 80)
    print("置信度自动寻优")
    print("=" * 80)

    print("模型类别:", names)
    print("图像数量:", len(images))
    print("数据集:", SPLIT)
    print("基础推理conf:", BASE_CONF)
    print("Mask IoU:", EVAL_IOU)
    print("MAX_DET:", MAX_DET)

    print(
        f"搜索区间: "
        f"{CONF_MIN} ~ {CONF_MAX}"
    )

    print("搜索步长:", CONF_STEP)
    print("优化目标: F", BETA)

    # --------------------------------------------------------
    # 只进行一次模型推理
    # --------------------------------------------------------

    all_records = []

    total_gt_counts = Counter()

    capped_images = []

    for index, image_path in enumerate(
        images, 1
    ):

        relative_path = (
            image_path.relative_to(IMAGE_DIR)
        )

        label_path = (
            LABEL_DIR
            / relative_path.with_suffix(".txt")
        )

        result = model.predict(
            source=str(image_path),

            imgsz=IMGSZ,

            conf=BASE_CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,

            device=DEVICE,
            batch=1,

            retina_masks=RETINA_MASKS,

            save=False,
            verbose=False

        )[0]

        height, width = (
            result.orig_img.shape[:2]
        )

        # 检查候选结果是否达到上限
        if (
            result.boxes is not None
            and len(result.boxes) >= MAX_DET
        ):

            capped_images.append(
                str(relative_path)
            )

            print(
                f"[WARNING] {image_path.name} "
                f"达到MAX_DET"
            )

        pred_objects = (
            get_prediction_objects(result)
        )

        # 释放完整GPU Mask
        del result

        gt_objects = read_ground_truth(
            label_path,
            width,
            height,
            names
        )

        records, gt_counts = match_image(
            pred_objects,
            gt_objects,
            names,
            str(relative_path)
        )

        all_records.extend(
            records
        )

        total_gt_counts.update(
            gt_counts
        )

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name} | "
            f"Pred={len(pred_objects)} | "
            f"GT={len(gt_objects)}"
        )

        del pred_objects
        del gt_objects

    # --------------------------------------------------------
    # 保存候选预测记录
    # --------------------------------------------------------

    if SAVE_PREDICTION_RECORDS:

        save_csv(
            OUTPUT_DIR / "prediction_records.csv",
            all_records
        )

    print("\n" + "=" * 80)
    print("全部图像推理完成")
    print("候选预测总数:", len(all_records))

    print(
        "真实实例总数:",
        sum(total_gt_counts.values())
    )

    print("=" * 80)

    # --------------------------------------------------------
    # 按类别整理预测结果
    # --------------------------------------------------------

    records_by_class = defaultdict(list)

    for record in all_records:

        records_by_class[
            record["class_id"]
        ].append(record)

    thresholds = build_thresholds()

    print(
        "每个类别搜索阈值数量:",
        len(thresholds)
    )

    # --------------------------------------------------------
    # 自动搜索每个类别的最佳conf
    # --------------------------------------------------------

    all_sweep_rows = []
    best_rows = []

    for class_id, class_name in names.items():

        records = records_by_class[
            class_id
        ]

        gt_count = total_gt_counts[
            class_id
        ]

        rows, best, status = search_class_conf(
            class_id,
            class_name,
            records,
            gt_count,
            thresholds
        )

        all_sweep_rows.extend(rows)

        if best is None:

            best_row = {
                "class_id": class_id,
                "class_name": class_name,
                "status": status,

                "best_conf": None,
                "gt_count": gt_count,
                "pred_count": None,

                "TP": None,
                "FP": None,
                "FN": None,

                "precision": None,
                "recall": None,
                "f1_score": None,
                "fbeta_score": None,

                "mean_mask_iou": None,
                "mean_dice": None,

                "count_error": None
            }

        else:

            best_row = {
                "class_id": class_id,
                "class_name": class_name,
                "status": status,

                "best_conf": best["confidence"],

                "gt_count": best["gt_count"],
                "pred_count": best["pred_count"],

                "TP": best["TP"],
                "FP": best["FP"],
                "FN": best["FN"],

                "precision": best["precision"],
                "recall": best["recall"],

                "f1_score": best["f1_score"],
                "fbeta_score": best["fbeta_score"],

                "mean_mask_iou": best["mean_mask_iou"],
                "mean_dice": best["mean_dice"],

                "count_error": best["count_error"]
            }

        best_rows.append(
            best_row
        )

        if SAVE_SINGLE_CLASS_CURVES:

            plot_single_class_curve(
                class_name,
                rows,
                best
            )

    # --------------------------------------------------------
    # 保存全部搜索结果
    # --------------------------------------------------------

    save_csv(
        OUTPUT_DIR / "class_conf_sweep.csv",
        all_sweep_rows
    )

    save_csv(
        OUTPUT_DIR / "class_best_conf.csv",
        best_rows
    )

    # --------------------------------------------------------
    # 绘制汇总F1曲线
    # --------------------------------------------------------

    plot_all_class_curves(
        all_sweep_rows,
        best_rows,
        names
    )

    # --------------------------------------------------------
    # 保存最优置信度配置
    # --------------------------------------------------------

    save_best_config(
        best_rows,
        WEIGHTS,
        capped_images
    )

    # --------------------------------------------------------
    # 打印最终汇总报告
    # --------------------------------------------------------

    report_lines = [
        "=" * 110,
        "Class-specific Confidence Optimization",
        "=" * 110,

        f"Weights: {WEIGHTS}",
        f"Dataset: {DATA_ROOT}",
        f"Split: {SPLIT}",
        f"Images: {len(images)}",
        f"Base confidence: {BASE_CONF}",
        f"Image size: {IMGSZ}",
        f"Max detections: {MAX_DET}",
        f"Mask IoU threshold: {EVAL_IOU}",
        f"Optimization: F{BETA:g}",
        f"Search step: {CONF_STEP}",
        ""
    ]

    header = (
        f"{'Class':28s}"
        f"{'BestConf':>10s}"
        f"{'GT':>7s}"
        f"{'Pred':>7s}"
        f"{'TP':>7s}"
        f"{'FP':>7s}"
        f"{'FN':>7s}"
        f"{'Precision':>12s}"
        f"{'Recall':>10s}"
        f"{'F1':>10s}"
    )

    report_lines.append(header)
    report_lines.append("-" * 110)

    for row in best_rows:

        if row["status"] != "ok":

            report_lines.append(
                f"{row['class_name']:28s}"
                f" N/A ({row['status']})"
            )

            continue

        line = (
            f"{row['class_name']:28s}"
            f"{row['best_conf']:10.3f}"
            f"{row['gt_count']:7d}"
            f"{row['pred_count']:7d}"
            f"{row['TP']:7d}"
            f"{row['FP']:7d}"
            f"{row['FN']:7d}"
            f"{row['precision']:12.4f}"
            f"{row['recall']:10.4f}"
            f"{row['f1_score']:10.4f}"
        )

        report_lines.append(line)

    report_lines.append("-" * 110)

    report_lines.append(
        f"Images reaching MAX_DET: "
        f"{len(capped_images)}"
    )

    if capped_images:

        report_lines.append(
            "WARNING: candidate predictions "
            "may be truncated."
        )

        report_lines.extend(
            capped_images
        )

    report_lines.extend([
        "",
        "Matching: confidence-ordered "
        "greedy one-to-one Mask IoU matching.",

        "Best thresholds are optimized "
        "over retained candidates.",

        "Mean Mask IoU and Dice are "
        "calculated on matched TPs only.",

        "",
        f"Output directory: {OUTPUT_DIR}"
    ])

    report = "\n".join(
        report_lines
    )

    report_path = (
        OUTPUT_DIR / "search_summary.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\n" + report)

    print("\n置信度搜索完成")


if __name__ == "__main__":
    main()
