# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/rebulid_dataset.py (SHA-256 0f70b525bc6105b71ac511d1207b2ae8c8f11b1323220f4b03ddfb4fdc5ccd23)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (1 occurrence(s)); everything else is unchanged.


import os
import argparse
import csv
import shutil
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import yaml
from PIL import Image


# ============================================================
# 1. 参数配置
# ============================================================

ROOT = Path(os.environ.get("IVIEW_DATA_ROOT", "."))

# 已完成类别合并的8类数据集
SRC_ROOT = ROOT / "20261123_img100_gt800_merged_neg10_verified1"

# 细胞壁语义分割数据集
SEM_ROOT = ROOT / "20261123_cell_wall_semantic"

# 其他7类实例分割数据集
INS_ROOT = ROOT / "20261123_organelle7_instance"

# 负样本审核文件
REVIEW_CSV = ROOT / "20261123_hybrid_negative_candidates.csv"

# 使用软链接，避免重复占用磁盘
USE_SYMLINK = True

# 保留之前人工确认的8类纯负样本
KEEP_VERIFIED_NEGATIVES = True

# 是否自动将没有细胞壁标注的图像作为语义分割负样本
# 只有确认标注完整时才设置为True
AUTO_SEM_NEGATIVE = False

# 是否自动将仅标注细胞壁的图像作为实例分割负样本
AUTO_INS_NEGATIVE = False

# 保存方便肉眼查看的黑白Mask
# 训练Mask为0/1，可视化Mask为0/255
SAVE_MASK_PREVIEW = True

SPLITS = ["train", "val", "test"]

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

WALL_NAMES = {
    "cell_wall",
    "cell_well",
    "细胞壁",
}

REVIEW_FIELDS = [
    "image_id",
    "split",
    "image_path",
    "wall_instances",
    "organelle_instances",
    "wall_absent",
    "organelles_absent",
]


# ============================================================
# 2. 工具函数
# ============================================================

def save_csv(path, rows, fields):

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_yaml(path, data):

    with open(path, "w", encoding="utf-8") as f:

        yaml.safe_dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False
        )


def normalize_name(name):

    return "_".join(
        name.strip().lower().split()
    )


def is_verified(value):

    return str(value).strip().lower() in {
        "1", "true", "yes"
    }


def save_image(src, dst):

    dst.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if USE_SYMLINK:

        dst.symlink_to(
            src.resolve(strict=True)
        )

    else:

        shutil.copy2(src, dst)


def save_png(path, array):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 使用PIL保存，兼容中文文件路径
    Image.fromarray(array).save(path)


# ============================================================
# 3. 读取原始类别并建立映射
# ============================================================

def load_classes():

    yaml_path = SRC_ROOT / "data.yaml"

    with open(
        yaml_path,
        "r",
        encoding="utf-8"
    ) as f:

        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, list):

        old_names = dict(enumerate(names))

    else:

        old_names = {
            int(k): v
            for k, v in names.items()
        }

    wall_ids = {
        class_id
        for class_id, name in old_names.items()
        if normalize_name(name) in WALL_NAMES
    }

    if not wall_ids:

        raise ValueError(
            "没有找到cell_wall类别"
        )

    new_names = {}
    old_to_new = {}

    for old_id, name in sorted(old_names.items()):

        if old_id in wall_ids:
            continue

        new_id = len(new_names)

        old_to_new[old_id] = new_id
        new_names[new_id] = name

    if len(new_names) != 7:

        raise ValueError(
            f"预期保留7个实例分割类别，"
            f"实际为{len(new_names)}个"
        )

    print("=" * 80)
    print("类别映射")
    print("=" * 80)

    for old_id, name in sorted(old_names.items()):

        if old_id in wall_ids:

            print(
                f"{old_id}: {name} "
                "-> 细胞壁语义分割"
            )

        else:

            print(
                f"{old_id}: {name} "
                f"-> 实例分割ID {old_to_new[old_id]}"
            )

    return old_names, wall_ids, new_names, old_to_new


# ============================================================
# 4. 读取原先经过审核的负样本
# ============================================================

def load_original_verified_negatives():

    verified_ids = set()

    csv_path = SRC_ROOT / "selected_negatives.csv"

    if not KEEP_VERIFIED_NEGATIVES:
        return verified_ids

    if not csv_path.is_file():

        print(
            "\n未找到原始负样本审核记录，"
            "空标签图像需要重新确认。"
        )

        return verified_ids

    with open(
        csv_path,
        "r",
        encoding="utf-8-sig"
    ) as f:

        for row in csv.DictReader(f):

            if is_verified(row.get("verified", "")):

                verified_ids.add(
                    (
                        row["split"],
                        row["image_id"]
                    )
                )

    print(
        f"\n原始已审核负样本: "
        f"{len(verified_ids)}"
    )

    return verified_ids


# ============================================================
# 5. 读取YOLO多边形标签
# ============================================================

def read_labels(
    label_path,
    old_names,
    wall_ids,
    old_to_new
):

    wall_polygons = []
    instance_lines = []
    instance_counts = Counter()

    if not label_path.is_file():

        raise FileNotFoundError(
            f"缺少标签: {label_path}"
        )

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line_number, line in enumerate(lines, 1):

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if (
            len(parts) < 7
            or (len(parts) - 1) % 2 != 0
        ):

            raise ValueError(
                f"非法多边形: "
                f"{label_path}:{line_number}"
            )

        class_id = int(parts[0])

        if class_id not in old_names:

            raise ValueError(
                f"非法类别ID: {class_id}"
            )

        points = np.asarray(
            parts[1:],
            dtype=np.float64
        ).reshape(-1, 2)

        if not np.isfinite(points).all():

            raise ValueError(
                f"坐标包含NaN或Inf: {label_path}"
            )

        if np.any(points < 0) or np.any(points > 1):

            raise ValueError(
                f"归一化坐标越界: {label_path}"
            )

        if len(np.unique(points, axis=0)) < 3:

            raise ValueError(
                f"有效顶点少于3个: {label_path}"
            )

        # 细胞壁：保存多边形，稍后生成语义Mask
        if class_id in wall_ids:

            wall_polygons.append(points)

        # 其他细胞器：重新编号
        else:

            new_id = old_to_new[class_id]

            instance_lines.append(
                str(new_id)
                + " "
                + " ".join(parts[1:])
            )

            instance_counts[new_id] += 1

    return (
        wall_polygons,
        instance_lines,
        instance_counts
    )


# ============================================================
# 6. 扫描所有图像和标签
# ============================================================

def scan_dataset(
    old_names,
    wall_ids,
    old_to_new,
    verified_ids
):

    records = []
    seen_ids = set()

    for split in SPLITS:

        img_dir = SRC_ROOT / "images" / split
        lbl_dir = SRC_ROOT / "labels" / split

        if not img_dir.is_dir():
            raise FileNotFoundError(img_dir)

        if not lbl_dir.is_dir():
            raise FileNotFoundError(lbl_dir)

        images = sorted(
            p for p in img_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
        )

        for image_path in images:

            image_id = image_path.stem

            if image_id in seen_ids:

                raise ValueError(
                    f"重复图像ID: {image_id}"
                )

            seen_ids.add(image_id)

            relative_path = image_path.relative_to(
                img_dir
            )

            label_path = (
                lbl_dir /
                relative_path.with_suffix(".txt")
            )

            (
                wall_polygons,
                instance_lines,
                instance_counts
            ) = read_labels(
                label_path,
                old_names,
                wall_ids,
                old_to_new
            )

            verified_negative = (
                not wall_polygons
                and not instance_lines
                and (split, image_id) in verified_ids
            )

            records.append({
                "image_id": image_id,
                "split": split,
                "image_path": image_path,
                "relative_path": relative_path,
                "wall_polygons": wall_polygons,
                "instance_lines": instance_lines,
                "instance_counts": instance_counts,
                "verified_negative": verified_negative
            })

    print(f"\n扫描图像数量: {len(records)}")

    return records


# ============================================================
# 7. 生成和读取负样本审核表
# ============================================================

def load_reviews():

    reviews = {}

    if REVIEW_CSV.is_file():

        with open(
            REVIEW_CSV,
            "r",
            encoding="utf-8-sig"
        ) as f:

            for row in csv.DictReader(f):

                key = (
                    row["split"],
                    row["image_id"]
                )

                reviews[key] = row

    return reviews


def prepare_reviews(records):

    old_reviews = load_reviews()

    rows = []

    for record in records:

        wall_count = len(
            record["wall_polygons"]
        )

        organelle_count = len(
            record["instance_lines"]
        )

        # 两种目标均存在，不属于负样本候选
        if wall_count and organelle_count:
            continue

        key = (
            record["split"],
            record["image_id"]
        )

        old = old_reviews.get(key, {})

        verified = record["verified_negative"]

        rows.append({
            "image_id": record["image_id"],
            "split": record["split"],
            "image_path": str(record["image_path"]),
            "wall_instances": wall_count,
            "organelle_instances": organelle_count,

            "wall_absent": (
                0 if wall_count
                else 1 if verified
                else old.get("wall_absent", "")
            ),

            "organelles_absent": (
                0 if organelle_count
                else 1 if verified
                else old.get("organelles_absent", "")
            )
        })

    save_csv(
        REVIEW_CSV,
        rows,
        REVIEW_FIELDS
    )

    print(f"\n负样本审核表: {REVIEW_CSV}")
    print("wall_absent=1：确认没有细胞壁")
    print("organelles_absent=1：确认没有其他7类目标")
    print("空白或0：不作为对应任务的负样本")


# ============================================================
# 8. 生成细胞壁语义分割Mask
# ============================================================

def create_wall_mask(
    image_path,
    polygons
):

    # 读取原始图像尺寸，不缩放图像
    with Image.open(image_path) as image:

        width, height = image.size

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for polygon in polygons:

        # 归一化坐标恢复为像素坐标
        points = polygon.copy()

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

        # 逐个填充，保证重叠区域取并集
        cv2.fillPoly(
            mask,
            [points],
            color=1
        )

    return mask


# ============================================================
# 9. 判断是否保留图像
# ============================================================

def semantic_sample_type(record, review):

    if record["wall_polygons"]:

        return "positive"

    if record["verified_negative"]:

        return "negative"

    if is_verified(review.get("wall_absent", "")):

        return "negative"

    if AUTO_SEM_NEGATIVE:

        return "negative"

    return "excluded"


def instance_sample_type(record, review):

    if record["instance_lines"]:

        return "positive"

    if record["verified_negative"]:

        return "negative"

    if is_verified(
        review.get("organelles_absent", "")
    ):

        return "negative"

    if AUTO_INS_NEGATIVE:

        return "negative"

    return "excluded"


# ============================================================
# 10. 构建语义分割数据集
# ============================================================

def build_semantic_dataset(records, reviews):

    if SEM_ROOT.exists():

        raise FileExistsError(
            f"输出目录已经存在: {SEM_ROOT}"
        )

    statistics = []
    manifest = []

    for split in SPLITS:

        img_dir = SEM_ROOT / "images" / split
        mask_dir = SEM_ROOT / "masks" / split

        img_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        counts = Counter()

        total_pixels = 0
        total_wall_pixels = 0

        for record in records:

            if record["split"] != split:
                continue

            key = (
                split,
                record["image_id"]
            )

            review = reviews.get(key, {})

            sample_type = semantic_sample_type(
                record,
                review
            )

            counts[sample_type] += 1

            if sample_type == "excluded":
                continue

            relative_path = record["relative_path"]

            dst_image = img_dir / relative_path

            dst_mask = (
                mask_dir /
                relative_path.with_suffix(".png")
            )

            # 生成原始分辨率的语义Mask
            mask = create_wall_mask(
                record["image_path"],
                record["wall_polygons"]
            )

            wall_pixels = int(
                np.count_nonzero(mask == 1)
            )

            if (
                sample_type == "positive"
                and wall_pixels == 0
            ):

                raise ValueError(
                    f"细胞壁Mask为空: "
                    f"{record['image_id']}"
                )

            save_image(
                record["image_path"],
                dst_image
            )

            # 训练Mask仅包含0和1
            save_png(
                dst_mask,
                mask
            )

            # 独立的可视化Mask，方便检查
            if SAVE_MASK_PREVIEW:

                preview_path = (
                    SEM_ROOT
                    / "mask_preview"
                    / split
                    / relative_path.with_suffix(".png")
                )

                save_png(
                    preview_path,
                    mask * 255
                )

            total_pixels += mask.size
            total_wall_pixels += wall_pixels

            manifest.append({
                "image_id": record["image_id"],
                "split": split,
                "sample_type": sample_type,
                "wall_instances": len(
                    record["wall_polygons"]
                ),
                "wall_pixels": wall_pixels,
                "total_pixels": mask.size,
                "wall_ratio": wall_pixels / mask.size,
                "image_path": str(dst_image),
                "mask_path": str(dst_mask)
            })

        statistics.append({
            "split": split,
            "positive_images": counts["positive"],
            "negative_images": counts["negative"],
            "excluded_images": counts["excluded"],
            "total_images": (
                counts["positive"]
                + counts["negative"]
            ),
            "wall_pixels": total_wall_pixels,
            "total_pixels": total_pixels,
            "wall_pixel_ratio": (
                total_wall_pixels / total_pixels
                if total_pixels else 0
            )
        })

        if counts["positive"] == 0:

            raise RuntimeError(
                f"语义分割{split}没有正样本"
            )

    # YOLO26语义分割配置
    # 明确声明背景和细胞壁两个像素类别
    save_yaml(
        SEM_ROOT / "data.yaml",
        {
            "path": str(SEM_ROOT.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "masks_dir": "masks",
            "nc": 2,
            "names": {
                0: "background",
                1: "cell_wall"
            }
        }
    )

    save_csv(
        SEM_ROOT / "dataset_statistics.csv",
        statistics,
        list(statistics[0].keys())
    )

    save_csv(
        SEM_ROOT / "image_manifest.csv",
        manifest,
        list(manifest[0].keys())
    )

    print("\n" + "=" * 80)
    print("细胞壁语义分割数据集构建完成")
    print("=" * 80)

    for row in statistics:

        print(
            f"{row['split']:5s} | "
            f"正样本: {row['positive_images']:5d} | "
            f"负样本: {row['negative_images']:5d} | "
            f"排除: {row['excluded_images']:5d} | "
            f"细胞壁像素占比: "
            f"{row['wall_pixel_ratio']:.2%}"
        )

    print(f"\n输出目录: {SEM_ROOT}")


# ============================================================
# 11. 构建7类实例分割数据集
# ============================================================

def build_instance_dataset(
    records,
    reviews,
    new_names
):

    if INS_ROOT.exists():

        raise FileExistsError(
            f"输出目录已经存在: {INS_ROOT}"
        )

    statistics = []
    manifest = []

    class_instances = {
        split: Counter()
        for split in SPLITS
    }

    class_images = {
        split: Counter()
        for split in SPLITS
    }

    for split in SPLITS:

        img_dir = INS_ROOT / "images" / split
        lbl_dir = INS_ROOT / "labels" / split

        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        counts = Counter()

        for record in records:

            if record["split"] != split:
                continue

            key = (
                split,
                record["image_id"]
            )

            review = reviews.get(key, {})

            sample_type = instance_sample_type(
                record,
                review
            )

            counts[sample_type] += 1

            if sample_type == "excluded":
                continue

            relative_path = record["relative_path"]

            dst_image = img_dir / relative_path

            dst_label = (
                lbl_dir /
                relative_path.with_suffix(".txt")
            )

            save_image(
                record["image_path"],
                dst_image
            )

            dst_label.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            lines = record["instance_lines"]

            content = (
                "\n".join(lines) + "\n"
                if lines else ""
            )

            dst_label.write_text(
                content,
                encoding="utf-8"
            )

            class_instances[split].update(
                record["instance_counts"]
            )

            class_images[split].update(
                record["instance_counts"].keys()
            )

            manifest.append({
                "image_id": record["image_id"],
                "split": split,
                "sample_type": sample_type,
                "instance_count": len(lines),
                "removed_wall_instances": len(
                    record["wall_polygons"]
                ),
                "image_path": str(dst_image)
            })

        statistics.append({
            "split": split,
            "positive_images": counts["positive"],
            "negative_images": counts["negative"],
            "excluded_images": counts["excluded"],
            "total_images": (
                counts["positive"]
                + counts["negative"]
            ),
            "instance_count": sum(
                class_instances[split].values()
            )
        })

        if counts["positive"] == 0:

            raise RuntimeError(
                f"实例分割{split}没有正样本"
            )

    # 生成YOLO实例分割配置
    save_yaml(
        INS_ROOT / "data.yaml",
        {
            "path": str(INS_ROOT.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(new_names),
            "names": new_names
        }
    )

    # 统计各类别数量
    class_statistics = []

    for class_id, name in new_names.items():

        row = {
            "class_id": class_id,
            "class_name": name,
            "image_count": sum(
                class_images[s][class_id]
                for s in SPLITS
            ),
            "instance_count": sum(
                class_instances[s][class_id]
                for s in SPLITS
            )
        }

        for split in SPLITS:

            row[f"{split}_images"] = (
                class_images[split][class_id]
            )

            row[f"{split}_instances"] = (
                class_instances[split][class_id]
            )

        class_statistics.append(row)

    save_csv(
        INS_ROOT / "class_statistics.csv",
        class_statistics,
        list(class_statistics[0].keys())
    )

    save_csv(
        INS_ROOT / "dataset_statistics.csv",
        statistics,
        list(statistics[0].keys())
    )

    save_csv(
        INS_ROOT / "image_manifest.csv",
        manifest,
        list(manifest[0].keys())
    )

    print("\n" + "=" * 80)
    print("7类实例分割数据集构建完成")
    print("=" * 80)

    for row in statistics:

        print(
            f"{row['split']:5s} | "
            f"正样本: {row['positive_images']:5d} | "
            f"负样本: {row['negative_images']:5d} | "
            f"排除: {row['excluded_images']:5d} | "
            f"实例: {row['instance_count']:6d}"
        )

    print("\n各类别统计:")

    for row in class_statistics:

        print(
            f"{row['class_id']:2d} | "
            f"{row['class_name']:25s} | "
            f"图像: {row['image_count']:5d} | "
            f"实例: {row['instance_count']:6d}"
        )

    print(f"\n输出目录: {INS_ROOT}")


# ============================================================
# 12. 主函数
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["prepare", "build"],
        default="build"
    )

    parser.add_argument(
        "--only",
        choices=["both", "semantic", "instance"],
        default="both"
    )

    args = parser.parse_args()

    if args.mode == "build":

        targets = []

        if args.only in {"both", "semantic"}:
            targets.append(SEM_ROOT)

        if args.only in {"both", "instance"}:
            targets.append(INS_ROOT)

        for target in targets:

            if target.exists():
                raise FileExistsError(
                    f"输出目录已经存在: {target}"
                )

    (
        old_names,
        wall_ids,
        new_names,
        old_to_new
    ) = load_classes()

    verified_ids = (
        load_original_verified_negatives()
    )

    records = scan_dataset(
        old_names,
        wall_ids,
        old_to_new,
        verified_ids
    )

    # 生成审核表，保留之前的审核结果
    prepare_reviews(records)

    if args.mode == "prepare":
        return

    reviews = load_reviews()

    if args.only in {"both", "semantic"}:

        build_semantic_dataset(
            records,
            reviews
        )

    if args.only in {"both", "instance"}:

        build_instance_dataset(
            records,
            reviews,
            new_names
        )

    print("\n" + "=" * 80)
    print("数据集处理完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
