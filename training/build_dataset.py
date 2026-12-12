# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/build_dataset.py (SHA-256 bb65fbe41ed50fe7bfe7839b4993ba166dde8dc944ba1fea057490d0f349543a)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (2 occurrence(s)); everything else is unchanged.


import os
import json
import csv
import math
import random
import shutil
import argparse
import re
import yaml

from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# 1. 参数配置
# ============================================================

# 原始JSON数据集
SRC_ROOT = Path(os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "20261123"))

# 原有YOLO数据集，用于保持类别ID顺序
BASE_ROOT = Path(
    os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "20261123_img100_gt800")
)

# 类别筛选条件
MIN_IMAGES = 100
MIN_INSTANCES = 800

# 负样本占最终训练集图像总数的比例
NEGATIVE_RATIO = 0.10

# 是否使用软链接
USE_SYMLINK = True
# 是否跳过无效多边形
SKIP_INVALID_POLYGON = True

# 无效标注报告
INVALID_REPORT = SRC_ROOT.parent / (
    f"{SRC_ROOT.name}_invalid_annotations.csv"
)
# 是否要求人工确认负样本
REQUIRE_VERIFIED_NEGATIVE = True

RANDOM_SEED = 42

SPLITS = ["train", "val", "test"]

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

# 输出目录
DST_ROOT = SRC_ROOT.parent / (
    f"{SRC_ROOT.name}_img{MIN_IMAGES}"
    f"_gt{MIN_INSTANCES}_merged"
    f"_neg{NEGATIVE_RATIO * 100:g}_verified{int(REQUIRE_VERIFIED_NEGATIVE)}"
)

# 候选负样本审核表
REVIEW_CSV = SRC_ROOT.parent / (
    f"{SRC_ROOT.name}_merged_negative_candidates.csv"
)


# ============================================================
# 2. 类别合并映射表
# ============================================================

CLASS_ALIASES = {

    # 细胞壁
    "cell_wall": "cell_wall",
    "cell_well": "cell_wall",

    # 细胞核
    "nucleus": "nucleus",
    "细胞核": "nucleus",

    # 内质网
    "内质网": "endoplasmic_reticulum",
    "endoplasmic_reticulum": "endoplasmic_reticulum",

    # 质体小球
    "质体小球plastoglobule": "plastoglobule",
    "质体小球": "plastoglobule",
    "plastoglobule": "plastoglobule",

    # 脂滴
    "脂滴_lipid_droplet": "lipid_droplet",
    "lipid_droplet": "lipid_droplet",

    # 淀粉粒
    "starch": "starch_granule",
    "starch_granule": "starch_granule",
}


def normalize_class_name(name):

    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"非法类别名称: {name}")

    # 去除首尾空格，统一英文大小写
    name = name.strip().lower()

    # 空格、连字符转换为下划线
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"_+", "_", name)

    return CLASS_ALIASES.get(name, name)


# ============================================================
# 3. 基础工具函数
# ============================================================

def read_json(path):

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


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


def copy_image(src, dst):

    dst.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if USE_SYMLINK:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


# ============================================================
# 4. 多边形坐标处理及重复标注检查
# ============================================================

def normalize_polygon(polygon, width, height):

    if not isinstance(polygon, list):
        raise ValueError("polygon不是列表")

    if width <= 0 or height <= 0:
        raise ValueError("非法图像尺寸")

    points = []

    for point in polygon:

        if not isinstance(point, (list, tuple)):
            raise ValueError("非法多边形坐标")

        if len(point) != 2:
            raise ValueError("多边形坐标必须包含x和y")

        x = float(point[0])
        y = float(point[1])

        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("坐标存在NaN或Inf")

        # 允许最多1像素的边界误差
        if (
            x < -1 or x > width + 1
            or y < -1 or y > height + 1
        ):
            raise ValueError(
                f"多边形坐标越界: {x}, {y}"
            )

        x = min(max(x / width, 0.0), 1.0)
        y = min(max(y / height, 0.0), 1.0)

        # 去除连续重复顶点
        if not points or points[-1] != (x, y):
            points.append((x, y))

    # 去掉首尾重复顶点
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()

    if len(set(points)) < 3:
        raise ValueError("多边形有效顶点少于3个")

    # 检查多边形面积
    area = abs(
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
    ) / 2

    if area <= 0:
        raise ValueError("多边形面积为0")

    return points


def polygon_signature(points):

    """
    生成多边形唯一签名。

    即使起始顶点不同或顶点顺序相反，
    相同多边形也会得到相同签名。
    """

    def canonical(sequence):

        sequence = tuple(sequence)
        minimum = min(sequence)

        return min(
            sequence[i:] + sequence[:i]
            for i, point in enumerate(sequence)
            if point == minimum
        )

    return min(
        canonical(points),
        canonical(list(reversed(points)))
    )


def polygon_to_yolo(class_id, points):

    coordinates = []

    for x, y in points:

        coordinates.extend([
            f"{x:.8f}",
            f"{y:.8f}"
        ])

    return (
        str(class_id)
        + " "
        + " ".join(coordinates)
    )


# ============================================================
# 5. 扫描原始JSON并合并类别
# ============================================================

def scan_annotations():
    invalid_records = []
    invalid_image_ids = set()
    invalid_counts = Counter()
    records = []

    seen_ids = set()
    seen_images = set()

    original_counts = Counter()
    merged_counts = Counter()

    duplicate_counts = Counter()
    alias_counts = Counter()

    json_files = sorted(
        SRC_ROOT.rglob("*.json")
    )

    print("=" * 80)
    print("扫描原始JSON并合并类别")
    print("=" * 80)

    required_fields = {
        "image_id",
        "image_file",
        "width",
        "height",
        "split",
        "objects"
    }

    for json_path in json_files:

        data = read_json(json_path)

        if not isinstance(data, dict):
            continue

        # 跳过dataset.json、classes.json等配置文件
        if not required_fields.issubset(data):

            if "image_id" in data and "objects" in data:
                raise ValueError(
                    f"图像标注缺少必要字段: {json_path}"
                )

            continue

        image_id = str(data["image_id"])
        split = data["split"]

        if (
            not image_id
            or Path(image_id).name != image_id
            or image_id in {".", ".."}
        ):
            raise ValueError(f"非法图像ID: {image_id}")

        if image_id in seen_ids:
            raise ValueError(
                f"重复图像ID: {image_id}"
            )

        seen_ids.add(image_id)

        if split not in SPLITS:
            raise ValueError(
                f"未知数据集划分: {split}"
            )

        image_path = (
            SRC_ROOT / data["image_file"]
        ).resolve()

        if not image_path.is_file():
            raise FileNotFoundError(
                f"图像不存在: {image_path}"
            )

        if image_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(
                f"不支持的图像格式: {image_path}"
            )

        if image_path in seen_images:
            raise ValueError(
                f"重复图像路径: {image_path}"
            )

        seen_images.add(image_path)

        width = float(data["width"])
        height = float(data["height"])

        if not all(
            math.isfinite(v) and v > 0
            for v in (width, height)
        ):
            raise ValueError(f"非法图像尺寸: {json_path}")

        if not isinstance(data["objects"], list):
            raise ValueError(f"objects格式错误: {json_path}")

        merged_objects = []
        seen_polygons = set()

        for obj_index, obj in enumerate(data["objects"]):

            original_name = obj["class_name"]

            # 类别名称归一化
            class_name = normalize_class_name(
                original_name
            )

            original_counts[original_name] += 1

            if original_name != class_name:

                alias_counts[
                    (original_name, class_name)
                ] += 1

            # 归一化多边形
            try:

                points = normalize_polygon(
                    obj["polygon"],
                    width,
                    height
                )

            except (ValueError, TypeError, KeyError) as e:

                invalid_counts[class_name] += 1
                invalid_image_ids.add(image_id)

                invalid_records.append({
                    "image_id": image_id,
                    "split": split,
                    "image_path": str(image_path),
                    "json_path": str(json_path),
                    "object_index": obj_index,
                    "original_class": original_name,
                    "merged_class": class_name,
                    "reason": str(e),
                    "polygon": json.dumps(
                        obj.get("polygon"),
                        ensure_ascii=False
                    )
                })

                if not SKIP_INVALID_POLYGON:

                    raise ValueError(
                        f"无效标注: {json_path}\n"
                        f"类别: {original_name}\n"
                        f"原因: {e}"
                    ) from e

                print(
                    f"[WARNING] 跳过无效标注 | "
                    f"{image_id} | "
                    f"{original_name} | "
                    f"{e}"
                )

                continue

            # 检查合并后是否出现完全重复标注
            signature = (
                class_name,
                polygon_signature(points)
            )

            if signature in seen_polygons:

                duplicate_counts[class_name] += 1

                continue

            seen_polygons.add(signature)

            merged_objects.append({
                "original_class_name": original_name,
                "class_name": class_name,
                "points": points
            })

            merged_counts[class_name] += 1

        records.append({
            "image_id": image_id,
            "split": split,
            "image_path": image_path,
            "json_path": json_path,
            "objects": merged_objects,
            "has_invalid_annotation": (
                image_id in invalid_image_ids
            )
        })

    if not records:
        raise RuntimeError("没有找到有效图像标注")

    print(f"扫描JSON文件: {len(json_files)}")
    print(f"有效图像数量: {len(records)}")
    print(f"合并前类别数: {len(original_counts)}")
    print(f"合并后类别数: {len(merged_counts)}")
    print(f"合并前实例数: {sum(original_counts.values())}")
    print(f"合并后实例数: {sum(merged_counts.values())}")
    print(f"删除重复实例: {sum(duplicate_counts.values())}")

    print("\n类别合并详情:")

    for (old, new), count in sorted(
        alias_counts.items()
    ):
        print(f"{old:30s} -> {new:30s} {count:6d}")

    return (
        records,
        original_counts,
        merged_counts,
        duplicate_counts,
        alias_counts
    )


# ============================================================
# 6. 重新统计各类别
# ============================================================

def calculate_statistics(records):

    image_sets = defaultdict(set)
    instance_counts = Counter()

    split_image_sets = {
        split: defaultdict(set)
        for split in SPLITS
    }

    split_instance_counts = {
        split: Counter()
        for split in SPLITS
    }

    for record in records:

        image_id = record["image_id"]
        split = record["split"]

        for obj in record["objects"]:

            name = obj["class_name"]

            image_sets[name].add(image_id)
            instance_counts[name] += 1

            split_image_sets[split][name].add(
                image_id
            )

            split_instance_counts[split][name] += 1

    rows = []

    for name in instance_counts:

        image_count = len(image_sets[name])
        instance_count = instance_counts[name]

        row = {
            "class_name": name,
            "image_count": image_count,
            "instance_count": instance_count,
            "avg_instances_per_image": round(
                instance_count / image_count,
                2
            )
        }

        for split in SPLITS:

            row[f"{split}_images"] = len(
                split_image_sets[split][name]
            )

            row[f"{split}_instances"] = (
                split_instance_counts[split][name]
            )

        row["selected"] = int(
            image_count >= MIN_IMAGES
            and instance_count > MIN_INSTANCES
        )

        rows.append(row)

    rows.sort(
        key=lambda x: x["image_count"],
        reverse=True
    )

    return rows


# ============================================================
# 7. 筛选类别，并尽量保持原有类别ID
# ============================================================

def select_classes(statistics):

    selected = {
        row["class_name"]
        for row in statistics
        if row["selected"] == 1
    }

    if not selected:
        raise RuntimeError("没有类别满足筛选条件")

    base_yaml = BASE_ROOT / "data.yaml"

    old_names = []

    if base_yaml.is_file():

        with open(
            base_yaml,
            "r",
            encoding="utf-8"
        ) as f:

            config = yaml.safe_load(f)

        names = config["names"]

        if isinstance(names, dict):

            old_names = [
                names[k]
                for k in sorted(
                    names,
                    key=lambda x: int(x)
                )
            ]

        else:
            old_names = list(names)

    # 优先沿用原有类别顺序
    ordered_classes = []

    for old_name in old_names:

        name = normalize_class_name(old_name)

        if (
            name in selected
            and name not in ordered_classes
        ):
            ordered_classes.append(name)

    # 新达到筛选标准的类别追加到最后
    for name in sorted(selected):

        if name not in ordered_classes:
            ordered_classes.append(name)

    class_to_id = {
        name: i
        for i, name in enumerate(ordered_classes)
    }

    print("\n" + "=" * 80)
    print("最终筛选类别")
    print("=" * 80)

    for class_id, name in enumerate(ordered_classes):

        row = next(
            r for r in statistics
            if r["class_name"] == name
        )

        print(
            f"{class_id:2d} | "
            f"{name:30s} | "
            f"图像: {row['image_count']:5d} | "
            f"实例: {row['instance_count']:6d}"
        )

    print(f"\n最终类别数量: {len(ordered_classes)}")

    # 检查旧类别ID是否发生变化
    for old_id, old_name in enumerate(old_names):

        name = normalize_class_name(old_name)
        new_id = class_to_id.get(name)

        if new_id != old_id:

            print(
                f"警告：类别ID发生变化: "
                f"{old_name}, "
                f"旧ID={old_id}, 新ID={new_id}"
            )

    return ordered_classes, class_to_id


# ============================================================
# 8. 划分正样本和候选负样本
# ============================================================

def split_positive_negative(
    records,
    class_to_id
):

    positives = {
        split: []
        for split in SPLITS
    }

    candidates = []

    target_classes = set(class_to_id)

    for record in records:

        selected_objects = [
            obj
            for obj in record["objects"]
            if obj["class_name"] in target_classes
        ]

        if selected_objects:

            positive_record = record.copy()

            positive_record["objects"] = (
                selected_objects
            )

            positives[record["split"]].append(
                positive_record
            )

        else:

            other_counts = Counter(
                obj["class_name"]
                for obj in record["objects"]
            )

            candidates.append({
                "image_id": record["image_id"],
                "split": record["split"],
                "image_path": str(record["image_path"]),
                "json_path": str(record["json_path"]),
                "other_classes": "; ".join(
                    f"{name}:{count}"
                    for name, count in other_counts.items()
                ),
                "object_count": sum(
                    other_counts.values()
                ),
                "target_classes": ";".join(
                    sorted(target_classes)
                ),
                "verified": "",
                "priority": 0
            })

    print("\n" + "=" * 80)
    print("正负样本统计")
    print("=" * 80)

    for split in SPLITS:

        negative_count = sum(
            row["split"] == split
            for row in candidates
        )

        print(
            f"{split:5s} | "
            f"正样本: {len(positives[split]):5d} | "
            f"候选负样本: {negative_count:5d}"
        )

    return positives, candidates


# ============================================================
# 9. 生成候选负样本审核表
# ============================================================

REVIEW_FIELDS = [
    "image_id",
    "split",
    "image_path",
    "json_path",
    "other_classes",
    "object_count",
    "target_classes",
    "verified",
    "priority"
]


def review_key(row):

    return (
        row["image_id"],
        row["split"],
        row["json_path"],
        row["target_classes"]
    )


def read_reviews():

    reviews = {}

    if REVIEW_CSV.is_file():

        with open(
            REVIEW_CSV,
            "r",
            encoding="utf-8-sig"
        ) as f:

            for row in csv.DictReader(f):

                key = review_key(row)

                if key in reviews:
                    raise ValueError(
                        f"重复审核记录: {key}"
                    )

                reviews[key] = row

    return reviews


def export_review_csv(candidates):

    old_reviews = read_reviews()

    for row in candidates:

        old = old_reviews.get(
            review_key(row)
        )

        # 仅保留目标类别一致的审核结果
        if old:

            row["verified"] = old.get(
                "verified", ""
            )

            row["priority"] = old.get(
                "priority", 0
            )

    save_csv(
        REVIEW_CSV,
        candidates,
        REVIEW_FIELDS
    )

    print(f"\n候选负样本审核表: {REVIEW_CSV}")
    print("verified=1：确认图像不存在任何目标类别")
    print("verified=0：存在目标或不确定")
    print("priority=1：困难负样本，优先加入")


# ============================================================
# 10. 选择最终负样本
# ============================================================

def select_negatives(
    positives,
    candidates,
    without_negatives=False
):

    selected = {
        split: []
        for split in SPLITS
    }

    if without_negatives:
        return selected

    if not 0 <= NEGATIVE_RATIO < 1:
        raise ValueError("NEGATIVE_RATIO必须在[0,1)之间")

    if REQUIRE_VERIFIED_NEGATIVE:

        if not REVIEW_CSV.is_file():
            raise FileNotFoundError(
                "请先执行 --mode prepare 并审核负样本"
            )

        reviews = read_reviews()

        available = []

        for row in candidates:

            review = reviews.get(
                review_key(row)
            )

            if review is None:
                continue

            verified = str(
                review.get("verified", "")
            ).strip().lower()

            if verified not in {"1", "true", "yes"}:
                continue

            row = row.copy()

            row["verified"] = 1
            row["priority"] = int(
                float(review.get("priority") or 0)
            )

            available.append(row)

    else:

        print("\n警告：未启用人工审核")
        print("请确认原始目标类别标注完整")

        available = candidates

    rng = random.Random(RANDOM_SEED)

    print("\n" + "=" * 80)
    print("选择负样本")
    print("=" * 80)

    for split in SPLITS:

        pool = [
            row
            for row in available
            if row["split"] == split
        ]

        positive_count = len(
            positives[split]
        )

        if split == "train":

            target_count = math.floor(
                positive_count * NEGATIVE_RATIO
                / (1 - NEGATIVE_RATIO)
            )

        else:

            # 验证集和测试集使用所有审核通过的负样本
            target_count = len(pool)

        rng.shuffle(pool)

        # 困难负样本优先
        pool.sort(
            key=lambda x: int(x["priority"]),
            reverse=True
        )

        actual_count = min(
            target_count,
            len(pool)
        )

        selected[split] = pool[:actual_count]

        total_count = positive_count + actual_count

        ratio = (
            actual_count / total_count
            if total_count else 0
        )

        print(
            f"{split:5s} | "
            f"计划负样本: {target_count:5d} | "
            f"实际加入: {actual_count:5d} | "
            f"实际比例: {ratio:.2%}"
        )

        if actual_count < target_count:

            print(
                f"  警告：{split} 可用负样本不足"
            )

        if (
            split == "train"
            and target_count > 0
            and actual_count == 0
        ):

            raise RuntimeError(
                "没有可用的训练负样本。"
                "请审核候选图像，"
                "或使用 --without-negatives"
            )

    return selected


# ============================================================
# 11. 构建新的YOLO分割数据集
# ============================================================

def build_dataset(
    dst_root,
    ordered_classes,
    class_to_id,
    positives,
    negatives,
    statistics,
    original_counts,
    merged_counts,
    duplicate_counts,
    alias_counts,
    requested_negative_ratio
):

    if dst_root.exists():

        raise FileExistsError(
            f"输出目录已经存在: {dst_root}\n"
            "为保护已有数据，不会自动覆盖"
        )

    for split in SPLITS:

        if not positives[split]:

            raise RuntimeError(
                f"{split} 没有正样本"
            )

    dst_root.mkdir(
        parents=True,
        exist_ok=False
    )

    manifest = []
    split_statistics = {}

    for split in SPLITS:

        img_dir = dst_root / "images" / split
        lbl_dir = dst_root / "labels" / split

        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        # ----------------------------------------------------
        # 11.1 写入正样本
        # ----------------------------------------------------

        instance_count = 0

        for record in positives[split]:

            image_id = record["image_id"]
            src_image = record["image_path"]

            dst_image = img_dir / (
                image_id + src_image.suffix.lower()
            )

            dst_label = lbl_dir / (
                image_id + ".txt"
            )

            copy_image(src_image, dst_image)

            lines = []

            for obj in record["objects"]:

                class_id = class_to_id[
                    obj["class_name"]
                ]

                line = polygon_to_yolo(
                    class_id,
                    obj["points"]
                )

                lines.append(line)

            dst_label.write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8"
            )

            instance_count += len(lines)

            manifest.append({
                "image_id": image_id,
                "split": split,
                "sample_type": "positive",
                "source_image": str(src_image),
                "output_image": str(dst_image),
                "instance_count": len(lines)
            })

        # ----------------------------------------------------
        # 11.2 写入负样本
        # ----------------------------------------------------

        for record in negatives[split]:

            image_id = record["image_id"]
            src_image = Path(record["image_path"])

            dst_image = img_dir / (
                image_id + src_image.suffix.lower()
            )

            dst_label = lbl_dir / (
                image_id + ".txt"
            )

            if dst_image.exists() or dst_label.exists():

                raise RuntimeError(
                    f"重复输出图像: {image_id}"
                )

            copy_image(src_image, dst_image)

            # 负样本使用空TXT标签
            dst_label.write_text(
                "",
                encoding="utf-8"
            )

            manifest.append({
                "image_id": image_id,
                "split": split,
                "sample_type": "negative",
                "source_image": str(src_image),
                "output_image": str(dst_image),
                "instance_count": 0
            })

        positive_count = len(
            positives[split]
        )

        negative_count = len(
            negatives[split]
        )

        total_count = (
            positive_count + negative_count
        )

        split_statistics[split] = {
            "positive_images": positive_count,
            "negative_images": negative_count,
            "total_images": total_count,
            "instance_count": instance_count,
            "negative_ratio": (
                negative_count / total_count
                if total_count else 0
            )
        }

    # ========================================================
    # 12. 生成data.yaml
    # ========================================================

    yaml_config = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(ordered_classes),
        "names": {
            i: name
            for i, name in enumerate(ordered_classes)
        }
    }

    with open(
        dst_root / "data.yaml",
        "w",
        encoding="utf-8"
    ) as f:

        yaml.safe_dump(
            yaml_config,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    # ========================================================
    # 13. 保存类别合并记录
    # ========================================================

    merge_rows = []

    for (old, new), count in sorted(
        alias_counts.items()
    ):

        merge_rows.append({
            "original_class": old,
            "merged_class": new,
            "instance_count": count
        })

    save_csv(
        dst_root / "class_merge_report.csv",
        merge_rows,
        [
            "original_class",
            "merged_class",
            "instance_count"
        ]
    )

    # 保存删除的重复标注统计
    duplicate_rows = [
        {
            "class_name": name,
            "removed_duplicates": count
        }
        for name, count in duplicate_counts.items()
    ]

    save_csv(
        dst_root / "duplicate_report.csv",
        duplicate_rows,
        [
            "class_name",
            "removed_duplicates"
        ]
    )

    # ========================================================
    # 14. 保存所有类别统计
    # ========================================================

    save_csv(
        dst_root / "all_class_statistics.csv",
        statistics,
        list(statistics[0].keys())
    )

    selected_statistics = []

    for class_id, name in enumerate(
        ordered_classes
    ):

        row = next(
            r for r in statistics
            if r["class_name"] == name
        )

        selected_statistics.append({
            "class_id": class_id,
            **row
        })

    save_csv(
        dst_root / "class_statistics.csv",
        selected_statistics,
        list(selected_statistics[0].keys())
    )

    # ========================================================
    # 15. 保存图像清单及负样本清单
    # ========================================================

    save_csv(
        dst_root / "image_manifest.csv",
        manifest,
        [
            "image_id",
            "split",
            "sample_type",
            "source_image",
            "output_image",
            "instance_count"
        ]
    )

    negative_rows = [
        row
        for split in SPLITS
        for row in negatives[split]
    ]

    save_csv(
        dst_root / "selected_negatives.csv",
        negative_rows,
        REVIEW_FIELDS
    )

    # ========================================================
    # 16. 保存classes.json
    # ========================================================

    save_json(
        dst_root / "classes.json",
        {
            "classes": ordered_classes,
            "counts": {
                row["class_name"]: row["instance_count"]
                for row in selected_statistics
            },
            "image_counts": {
                row["class_name"]: row["image_count"]
                for row in selected_statistics
            },
            "class_aliases": CLASS_ALIASES
        }
    )

    # ========================================================
    # 17. 保存dataset.json
    # ========================================================

    dataset_info = {

        "dataset_name": dst_root.name,
        "annotation_mode": "segmentation",
        "source_root": str(SRC_ROOT),
        "export_root": str(dst_root),

        "original_class_count": len(
            original_counts
        ),

        "merged_class_count": len(
            merged_counts
        ),

        "selected_class_count": len(
            ordered_classes
        ),

        "min_images": MIN_IMAGES,
        "min_instances_exclusive": MIN_INSTANCES,

        "target_train_negative_ratio": (
            requested_negative_ratio
        ),

        "removed_duplicate_instances": sum(
            duplicate_counts.values()
        ),

        "image_count": sum(
            s["total_images"]
            for s in split_statistics.values()
        ),

        "positive_image_count": sum(
            s["positive_images"]
            for s in split_statistics.values()
        ),

        "negative_image_count": sum(
            s["negative_images"]
            for s in split_statistics.values()
        ),

        "object_count": sum(
            s["instance_count"]
            for s in split_statistics.values()
        ),

        "split_statistics": split_statistics,

        "class_counts": {
            row["class_name"]: row["instance_count"]
            for row in selected_statistics
        },

        "class_statistics": selected_statistics,

        "random_seed": RANDOM_SEED
    }

    save_json(
        dst_root / "dataset.json",
        dataset_info
    )

    # ========================================================
    # 18. 输出最终结果
    # ========================================================

    print("\n" + "=" * 90)
    print("合并数据集构建完成")
    print("=" * 90)

    for split, stats in split_statistics.items():

        print(
            f"{split:5s} | "
            f"正样本: {stats['positive_images']:5d} | "
            f"负样本: {stats['negative_images']:5d} | "
            f"总图像: {stats['total_images']:5d} | "
            f"负样本比例: {stats['negative_ratio']:.2%} | "
            f"实例: {stats['instance_count']:6d}"
        )

    print("\n最终类别:")

    for row in selected_statistics:

        print(
            f"{row['class_id']:2d} | "
            f"{row['class_name']:30s} | "
            f"图像: {row['image_count']:5d} | "
            f"实例: {row['instance_count']:6d}"
        )

    print(f"\n最终类别数: {len(ordered_classes)}")
    print(f"总图像数: {dataset_info['image_count']}")
    print(f"总实例数: {dataset_info['object_count']}")
    print(f"重复标注删除数: {sum(duplicate_counts.values())}")
    print(f"\n输出目录: {dst_root}")
    print(f"YOLO配置: {dst_root / 'data.yaml'}")


# ============================================================
# 19. 主函数
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="合并同义类别并构建YOLO分割数据集"
    )

    parser.add_argument(
        "--mode",
        choices=["prepare", "build"],
        default="prepare"
    )

    parser.add_argument(
        "--without-negatives",
        action="store_true",
        help="不加入任何纯负样本"
    )

    args = parser.parse_args()

    (
        records,
        original_counts,
        merged_counts,
        duplicate_counts,
        alias_counts
    ) = scan_annotations()

    # 重新统计类别
    statistics = calculate_statistics(
        records
    )

    # 根据合并后的统计结果筛选类别
    ordered_classes, class_to_id = select_classes(
        statistics
    )

    # 重新筛选正负样本
    positives, candidates = split_positive_negative(
        records,
        class_to_id
    )

    # 准备模式：生成审核表和合并统计
    if args.mode == "prepare":

        export_review_csv(candidates)

        stats_path = SRC_ROOT.parent / (
            f"{SRC_ROOT.name}_merged_class_statistics.csv"
        )

        save_csv(
            stats_path,
            statistics,
            list(statistics[0].keys())
        )

        print(f"\n合并后的类别统计: {stats_path}")

        return

    # 正式构建模式
    negatives = select_negatives(
        positives,
        candidates,
        without_negatives=args.without_negatives
    )

    dst_root = DST_ROOT
    requested_negative_ratio = NEGATIVE_RATIO

    if args.without_negatives:

        requested_negative_ratio = 0.0

        dst_root = SRC_ROOT.parent / (
            f"{SRC_ROOT.name}_img{MIN_IMAGES}"
            f"_gt{MIN_INSTANCES}_merged_neg0"
        )

    build_dataset(
        dst_root,
        ordered_classes,
        class_to_id,
        positives,
        negatives,
        statistics,
        original_counts,
        merged_counts,
        duplicate_counts,
        alias_counts,
        requested_negative_ratio
    )


if __name__ == "__main__":
    main()
