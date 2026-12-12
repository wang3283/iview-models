# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: 20261123/script/annotations_count.py (SHA-256 a8b3ed047537650b21818e8e13e9e2f8551d5cac319814feecd0a7f81bd3ad84)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (1 occurrence(s)); everything else is unchanged.


import os
import json
import csv
from pathlib import Path
from collections import Counter, defaultdict

# ==================== 配置 ====================

ROOT = Path(os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "20261123/annotations"))

# ==================== 初始化 ====================

instance_counts = Counter()
image_sets = defaultdict(set)

split_instance_counts = defaultdict(Counter)
split_image_sets = defaultdict(lambda: defaultdict(set))

all_images = set()
invalid_files = []
duplicate_files = []

if not ROOT.is_dir():
    raise FileNotFoundError(ROOT)

json_files = sorted(ROOT.rglob("*.json"))

print(f"扫描到 JSON 文件: {len(json_files)}")

# ==================== 遍历 JSON ====================

for json_path in json_files:

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 跳过非图像标注JSON
        if not isinstance(data, dict) or "objects" not in data:
            continue

        image_id = data.get("image_id", json_path.stem)
        split = data.get("split", "unknown")
        objects = data["objects"]

        if not isinstance(objects, list):
            raise ValueError("objects 不是列表")

        # 防止同一张图像被重复统计
        if image_id in all_images:
            duplicate_files.append(str(json_path))
            continue

        # 统计当前图片中的各类别实例数
        current_counts = Counter(
            obj["class_name"]
            for obj in objects
            if isinstance(obj, dict) and obj.get("class_name")
        )

        all_images.add(image_id)

        for class_name, count in current_counts.items():

            # 目标实例数量
            instance_counts[class_name] += count

            # 包含该类别的图像数量
            image_sets[class_name].add(image_id)

            # 分数据集统计
            split_instance_counts[split][class_name] += count
            split_image_sets[split][class_name].add(image_id)

    except Exception as e:
        invalid_files.append({
            "file": str(json_path),
            "error": str(e)
        })

# ==================== 整理统计结果 ====================

results = []

for class_name in instance_counts:

    image_count = len(image_sets[class_name])
    instance_count = instance_counts[class_name]

    results.append({
        "class_name": class_name,
        "image_count": image_count,
        "instance_count": instance_count,
        "avg_instances_per_image": round(
            instance_count / image_count, 2
        ),
        "train_images": len(
            split_image_sets["train"][class_name]
        ),
        "train_instances": split_instance_counts["train"][class_name],
        "val_images": len(
            split_image_sets["val"][class_name]
        ),
        "val_instances": split_instance_counts["val"][class_name],
        "test_images": len(
            split_image_sets["test"][class_name]
        ),
        "test_instances": split_instance_counts["test"][class_name]
    })

# 按照图像数量从大到小排序
results.sort(
    key=lambda x: (x["image_count"], x["instance_count"]),
    reverse=True
)

# ==================== 打印结果 ====================

print("\n" + "=" * 100)
print("各类别统计结果")
print("=" * 100)

print(
    f"{'Class':<30}"
    f"{'Images':>10}"
    f"{'Instances':>12}"
    f"{'Avg':>10}"
    f"{'Train':>8}"
    f"{'Val':>8}"
    f"{'Test':>8}"
)

print("-" * 100)

for row in results:

    print(
        f"{row['class_name']:<30}"
        f"{row['image_count']:>10}"
        f"{row['instance_count']:>12}"
        f"{row['avg_instances_per_image']:>10.2f}"
        f"{row['train_images']:>8}"
        f"{row['val_images']:>8}"
        f"{row['test_images']:>8}"
    )

print("=" * 100)

print(f"JSON 文件数量: {len(json_files)}")
print(f"有效图像总数: {len(all_images)}")
print(f"类别总数: {len(results)}")
print(f"目标实例总数: {sum(instance_counts.values())}")
print(f"重复标注文件: {len(duplicate_files)}")
print(f"异常文件数量: {len(invalid_files)}")

# ==================== 保存 CSV ====================

csv_path = ROOT.parent / "class_statistics.csv"

fieldnames = [
    "class_name",
    "image_count",
    "instance_count",
    "avg_instances_per_image",
    "train_images",
    "train_instances",
    "val_images",
    "val_instances",
    "test_images",
    "test_instances"
]

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

# ==================== 保存 JSON ====================

json_path = ROOT.parent / "class_statistics.json"

with open(json_path, "w", encoding="utf-8") as f:

    json.dump({
        "total_images": len(all_images),
        "total_classes": len(results),
        "total_instances": sum(instance_counts.values()),
        "classes": results,
        "duplicate_files": duplicate_files,
        "invalid_files": invalid_files
    }, f, ensure_ascii=False, indent=2)

print(f"\nCSV 统计文件: {csv_path}")
print(f"JSON 统计文件: {json_path}")

# ==================== 双阈值筛选 ====================

MIN_IMAGES = 50
MIN_INSTANCES = 800

selected = [
    row for row in results
    if row["image_count"] >= MIN_IMAGES
    and row["instance_count"] > MIN_INSTANCES
]

print("\n" + "=" * 100)
print(
    f"满足图像数量 >= {MIN_IMAGES} "
    f"且实例数量 > {MIN_INSTANCES} 的类别"
)
print("=" * 100)

for row in selected:
    print(
        f"{row['class_name']:<30}"
        f"图像数: {row['image_count']:>5}  "
        f"实例数: {row['instance_count']:>6}"
    )

print(f"\n满足条件的类别数量: {len(selected)}")
