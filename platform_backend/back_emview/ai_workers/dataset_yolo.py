# 2026-05-23 - 创建 - 训练集导出为 YOLO 格式（分割/检测/分类）
# 2026-11-18 - 修改 - 按 dataset.target_code 过滤/归并类别；支持硬负样本空标签
# 2026-12-10 - 修改 - T1 返回各划分标注数 split_labels（指标出处记录评估集对象数）
# 2026-12-10 - 修改 - T4 分割/检测导出改读数据集标签快照（校验图像 MD5）；只取人工/审核通过对象；data.yaml 写入 test
"""将 EMview Dataset + DetectedObject 导出为 Ultralytics YOLO 数据集。"""
import os
import shutil
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml
from PIL import Image as PilImage
from sqlalchemy.orm import Session

from models.mysql.analysis import DetectedObject
from models.mysql.annotation import Dataset, DatasetImage
from models.mysql.image import Image
from utils.class_name_util import (
    class_names_for_targets,
    is_all_target_code,
    normalize_class_name,
    parse_target_codes,
)
from utils.image_io import absolute_media_path, ensure_dir
from utils.log_util import get_logger

logger = get_logger("dataset_yolo")


def _build_target_allowlist(target_code: Optional[str]) -> Optional[Dict[str, str]]:
    """解析 target_code 为「原始/别名 → 规范名」映射。

    返回：
        None 表示不限制类别（导出图上全部对象）；
        dict 时仅导出映射内类别，值作为 YOLO names 规范名。
    """
    codes = parse_target_codes(target_code)
    if not codes:
        return None
    if len(codes) == 1 and is_all_target_code(codes[0]):
        return None
    # 多类混训（如 33 类 Cell）也按名单过滤，避免名单外噪声类进入
    alias_to_canon: Dict[str, str] = {}
    for code in codes:
        canon = normalize_class_name(code) or code
        variants = class_names_for_targets([code]) or [code]
        for v in variants:
            raw = (v or "").strip()
            if not raw:
                continue
            alias_to_canon[raw] = canon
            alias_to_canon[raw.lower()] = canon
            nv = normalize_class_name(raw)
            if nv:
                alias_to_canon[nv] = canon
                alias_to_canon[nv.lower()] = canon
        alias_to_canon[code] = canon
        alias_to_canon[code.lower()] = canon
        alias_to_canon[canon] = canon
        alias_to_canon[canon.lower()] = canon
    return alias_to_canon


def _resolve_export_class_name(
    raw_name: Optional[str],
    allowmap: Optional[Dict[str, str]],
    default_class: Optional[str],
    fallback: Optional[str],
) -> Optional[str]:
    """解析导出用类别名；allowmap 下不在名单则返回 None（丢弃）。"""
    name = (raw_name or default_class or fallback or "object").strip()
    if not allowmap:
        return normalize_class_name(name) or name
    hit = allowmap.get(name) or allowmap.get(name.lower())
    if hit:
        return hit
    norm = normalize_class_name(name)
    if norm:
        hit = allowmap.get(norm) or allowmap.get(norm.lower())
        if hit:
            return hit
    return None


def _polygon_to_yolo_line(class_id: int, polygon: List[List[float]],
                          width: int, height: int) -> str:
    """多边形转 YOLO-seg 标签行"""
    if width <= 0 or height <= 0:
        raise ValueError("invalid image size")
    parts = [str(class_id)]
    for pt in polygon:
        x, y = float(pt[0]), float(pt[1])
        parts.append(f"{max(0.0, min(1.0, x / width)):.6f}")
        parts.append(f"{max(0.0, min(1.0, y / height)):.6f}")
    return " ".join(parts)


def _resolve_image_size(img_row: Image, abs_path: str) -> Tuple[int, int]:
    """获取图像宽高"""
    if img_row.width and img_row.height:
        return int(img_row.width), int(img_row.height)
    with PilImage.open(abs_path) as im:
        return im.size


def _collect_objects(db: Session, image_id: str) -> List[DetectedObject]:
    """收集可用于训练的对象标注（仅人工标注/人工修正或审核通过）"""
    from services.dataset_snapshot_service import _is_human
    rows = (db.query(DetectedObject)
            .filter(DetectedObject.image_id == image_id,
                    DetectedObject.included.is_(True))
            .order_by(DetectedObject.object_id)
            .all())
    return [obj for obj in rows if _is_human(obj)]


def _polygon_to_bbox_line(class_id: int, polygon: List[List[float]],
                          width: int, height: int) -> str:
    """多边形外接框转 YOLO 检测标签行 class cx cy w h"""
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return " ".join([
        str(class_id),
        f"{max(0.0, min(1.0, cx / width)):.6f}",
        f"{max(0.0, min(1.0, cy / height)):.6f}",
        f"{max(0.0, min(1.0, bw / width)):.6f}",
        f"{max(0.0, min(1.0, bh / height)):.6f}",
    ])


def _dominant_class(objs: List[DetectedObject],
                    default_class: Optional[str]) -> str:
    """取图像主类别（分类任务）"""
    counts: Dict[str, int] = {}
    for obj in objs:
        name = (obj.class_name or default_class or "object").strip()
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return default_class or "object"
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def export_dataset_to_yolo(db: Session, dataset_id: str,
                           output_dir: str,
                           default_class: Optional[str] = None,
                           export_mode: str = "seg"
                           ) -> Dict[str, Any]:
    """导出数据集为 YOLO 目录结构

    参数：
        db: Session
        dataset_id: 数据集 ID
        output_dir: 相对 data/ 的输出目录
        default_class: 默认类别名（无 class_name 时使用）
        export_mode: seg | detect | cls

    返回：
        {data_yaml, class_names, image_count, label_count, splits, export_mode}
    """
    mode = (export_mode or "seg").lower()
    if mode == "cls":
        return _export_dataset_cls(db, dataset_id, output_dir, default_class)
    ds = db.query(Dataset).filter(Dataset.dataset_id == dataset_id).first()
    if not ds:
        raise ValueError(f"dataset not found: {dataset_id}")

    rows = (db.query(DatasetImage)
            .filter(DatasetImage.dataset_id == dataset_id)
            .all())
    if not rows:
        raise ValueError("dataset has no images")

    from services.dataset_snapshot_service import load_snapshot, snapshot_images
    snap = load_snapshot(db, ds)
    allowmap = _build_target_allowlist(ds.target_code)
    class_names: Set[str] = set()
    # (split, 快照图像条目, objs) — objs 可为过滤后空列表（硬负样本）
    pending: List[Tuple[str, Dict[str, Any], list]] = []
    for entry, objs in snapshot_images(snap):
        if not entry.get("file_name"):
            continue
        kept = []
        for obj in objs:
            resolved = _resolve_export_class_name(
                obj.class_name, allowmap, default_class, ds.target_code)
            if resolved is None:
                continue
            obj._export_class_name = resolved  # type: ignore[attr-defined]
            kept.append(obj)
            class_names.add(resolved)
        if kept:
            pending.append((entry.get("split"), entry, kept))
        elif allowmap is not None:
            # 名单内无正样本：作为硬负样本保留（空标签）
            pending.append((entry.get("split"), entry, []))

    if not class_names:
        if allowmap:
            # 仅硬负样本时仍用 target_code 规范名占位
            for code in parse_target_codes(ds.target_code):
                if not is_all_target_code(code):
                    class_names.add(normalize_class_name(code) or code)
        if not class_names:
            fallback = default_class or ds.target_code or "object"
            class_names.add(normalize_class_name(fallback) or fallback)

    names_sorted = sorted(class_names)
    name_to_id = {n: i for i, n in enumerate(names_sorted)}

    out_abs = absolute_media_path(output_dir)
    ensure_dir(out_abs)
    for split in ("train", "val", "test"):
        ensure_dir(os.path.join(out_abs, "images", split))
        ensure_dir(os.path.join(out_abs, "labels", split))

    image_count = 0
    label_count = 0
    hard_neg_count = 0
    split_stats: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_labels: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    from services.dataset_snapshot_service import verify_image_md5
    for split_type, entry, objs in pending:
        split = split_type if split_type in ("train", "val", "test") else "train"
        image_id = entry["image_id"]
        src_abs = absolute_media_path(entry["file_name"])
        if not os.path.isfile(src_abs):
            logger.warning("训练导出跳过缺失图像 %s", src_abs)
            continue
        verify_image_md5(entry)
        if entry.get("width") and entry.get("height"):
            width, height = int(entry["width"]), int(entry["height"])
        else:
            with PilImage.open(src_abs) as _im:
                width, height = _im.size
        dst_name = f"{image_id}.jpg"
        dst_img = os.path.join(out_abs, "images", split, dst_name)
        with PilImage.open(src_abs) as im:
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            elif im.mode == "L":
                im = im.convert("RGB")
            im.save(dst_img, format="JPEG", quality=92)

        label_lines = []
        for obj in objs:
            cls_name = getattr(obj, "_export_class_name", None) or (
                obj.class_name or default_class or ds.target_code or "object")
            cid = name_to_id.get(cls_name)
            if cid is None:
                continue
            if mode == "detect":
                label_lines.append(
                    _polygon_to_bbox_line(cid, obj.polygon, width, height))
            else:
                label_lines.append(
                    _polygon_to_yolo_line(cid, obj.polygon, width, height))
        label_path = os.path.join(out_abs, "labels", split,
                                  f"{image_id}.txt")
        with open(label_path, "w", encoding="utf-8") as fp:
            fp.write("\n".join(label_lines))
        if not label_lines:
            hard_neg_count += 1
        image_count += 1
        label_count += len(label_lines)
        split_stats[split] = split_stats.get(split, 0) + 1
        split_labels[split] = split_labels.get(split, 0) + len(label_lines)

    if image_count == 0:
        raise ValueError("no labeled images exported for training")

    if split_stats.get("val", 0) == 0 and split_stats.get("train", 0) > 1:
        train_dir = os.path.join(out_abs, "images", "train")
        val_dir = os.path.join(out_abs, "images", "val")
        files = sorted(os.listdir(train_dir))
        move_one = files[0]
        shutil.move(os.path.join(train_dir, move_one),
                    os.path.join(val_dir, move_one))
        lbl_src = os.path.join(out_abs, "labels", "train",
                               move_one.replace(".jpg", ".txt"))
        lbl_dst = os.path.join(out_abs, "labels", "val",
                               move_one.replace(".jpg", ".txt"))
        if os.path.isfile(lbl_src):
            shutil.move(lbl_src, lbl_dst)
        split_stats["train"] -= 1
        split_stats["val"] = 1
        moved = 0
        if os.path.isfile(lbl_dst):
            with open(lbl_dst, encoding="utf-8") as fp:
                moved = len([ln for ln in fp.read().splitlines() if ln.strip()])
        split_labels["train"] -= moved
        split_labels["val"] = moved

    data_yaml_abs = os.path.join(out_abs, "data.yaml")
    yaml_body = {
        "path": out_abs,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: n for i, n in enumerate(names_sorted)},
    }
    with open(data_yaml_abs, "w", encoding="utf-8") as fp:
        yaml.safe_dump(yaml_body, fp, allow_unicode=True, sort_keys=False)

    data_yaml_rel = os.path.join(output_dir, "data.yaml")
    logger.info(
        "YOLO 导出完成 dataset=%s images=%s labels=%s hard_neg=%s classes=%s",
        dataset_id, image_count, label_count, hard_neg_count, names_sorted,
    )
    return {
        "data_yaml": data_yaml_abs,
        "data_yaml_rel": data_yaml_rel,
        "class_names": names_sorted,
        "image_count": image_count,
        "label_count": label_count,
        "hard_neg_count": hard_neg_count,
        "splits": split_stats,
        "split_labels": split_labels,
        "export_mode": mode,
        "snapshot_md5": ds.snapshot_md5,
    }


def _export_dataset_cls(db: Session, dataset_id: str,
                        output_dir: str,
                        default_class: Optional[str] = None
                        ) -> Dict[str, Any]:
    """导出分类数据集：train/val 下按类别文件夹存放图像"""
    ds = db.query(Dataset).filter(Dataset.dataset_id == dataset_id).first()
    if not ds:
        raise ValueError(f"dataset not found: {dataset_id}")
    rows = (db.query(DatasetImage)
            .filter(DatasetImage.dataset_id == dataset_id)
            .all())
    if not rows:
        raise ValueError("dataset has no images")

    out_abs = absolute_media_path(output_dir)
    ensure_dir(out_abs)
    class_names: Set[str] = set()
    image_count = 0
    split_stats: Dict[str, int] = {"train": 0, "val": 0}

    for row in rows:
        split = row.split_type if row.split_type in ("train", "val", "test") else "train"
        if split == "test":
            split = "val"
        img = db.query(Image).filter(Image.image_id == row.image_id).first()
        if not img or not img.file_path:
            continue
        cls_name = (row.class_name or "").strip()
        if not cls_name:
            objs = _collect_objects(db, row.image_id)
            if not objs:
                continue
            cls_name = _dominant_class(
                objs, default_class or ds.target_code or "object")
        class_names.add(cls_name)
        src_abs = absolute_media_path(img.file_path)
        if not os.path.isfile(src_abs):
            continue
        cls_dir = os.path.join(out_abs, split, cls_name)
        ensure_dir(cls_dir)
        dst_img = os.path.join(cls_dir, f"{row.image_id}.jpg")
        with PilImage.open(src_abs) as im:
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            elif im.mode == "L":
                im = im.convert("RGB")
            im.save(dst_img, format="JPEG", quality=92)
        image_count += 1
        split_stats[split] = split_stats.get(split, 0) + 1

    if image_count == 0:
        raise ValueError("no labeled images exported for classification")

    names_sorted = sorted(class_names)
    data_root = out_abs
    return {
        "data_yaml": data_root,
        "data_yaml_rel": output_dir,
        "class_names": names_sorted,
        "image_count": image_count,
        "label_count": image_count,
        "splits": split_stats,
        "export_mode": "cls",
    }
