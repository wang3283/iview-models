# 2026-06-03 - 创建 - YOLO26 预训练权重下载与缓存
"""确保 Ultralytics 预训练权重可用（首次训练时自动下载到 Ultralytics 缓存目录）。"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from core.training.yolo26_catalog import SIZES, TASKS, weight_filename
from utils.log_util import get_logger

logger = get_logger("yolo26_weights")


def _ultralytics_weight_dirs() -> List[str]:
    """Ultralytics 权重常见缓存目录"""
    home = os.path.expanduser("~")
    dirs: List[str] = []
    try:
        from ultralytics.utils import SETTINGS
        wdir = SETTINGS.get("weights_dir")
        if wdir:
            dirs.append(str(wdir))
    except Exception:
        pass
    dirs.extend([
        os.path.join(home, ".config", "Ultralytics", "weights"),
        os.path.join(home, ".cache", "ultralytics"),
    ])
    seen = set()
    out: List[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def locate_cached_weight(weight_name: str) -> str | None:
    """在本地缓存中查找权重文件（不触发下载）

    参数：
        weight_name: 如 yolo26s-seg.pt

    返回：
        本地绝对路径；未找到则 None
    """
    name = (weight_name or "").strip()
    if not name:
        return None
    if not name.endswith(".pt"):
        name = f"{name}.pt"
    if os.path.isfile(name) and os.path.getsize(name) > 1024:
        return os.path.abspath(name)
    for d in _ultralytics_weight_dirs():
        path = os.path.join(d, name)
        if os.path.isfile(path) and os.path.getsize(path) > 1024:
            return path
    return None


def check_weight(weight_name: str) -> Dict[str, Any]:
    """检查权重是否已在本地（不下载）

    返回：
        {weight, status: ready|missing, path?}
    """
    name = (weight_name or "").strip()
    if not name.endswith(".pt"):
        name = f"{name}.pt"
    path = locate_cached_weight(name)
    if path:
        return {"weight": name, "status": "ready", "path": path}
    return {"weight": name, "status": "missing"}


def ensure_weight(weight_name: str) -> Dict[str, Any]:
    """下载或验证单个权重文件

    参数：
        weight_name: 如 yolo26s-seg.pt

    返回：
        {weight, status, path}
    """
    name = (weight_name or "").strip()
    if not name.endswith(".pt"):
        name = f"{name}.pt"
    cached = locate_cached_weight(name)
    if cached:
        return {"weight": name, "status": "ready", "path": cached}
    try:
        from ultralytics import YOLO
        model = YOLO(name)
        path = str(getattr(model, "ckpt_path", None) or getattr(model, "model", name))
        resolved = locate_cached_weight(name) or (
            path if path and os.path.isfile(path) else None)
        if resolved:
            return {"weight": name, "status": "ready", "path": resolved}
        return {"weight": name, "status": "ready", "path": path or name}
    except Exception as exc:
        logger.warning("ensure_weight failed %s: %s", name, exc)
        return {"weight": name, "status": "error", "error": str(exc)}


def ensure_task_weights(task_code: str) -> List[Dict[str, Any]]:
    """预下载某任务全部尺寸权重（可选预热）"""
    task = TASKS.get(task_code)
    if not task or not task.get("enabled"):
        return []
    results = []
    for sz in SIZES:
        w = weight_filename(task_code, sz)
        results.append(ensure_weight(w))
    return results
