# 2026-05-24 - 创建 - AI 模型权重路径解析（data/models 与 static/ai_models）
# 2026-06-02 - 修改 - 支持 nnUNet bundle 目录与 meta.json
# 2026-06-07 - 修改 - 限制可登记/删除的模型路径前缀，拒绝任意绝对路径
"""将 model_version.file_path 解析为 worker 可用的绝对路径。"""
import json
import os
from typing import Any, Dict, List, Optional

import config

_BACK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _abs_media(rel: str) -> str:
    from utils.image_io import absolute_media_path
    return absolute_media_path(rel)


def _trusted_model_roots() -> List[str]:
    """允许解析/删除模型权重的根目录"""
    roots = [
        os.path.abspath(os.path.join(config.DATA_DIR, "models")),
        os.path.abspath(os.path.join(_BACK_ROOT, config.AI_MODEL_DIR)),
    ]
    seen = set()
    ordered: List[str] = []
    for root in roots:
        norm = os.path.abspath(root)
        if norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def _is_under(path: str, root: str) -> bool:
    """判断 path 是否在 root 目录下"""
    p = os.path.abspath(path)
    base = os.path.abspath(root)
    prefix = base if base.endswith(os.sep) else base + os.sep
    return p == base or p.startswith(prefix)


def is_allowed_model_storage_path(rel_path: str) -> bool:
    """登记/删除模型时允许的相对 data/ 路径（upload 或训练产出 TR-*）"""
    from utils.image_io import normalize_media_rel_path

    try:
        rel = normalize_media_rel_path(rel_path)
    except ValueError:
        return False
    if not rel.startswith("models/"):
        return False
    parts = rel.split("/")
    if len(parts) >= 3 and parts[1] == "upload":
        return True
    if len(parts) >= 2 and parts[1].startswith("TR-"):
        return True
    return False


def _resolve_trusted_absolute(path: str) -> Optional[str]:
    """仅当绝对路径位于受信模型目录内时返回"""
    if not path or not os.path.isabs(path):
        return None
    abs_norm = os.path.abspath(path)
    for root in _trusted_model_roots():
        if _is_under(abs_norm, root) and os.path.exists(abs_norm):
            return abs_norm
    return None


def resolve_model_weights(path: Optional[str]) -> Optional[str]:
    """解析模型权重绝对路径

    查找顺序：
      1. 相对 data/（如 models/TR-xxx/best.pt）
      2. 受信目录内的绝对路径（legacy static/ai_models）
      3. 相对 back_emview/static/ai_models

    参数：
        path: 数据库 model_version.file_path

    返回：
        绝对路径；不存在则 None
    """
    if not path or not str(path).strip():
        return None
    rel = str(path).strip().replace("\\", "/")

    if os.path.isabs(rel):
        trusted = _resolve_trusted_absolute(rel)
        if trusted and os.path.isfile(trusted):
            return trusted
        return None

    try:
        data_candidate = _abs_media(rel)
    except ValueError:
        data_candidate = ""
    if data_candidate and os.path.isfile(data_candidate):
        return data_candidate

    for candidate in (
        os.path.join(_BACK_ROOT, rel),
        os.path.join(_BACK_ROOT, config.AI_MODEL_DIR, rel),
        os.path.join(_BACK_ROOT, config.AI_MODEL_DIR, os.path.basename(rel)),
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_nnunet_bundle(path: Optional[str]) -> Optional[str]:
    """解析 nnUNet 训练 bundle 目录（含 fold_* 与 checkpoint）

    参数：
        path: model_version.file_path（可为 bundle 目录、.pth 或旧路径）

    返回：
        bundle 绝对路径；不存在则 None
    """
    if not path or not str(path).strip():
        return None
    rel = str(path).strip().replace("\\", "/")

    candidates = []
    if rel.endswith("nnunet_bundle"):
        try:
            candidates.append(_abs_media(rel))
        except ValueError:
            pass
    if os.path.isabs(rel):
        trusted = _resolve_trusted_absolute(rel)
        if trusted:
            candidates.append(trusted)
    try:
        data_candidate = _abs_media(rel)
    except ValueError:
        data_candidate = ""
    if data_candidate and os.path.isdir(data_candidate):
        candidates.append(data_candidate)
    if data_candidate and rel.endswith(".pth"):
        parent = os.path.dirname(data_candidate)
        candidates.append(os.path.join(parent, "nnunet_bundle"))
    if data_candidate:
        parent_guess = os.path.dirname(data_candidate)
        candidates.append(os.path.join(parent_guess, "nnunet_bundle"))

    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if os.path.isdir(cand):
            return cand
    return None


def resolve_nnunet_meta(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """读取 models/{id}/nnunet_meta.json"""
    if not path or not str(path).strip():
        return None
    rel = str(path).strip().replace("\\", "/")
    meta_candidates = []
    if rel.endswith("nnunet_meta.json"):
        meta_candidates.append(_abs_media(rel))
    base = _abs_media(rel)
    if os.path.isfile(base) and base.endswith("nnunet_meta.json"):
        meta_candidates.append(base)
    parent = os.path.dirname(base if os.path.isfile(base) else base)
    meta_candidates.append(os.path.join(parent, "nnunet_meta.json"))
    if rel.endswith(".pth"):
        meta_candidates.append(os.path.join(os.path.dirname(_abs_media(rel)), "nnunet_meta.json"))
    if rel.endswith("nnunet_bundle"):
        meta_candidates.append(os.path.join(os.path.dirname(_abs_media(rel)), "nnunet_meta.json"))

    for mp in meta_candidates:
        if mp and os.path.isfile(mp):
            try:
                with open(mp, "r", encoding="utf-8") as fp:
                    return json.load(fp)
            except Exception:
                return None
    return None
