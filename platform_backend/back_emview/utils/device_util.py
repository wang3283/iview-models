# 2026-05-24 - 创建 - PyTorch / Ultralytics 推理 device 解析（跨平台）
"""统一解析推理设备：auto → cuda:0 → mps → cpu。"""
from typing import Optional


def resolve_torch_device(preferred: Optional[str] = None) -> str:
    """根据配置与硬件选择 torch/ultralytics 设备字符串

    参数：
        preferred: auto / mps / cuda / cuda:0 / cpu；空则读 config.AI_DEVICE

    返回：
        设备字符串，供 YOLO.predict(device=...) 等使用
    """
    import config

    pref = (preferred or getattr(config, "AI_DEVICE", "auto") or "auto").strip().lower()

    try:
        import torch
    except Exception:
        return "cpu"

    def _cuda_ok() -> bool:
        return bool(torch.cuda.is_available())

    def _mps_ok() -> bool:
        mps = getattr(torch.backends, "mps", None)
        return bool(mps and mps.is_available())

    if pref != "auto":
        if pref == "mps":
            if not _mps_ok():
                raise RuntimeError("指定 device=mps，但当前环境 MPS 不可用")
            return "mps"
        if pref.startswith("cuda"):
            if not _cuda_ok():
                raise RuntimeError(f"指定 device={pref}，但当前环境 CUDA 不可用")
            return pref if ":" in pref else "cuda:0"
        if pref == "cpu":
            return "cpu"
        if pref.isdigit():
            if not _cuda_ok():
                raise RuntimeError(f"指定 device={pref}，但当前环境 CUDA 不可用")
            return pref
        raise ValueError(f"不支持的 AI_DEVICE: {preferred}")

    if _cuda_ok():
        return "cuda:0"
    if _mps_ok():
        return "mps"
    return "cpu"
