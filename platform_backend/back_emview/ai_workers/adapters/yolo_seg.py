# 2026-05-22 - 创建 - YOLO-seg 适配器，使用 ultralytics
# 2026-05-24 - 修改 - 跨平台 device + 权重路径解析 + 跳过 background
# 2026-10-05 - 修改 - 推理前统一读成 3 通道 8 位 BGR（灰度 TEM 图此前以单通道进网络全部失败）
# 2026-12-10 - 修改 - M4 掩膜去 letterbox 后还原原图并 0.5 阈值，转带孔多边形（M3）
#                    M5 imgsz 优先取权重训练参数 train_args.imgsz，与训练一致
# 2026-12-11 - 修改 - N7 每个检测只输出最大连通片（原先每个碎片各成一个对象，计数虚高）
from typing import List, Optional, Set

import config
from utils.device_util import resolve_torch_device
from utils.model_path_util import resolve_model_weights

from .base import BaseSegmenter, ObjectDict


def _skip_class_names() -> Set[str]:
    """推理时跳过的背景类名（小写）"""
    raw = getattr(config, "YOLO_SKIP_CLASS_NAMES", ()) or ()
    return {str(x).strip().lower() for x in raw if str(x).strip()}


def _load_bgr(image_path: str):
    """
    读成 3 通道 8 位 BGR 数组再交给 ultralytics
    灰度 / 16 位 TEM 图按路径交给 ultralytics 时会以单通道进网络，权重要求 3 通道会直接报错；
    读失败时退回路径，由 ultralytics 自己处理
    @param image_path: 图像绝对路径
    @return: numpy 数组（H, W, 3）或原路径
    """
    try:
        import cv2
        import numpy as np
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            from PIL import Image as _PILImage
            img = np.array(_PILImage.open(image_path))
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        return img
    except Exception:
        return image_path


def restore_letterbox_mask(mask, orig_h: int, orig_w: int):
    """
    模型输入分辨率的掩膜 → 原图尺寸：先裁掉 letterbox 上下/左右填充再缩放
    整幅直接 resize 会把填充带一起拉伸，掩膜整体错位变形（M4）
    @param mask: (h, w) 掩膜（概率或 0/1）
    @param orig_h: 原图高
    @param orig_w: 原图宽
    @return: (orig_h, orig_w) float32
    """
    import cv2
    import numpy as np
    mask_h, mask_w = mask.shape[:2]
    if mask_h == orig_h and mask_w == orig_w:
        return mask.astype(np.float32)
    gain = min(mask_h / orig_h, mask_w / orig_w)
    pad_w = (mask_w - round(orig_w * gain)) / 2
    pad_h = (mask_h - round(orig_h * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    bottom, right = mask_h - round(pad_h + 0.1), mask_w - round(pad_w + 0.1)
    cropped = mask[top:bottom, left:right].astype(np.float32)
    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def _train_imgsz(model) -> Optional[int]:
    """
    读取权重训练时的 imgsz（ckpt.train_args 或 overrides），读不到返回 None（M5）
    @param model: ultralytics YOLO 实例
    """
    sources = [((getattr(model, "ckpt", None) or {}).get("train_args") or {}),
               (getattr(model, "overrides", None) or {})]
    for src in sources:
        value = src.get("imgsz") if isinstance(src, dict) else None
        if isinstance(value, (list, tuple)) and value:
            value = max(int(v) for v in value)
        try:
            if value:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


class YoloSegSegmenter(BaseSegmenter):
    """YOLOv8-seg 适配器（ultralytics）"""

    def __init__(self, weights_path: Optional[str] = None, conf: float = 0.3,
                 device: Optional[str] = None, imgsz: Optional[int] = None):
        super().__init__(weights_path=weights_path, conf=conf)
        self.model = None
        self._device = device
        self._imgsz_override = imgsz
        self._imgsz = imgsz or int(getattr(config, "YOLO_INFER_IMGSZ", 1024))
        self._weights_abs: Optional[str] = None

    def load(self) -> None:
        """延迟加载，避免无 GPU 环境主进程崩溃"""
        if self.model is not None:
            return
        try:
            from ultralytics import YOLO
        except Exception:
            self.model = None
            return
        self._weights_abs = resolve_model_weights(self.weights_path)
        if not self._weights_abs:
            return
        self.model = YOLO(self._weights_abs)
        if not self._imgsz_override:
            self._imgsz = _train_imgsz(self.model) or self._imgsz

    def predict(self, image_path: str) -> List[ObjectDict]:
        """执行推理

        参数：
            image_path: 图像绝对路径

        返回：
            ObjectDict 列表（含 bbox / polygon / confidence；不含 background）
        """
        self.load()
        if self.model is None:
            return []
        device = resolve_torch_device(self._device)
        results = self.model.predict(
            _load_bgr(image_path),
            conf=self.conf,
            imgsz=self._imgsz,
            device=device,
            verbose=False,
        )
        if not results:
            return []
        r = results[0]
        names = r.names or {}
        skip = _skip_class_names()
        objects: List[ObjectDict] = []
        if r.masks is None or r.boxes is None:
            return []
        from ai_workers.postprocess.morphology import mask_to_rings, polygon_bbox
        orig_h, orig_w = r.orig_shape[:2]
        mask_data = r.masks.data.cpu().numpy()
        for i in range(len(r.boxes)):
            cls_id = int(r.boxes.cls[i].item())
            class_name = str(names.get(cls_id, str(cls_id)))
            if class_name.strip().lower() in skip:
                continue
            conf = float(r.boxes.conf[i].item())
            binary = restore_letterbox_mask(mask_data[i], orig_h, orig_w) > 0.5
            # 一个检测只出一个对象：取最大连通片及其孔，碎片丢弃（N7）
            for outer, holes in mask_to_rings(binary, min_area=4.0, largest_only=True):
                objects.append(ObjectDict(
                    class_name=class_name,
                    confidence=round(conf, 4),
                    bbox=polygon_bbox(outer),
                    polygon=outer,
                    holes=holes,
                ))
        return objects
