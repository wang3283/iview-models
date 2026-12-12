# 2026-11-27 - 创建 - 全图检测仅保留细胞壁语义分割与细胞器实例分割
# 2026-12-10 - 修改 - M4 掩膜还原先去 letterbox 填充（scale_masks）再 0.5 阈值，不再整幅拉伸
#                    M5 推理 imgsz 优先取权重训练参数（train_args.imgsz）
#                    M3 掩膜转多边形用 RETR_CCOMP，内孔放 attributes.holes；轮廓外扩半像素贴合像素边界
#                    同步修正上游 YOLO11Segmentation.predict（yolo11n_seg 等）的同类问题
# 2026-12-11 - 修改 - M4 实例分割可选 contour_source=masks_xy（直接用 Ultralytics masks.xy，供核对）
# 2026-12-11 - 修改 - M1 多边形简化下限 0.7px（去锯齿，与 EMview 一致）
# 2026-12-11 - 修改 - N4 细胞壁按 imgsz_list（默认 640/1280/2560）多尺寸推理取掩膜并集，尺寸写入结果
# 2026-12-11 - 修改 - N7 实例分割每个检测只输出最大连通片及其孔（原先每个碎片各成一个形状，计数虚高）；
#                    丢弃的碎片数/面积写入 attributes.fragments_dropped / fragments_dropped_area
# 安装时复制到 X-AnyLabeling-Server/app/models/emview_yolo26_em.py
import cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from app.core.registry import register_model
from app.models.yolo11_seg import YOLO11Segmentation
from app.schemas.shape import Shape

MASK_EDGE_OFFSET = 0.5


def _offset_ring(pts: np.ndarray, distance: float) -> np.ndarray:
    """沿顶点角平分法向把环向环外平移 distance（与 EMview morphology._offset_ring 一致）"""
    x = pts[:, 0]
    y = pts[:, 1]
    sign = 1.0 if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else -1.0

    def _edge_normal(vec: np.ndarray) -> np.ndarray:
        n = np.stack([vec[:, 1], -vec[:, 0]], axis=1) * sign
        length = np.linalg.norm(n, axis=1, keepdims=True)
        length[length == 0] = 1.0
        return n / length

    n_in = _edge_normal(pts - np.roll(pts, 1, axis=0))
    normal = n_in + _edge_normal(np.roll(pts, -1, axis=0) - pts)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    length[length == 0] = 1.0
    bisector = normal / length
    cos_half = np.clip(np.sum(bisector * n_in, axis=1, keepdims=True), 0.5, 1.0)
    cos_half = np.where(cos_half < 0.8, cos_half, 1.0)
    return pts + bisector * (distance / cos_half)


def _contour_ring(contour: np.ndarray, is_hole: bool, epsilon_factor: float) -> Optional[List[List[float]]]:
    """像素中心轮廓 → 贴合像素边界的闭合环"""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return None
    pts = _offset_ring(pts, -MASK_EDGE_OFFSET if is_hole else MASK_EDGE_OFFSET)
    # 0.7px 下限同时去像素锯齿，与 EMview morphology.MASK_SIMPLIFY_EPS 一致（周长不再二次平滑）
    eps = max(0.7, float(epsilon_factor or 0) * cv2.arcLength(pts.astype(np.float32), True))
    approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    if len(approx) < 3:
        return None
    ring = [[round(float(x), 2), round(float(y), 2)] for x, y in approx]
    ring.append(ring[0])
    return ring


def _rings_from_binary(mask: np.ndarray, epsilon_factor: float, min_area: float,
                       with_area: bool = False) -> List[Tuple]:
    """二值掩膜 → [(外环, [内孔环...])]，每个外环一个（RETR_CCOMP），过滤过小碎片

    with_area=True 时返回 [(外环, 内孔, 扣孔后像素面积)]
    """
    binary = (mask > 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]
    out = []
    for idx, h in enumerate(hier):
        if int(h[3]) >= 0:
            continue
        hole_area = 0.0
        holes = []
        child = int(h[2])
        while child >= 0:
            hole = _contour_ring(contours[child], True, epsilon_factor)
            if hole is not None:
                holes.append(hole)
                hole_area += float(cv2.contourArea(contours[child]))
            child = int(hier[child][0])
        if float(cv2.contourArea(contours[idx])) - hole_area < min_area:
            continue
        outer = _contour_ring(contours[idx], False, epsilon_factor)
        if outer is not None:
            net_area = float(cv2.contourArea(contours[idx])) - hole_area
            out.append((outer, holes, net_area) if with_area else (outer, holes))
    return out


def _largest_component(mask: np.ndarray, epsilon_factor: float,
                       min_area: float) -> Tuple[Optional[Tuple], int, float]:
    """实例掩膜 → 最大连通片（外环, 内孔）；一个检测只出一个对象（N7）

    返回：(最大片 或 None, 丢弃碎片数, 丢弃碎片总像素面积)
    """
    parts = _rings_from_binary(mask, epsilon_factor, min_area, with_area=True)
    if not parts:
        return None, 0, 0.0
    parts.sort(key=lambda p: p[2], reverse=True)
    dropped = parts[1:]
    return (parts[0][0], parts[0][1]), len(dropped), round(sum(p[2] for p in dropped), 1)


def _restore_mask(mask: np.ndarray, orig_h: int, orig_w: int, nearest: bool = False) -> np.ndarray:
    """模型分辨率掩膜 → 原图尺寸：先裁掉 letterbox 填充再缩放（M4）"""
    mask_h, mask_w = mask.shape[:2]
    if mask_h == orig_h and mask_w == orig_w:
        return mask
    gain = min(mask_h / orig_h, mask_w / orig_w)
    pad_w = (mask_w - round(orig_w * gain)) / 2
    pad_h = (mask_h - round(orig_h * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    bottom, right = mask_h - round(pad_h + 0.1), mask_w - round(pad_w + 0.1)
    cropped = mask[top:bottom, left:right]
    if nearest:
        return cv2.resize(cropped.astype(np.int32), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(cropped.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def _train_imgsz(model) -> Optional[int]:
    """读取权重训练时的 imgsz（M5）"""
    for source in (getattr(model, "ckpt", None) or {}).get("train_args") or {}, getattr(model, "overrides", None) or {}:
        value = source.get("imgsz") if isinstance(source, dict) else None
        if isinstance(value, (list, tuple)) and value:
            value = max(int(v) for v in value)
        try:
            if value:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _resolve_imgsz(seg: YOLO11Segmentation, params: Dict[str, Any]) -> int:
    """imgsz 优先级：请求参数 > 权重训练参数 > 模型配置 > 1280"""
    return int(params.get("imgsz") or _train_imgsz(seg.model) or seg.params.get("imgsz") or 1280)


def _shape(label: str, outer: List[List[float]], holes: List[List[List[float]]], score: float,
           extra: Optional[Dict[str, Any]] = None) -> Shape:
    """外环 + 内孔 → Shape（内孔放 attributes.holes；extra 合并进 attributes）"""
    attributes = dict(extra or {})
    if holes:
        attributes["holes"] = holes
    return Shape(
        label=str(label),
        shape_type="polygon",
        points=outer,
        score=score,
        attributes=attributes,
    )


def _instance_shapes(seg: YOLO11Segmentation, image: np.ndarray, params: Dict[str, Any]) -> List[Shape]:
    """实例分割通用流程：去 letterbox 还原掩膜 → 0.5 阈值 → 带孔多边形"""
    conf_threshold = params.get("conf_threshold", seg.params.get("conf_threshold", 0.25))
    iou_threshold = params.get("iou_threshold", seg.params.get("iou_threshold", 0.70))
    epsilon_factor = params.get("epsilon_factor", seg.params.get("epsilon_factor", 0.001))
    min_area = float(params.get("min_area", seg.params.get("min_area", 4)))
    show_boxes = seg.params.get("show_boxes", False)
    # mask（默认）：去 letterbox 还原掩膜，轮廓贴像素边界、带内孔；
    # masks_xy：直接输出 Ultralytics masks.xy（像素中心轮廓，无内孔，面积系统偏小约半个模型像素×周长）
    contour_source = str(params.get("contour_source", seg.params.get("contour_source", "mask")) or "mask").lower()
    orig_h, orig_w = image.shape[:2]
    results = seg.model(
        image,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=_resolve_imgsz(seg, params),
        verbose=False,
    )
    shapes: List[Shape] = []
    for result in results:
        boxes = result.boxes
        if getattr(result, "masks", None) is None or boxes is None:
            continue
        mask_data = result.masks.data.cpu().numpy()
        for i, mask in enumerate(mask_data):
            cls = int(boxes[i].cls[0])
            conf = float(boxes[i].conf[0])
            label = result.names[cls]
            if contour_source == "masks_xy":
                ring = [[round(float(x), 2), round(float(y), 2)] for x, y in result.masks.xy[i]]
                if len(ring) >= 3:
                    ring.append(ring[0])
                    shapes.append(_shape(label, ring, [], conf, {"contour_source": "masks_xy"}))
                continue
            binary = _restore_mask(mask, orig_h, orig_w) > 0.5
            if show_boxes:
                xyxy = boxes[i].xyxy[0].cpu().numpy()
                shapes.append(Shape(
                    label=label,
                    shape_type="rectangle",
                    points=[
                        [float(xyxy[0]), float(xyxy[1])],
                        [float(xyxy[2]), float(xyxy[1])],
                        [float(xyxy[2]), float(xyxy[3])],
                        [float(xyxy[0]), float(xyxy[3])],
                    ],
                    score=conf,
                ))
            largest, n_dropped, dropped_area = _largest_component(binary, epsilon_factor, min_area)
            if largest is None:
                continue
            extra = {"fragments_dropped": n_dropped, "fragments_dropped_area": dropped_area} if n_dropped else None
            shapes.append(_shape(label, largest[0], largest[1], conf, extra))
    return shapes


def _yolo11_seg_predict(self, image: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
    """替换上游 YOLO11Segmentation.predict：修正 letterbox 掩膜拉伸与内孔丢失"""
    return {"shapes": _instance_shapes(self, image, params), "description": ""}


YOLO11Segmentation.predict = _yolo11_seg_predict


@register_model("organelle7_instance")
class Organelle7InstanceSeg(YOLO11Segmentation):
    """细胞器实例分割（YOLO26m-seg，7 类）。"""

    def predict(self, image: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        return {"shapes": _instance_shapes(self, image, params), "description": ""}


def _resolve_imgsz_list(seg: YOLO11Segmentation, params: Dict[str, Any]) -> List[int]:
    """多尺寸推理列表：请求 imgsz_list > 配置 imgsz_list > 单尺寸 _resolve_imgsz（N4）

    参数：
        seg: 模型实例
        params: 请求参数，imgsz_list 可为 [640, 1280, 2560] 或 "640,1280,2560"
    """
    raw = params.get("imgsz_list") or seg.params.get("imgsz_list")
    if isinstance(raw, str):
        raw = [v for v in raw.replace("，", ",").split(",") if v.strip()]
    sizes = []
    for value in raw or []:
        try:
            size = int(value)
        except (TypeError, ValueError):
            continue
        if size > 0 and size not in sizes:
            sizes.append(size)
    return sizes or [_resolve_imgsz(seg, params)]


@register_model("cell_wall_semantic")
class CellWallSemanticSeg(YOLO11Segmentation):
    """细胞壁语义分割（YOLO26m-sem）。背景类不输出。

    N4：按 imgsz_list 每个尺寸各推理一次，同类掩膜在原图尺寸上取并集后再转多边形；
    实际使用的尺寸写入 description 与每个形状的 attributes.imgsz_list。
    """

    def predict(self, image: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        epsilon_factor = float(params.get("epsilon_factor", self.params.get("epsilon_factor", 0.001)))
        min_area = float(params.get("min_area", self.params.get("min_area", 80)))
        orig_h, orig_w = image.shape[:2]
        names = getattr(self.model, "names", None) or {0: "background", 1: "cell_wall"}
        sizes = _resolve_imgsz_list(self, params)
        union: Dict[str, np.ndarray] = {}
        for size in sizes:
            for result in self.model(image, imgsz=size, verbose=False):
                sem = getattr(result, "semantic_mask", None)
                if sem is None or getattr(sem, "data", None) is None:
                    continue
                class_map = sem.data
                if hasattr(class_map, "cpu"):
                    class_map = class_map.cpu().numpy()
                class_map = np.asarray(class_map)
                if class_map.ndim == 3:
                    class_map = class_map[0]
                class_map = _restore_mask(class_map, orig_h, orig_w, nearest=True)
                for cls_id in sorted(int(v) for v in np.unique(class_map)):
                    label = str(names.get(cls_id, names.get(str(cls_id), str(cls_id))))
                    if cls_id == 0 or label.lower() == "background":
                        continue
                    binary = class_map == cls_id
                    union[label] = binary if label not in union else (union[label] | binary)
        shapes = []
        for label, binary in union.items():
            for outer, holes in _rings_from_binary(binary.astype(np.uint8), epsilon_factor, min_area):
                shapes.append(_shape(label, outer, holes, 1.0, {"imgsz_list": sizes}))
        return {"shapes": shapes, "description": "imgsz_list=" + ",".join(str(s) for s in sizes)}
