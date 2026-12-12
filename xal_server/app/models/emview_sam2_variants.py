# 2026-05-31 - 创建 - SAM2.1 Hiera 多尺度注册（Tiny / Small / Base+ / Large）
# 2026-12-11 - 修改 - N7 一次提示只输出一个对象：掩膜取最大连通片及其孔（上游把面积 >均值 20% 的每个碎片都输出成独立形状）
# 安装时复制到 X-AnyLabeling-Server/app/models/emview_sam2_variants.py
from typing import List

import numpy as np

from app.core.registry import register_model
from app.models.segment_anything_2 import SegmentAnything2
from app.schemas.shape import Shape


def _sam2_largest_component_shapes(
    self,
    mask: np.ndarray,
    show_boxes: bool = False,
    show_masks: bool = True,
    epsilon_factor: float = 0.001,
) -> List[Shape]:
    """SAM2 掩膜 → 单个形状：最大连通片外环 + 内孔（attributes.holes），框按该片计算

    参数：
        mask: SAM2 输出掩膜（概率或二值）
        show_boxes: 是否附带外接框
        show_masks: 是否输出多边形
        epsilon_factor: 多边形简化系数（相对周长）
    """
    import cv2

    if hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    binary = (np.asarray(mask) > 0.5).astype(np.uint8)
    if binary.ndim > 2:
        binary = binary.reshape(binary.shape[-2:])
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]
    image_area = binary.shape[0] * binary.shape[1]
    best = None
    dropped = 0
    for idx, h in enumerate(hier):
        if int(h[3]) >= 0:
            continue
        area = float(cv2.contourArea(contours[idx]))
        child = int(h[2])
        while child >= 0:
            area -= float(cv2.contourArea(contours[child]))
            child = int(hier[child][0])
        # 与上游一致：近乎整幅的掩膜视为背景反选，不作为对象
        if area >= image_area * 0.9:
            continue
        if best is None or area > best[1]:
            if best is not None:
                dropped += 1
            best = (idx, area)
        else:
            dropped += 1
    if best is None:
        return []

    def _ring(contour):
        eps = epsilon_factor * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            return None
        pts = [[float(x), float(y)] for x, y in approx]
        pts.append(pts[0])
        return pts

    idx = best[0]
    outer = _ring(contours[idx])
    if outer is None:
        return []
    holes = []
    child = int(hier[idx][2])
    while child >= 0:
        hole = _ring(contours[child])
        if hole is not None:
            holes.append(hole)
        child = int(hier[child][0])
    attributes = {}
    if holes:
        attributes["holes"] = holes
    if dropped:
        attributes["fragments_dropped"] = dropped

    shapes: List[Shape] = []
    if show_masks:
        shapes.append(Shape(
            label="AUTOLABEL_OBJECT",
            shape_type="polygon",
            points=outer,
            attributes=attributes,
        ))
    if show_boxes:
        xs = [p[0] for p in outer]
        ys = [p[1] for p in outer]
        shapes.append(Shape(
            label="AUTOLABEL_OBJECT",
            shape_type="rectangle",
            points=[[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]],
        ))
    return shapes


SegmentAnything2._convert_results_to_shapes = _sam2_largest_component_shapes


@register_model("sam2_hiera_tiny")
class Sam2HieraTiny(SegmentAnything2):
    """EMview SAM2.1 Hiera Tiny 点/框交互分割。"""

    pass


@register_model("sam2_hiera_small")
class Sam2HieraSmall(SegmentAnything2):
    """EMview SAM2.1 Hiera Small 点/框交互分割。"""

    pass


@register_model("sam2_hiera_base_plus")
class Sam2HieraBasePlus(SegmentAnything2):
    """EMview SAM2.1 Hiera Base+ 点/框交互分割。"""

    pass


@register_model("sam2_hiera_large")
class Sam2HieraLarge(SegmentAnything2):
    """EMview SAM2.1 Hiera Large 点/框交互分割。"""

    pass
