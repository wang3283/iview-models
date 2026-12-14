# 2026-05-22 - 创建 - 形态学指标计算与可视化叠加
# 2026-12-10 - 修改 - M1 长宽比改为 major/minor（≥1），新增 circularity=4πA/P²，roundness=4A/(π·major²)
#                    M2 长短轴改为区域二阶矩（major=4√λ1，minor=4√λ2），新增 orientation_deg
#                    M3 支持带孔对象：面积=外环−内孔，周长=外环+内孔；mask→多边形用 RETR_CCOMP
#                    M7 bbox 统一由外环多边形计算
# 2026-12-11 - 修改 - M1 周长改为同一多边形精确边长（原 0.7px 平滑使周长偏小、圆形度>1）；去锯齿移到生成环时（0.7px）
#                    M3 split_keyhole_rings：未带 holes 的桥接多边形自动拆回外环+内孔，桥边不计周长
#                    N7 mask_to_rings(largest_only)：实例掩膜只取最大连通片及其孔
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ai_workers.adapters.base import ObjectDict
from utils.image_io import imread_bgr

# mask 轮廓走像素中心，真实边界在外侧半个像素；简化容差同时承担去像素锯齿（0.7px：圆周长偏差约 +1%，面积 <1%）
MASK_EDGE_OFFSET = 0.5
MASK_SIMPLIFY_EPS = 0.7
# 多边形视为单位像素方块并集时，二阶矩比离散像素点多 1/12，扣除后与 regionprops 一致
PIXEL_VARIANCE = 1.0 / 12.0


def _ring_array(ring: Sequence[Sequence[float]]) -> Optional[np.ndarray]:
    """[[x,y],...] → (N,2) float64，去掉与首点重复的尾点；不足 3 点返回 None

    参数：
        ring: 顶点序列
    """
    try:
        pts = np.asarray([[float(p[0]), float(p[1])] for p in ring], dtype=np.float64)
    except (TypeError, ValueError, IndexError):
        return None
    if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return None
    return pts


def ring_moments(pts: np.ndarray) -> np.ndarray:
    """格林公式求简单多边形原点矩 [m00, m10, m01, m20, m02, m11]（取正向）

    参数：
        pts: (N,2) 顶点
    """
    x = pts[:, 0]
    y = pts[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    c = x * y1 - x1 * y
    m00 = c.sum() / 2.0
    m10 = ((x + x1) * c).sum() / 6.0
    m01 = ((y + y1) * c).sum() / 6.0
    m20 = ((x * x + x * x1 + x1 * x1) * c).sum() / 12.0
    m02 = ((y * y + y * y1 + y1 * y1) * c).sum() / 12.0
    m11 = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * c).sum() / 24.0
    sign = 1.0 if m00 >= 0 else -1.0
    return np.array([m00, m10, m01, m20, m02, m11], dtype=np.float64) * sign


def _ring_length(pts: np.ndarray) -> float:
    """闭合环周长：与面积用同一多边形的精确边长和（M1，保证 4πA/P² ≤ 1）

    掩膜轮廓的像素锯齿已在 _contour_to_ring 生成环时按 MASK_SIMPLIFY_EPS 抑制，此处不再二次平滑。

    参数：
        pts: (N,2) 顶点
    """
    closed = np.vstack([pts, pts[:1]])
    return float(np.sqrt((np.diff(closed, axis=0) ** 2).sum(axis=1)).sum())


def polygon_bbox(ring: Sequence[Sequence[float]]) -> List[float]:
    """外环多边形 → [x, y, w, h]（浮点，最小外接轴对齐矩形）

    参数：
        ring: 顶点序列
    """
    pts = _ring_array(ring)
    if pts is None:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def _offset_ring(pts: np.ndarray, distance: float) -> np.ndarray:
    """沿顶点角平分法向把环向“环外”平移 distance（正值：外环变大、内孔环变小需传负值）

    参数：
        pts: (N,2) 顶点
        distance: 平移距离（像素）
    """
    x = pts[:, 0]
    y = pts[:, 1]
    area2 = (x * np.roll(y, -1) - np.roll(x, -1) * y).sum()
    sign = 1.0 if area2 > 0 else -1.0
    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)

    def _edge_normal(vec: np.ndarray) -> np.ndarray:
        n = np.stack([vec[:, 1], -vec[:, 0]], axis=1) * sign
        length = np.linalg.norm(n, axis=1, keepdims=True)
        length[length == 0] = 1.0
        return n / length

    n_in = _edge_normal(pts - prev_pts)
    normal = n_in + _edge_normal(next_pts - pts)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    length[length == 0] = 1.0
    bisector = normal / length
    # 仅在尖拐角（转角 ≥ ~74°）做斜接 d/cos(θ/2)，限幅 2 倍；像素台阶的小转角按曲线处理不斜接
    cos_half = np.clip(np.sum(bisector * n_in, axis=1, keepdims=True), 0.5, 1.0)
    cos_half = np.where(cos_half < 0.8, cos_half, 1.0)
    return pts + bisector * (distance / cos_half)


def _contour_to_ring(contour: np.ndarray, is_hole: bool,
                     max_points: int = 0) -> Optional[List[List[float]]]:
    """OpenCV 像素中心轮廓 → 贴合像素外边界的亚像素环

    参数：
        contour: findContours 轮廓（CHAIN_APPROX_NONE）
        is_hole: 是否内孔（内孔向孔内收半像素）
        max_points: >0 时均匀抽稀到该点数以内
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return None
    pts = _offset_ring(pts, -MASK_EDGE_OFFSET if is_hole else MASK_EDGE_OFFSET)
    approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), MASK_SIMPLIFY_EPS, True)
    pts = approx.reshape(-1, 2).astype(np.float64) if len(approx) >= 3 else pts
    if max_points and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, num=max_points, dtype=np.int32)
        pts = pts[idx]
    if len(pts) < 3:
        return None
    return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]


def mask_to_rings(mask: np.ndarray, min_area: float = 0.0,
                  max_points: int = 0,
                  largest_only: bool = False) -> List[Tuple[List[List[float]], List[List[List[float]]]]]:
    """二值 mask → [(外环, [内孔环,...]), ...]，每个连通外环一个对象（RETR_CCOMP）

    参数：
        mask: 二值图（>0 为前景）
        min_area: 外环像素面积下限（扣孔后）
        max_points: 每个环点数上限（0 不限）
        largest_only: 只返回扣孔后面积最大的连通片（实例分割：一个检测 = 一个对象，碎片丢弃）
    """
    if largest_only:
        rings = mask_to_rings(mask, min_area=min_area, max_points=max_points)
        if len(rings) <= 1:
            return rings
        return [max(rings, key=lambda r: compute_ring_metrics(r[0], r[1])["area_pixel"])]
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if not binary.any():
        return []
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]
    out = []
    for idx, h in enumerate(hier):
        if int(h[3]) >= 0:
            continue
        outer = _contour_to_ring(contours[idx], False, max_points)
        if outer is None:
            continue
        holes = []
        child = int(h[2])
        while child >= 0:
            hole = _contour_to_ring(contours[child], True, max_points)
            if hole is not None:
                holes.append(hole)
            child = int(hier[child][0])
        if min_area > 0:
            area = compute_ring_metrics(outer, holes)["area_pixel"]
            if area < min_area:
                continue
        out.append((outer, holes))
    return out


def keyhole_merge(outer: Sequence[Sequence[float]],
                  holes: Sequence[Sequence[Sequence[float]]]) -> List[List[float]]:
    """外环 + 内孔用零宽桥接拼成单个显示多边形（前端 fillPoly 自然留空）

    参数：
        outer: 外环
        holes: 内孔环列表
    """
    result = [[float(p[0]), float(p[1])] for p in outer]
    for hole in holes or []:
        if not hole or len(hole) < 3:
            continue
        hole_pts = [[float(p[0]), float(p[1])] for p in hole]
        best = None
        for oi, op in enumerate(result):
            for hi, hp in enumerate(hole_pts):
                d = (op[0] - hp[0]) ** 2 + (op[1] - hp[1]) ** 2
                if best is None or d < best[0]:
                    best = (d, oi, hi)
        _, oi, hi = best
        ordered = hole_pts[hi:] + hole_pts[:hi] + [hole_pts[hi]]
        result = result[: oi + 1] + ordered + result[oi:]
    return result


def outer_from_keyhole(polygon: Sequence[Sequence[float]],
                       holes: Sequence[Sequence[Sequence[float]]]) -> List[List[float]]:
    """由桥接显示多边形还原外环（去掉内孔顶点与桥接重复点）

    参数：
        polygon: keyhole_merge 产物（或普通外环）
        holes: 内孔环列表
    """
    if not holes:
        return [[float(p[0]), float(p[1])] for p in polygon]
    hole_keys = {(round(float(p[0]), 4), round(float(p[1]), 4)) for h in holes for p in h}
    outer: List[List[float]] = []
    for p in polygon:
        key = (round(float(p[0]), 4), round(float(p[1]), 4))
        if key in hole_keys:
            continue
        if outer and abs(outer[-1][0] - key[0]) < 1e-9 and abs(outer[-1][1] - key[1]) < 1e-9:
            continue
        outer.append([key[0], key[1]])
    if len(outer) >= 2 and outer[0] == outer[-1]:
        outer.pop()
    return outer


def split_keyhole_rings(polygon: Sequence[Sequence[float]]) -> Tuple[List[List[float]], List[List[List[float]]]]:
    """桥接多边形 → (外环, 内孔列表)：去掉往返成对的零宽桥边后按剩余边追踪闭环

    用于未携带 holes 的保存（编辑器 / /annotation/save 提交 keyhole_merge 产物）：
    桥边不计入周长；面积最大的环为外环，其余环为内孔。无成对桥边时原样返回、内孔为空。

    参数：
        polygon: 显示多边形
    """
    pts = [[float(p[0]), float(p[1])] for p in polygon or []]
    n = len(pts)
    if n < 6:
        return pts, []
    keys = [(round(p[0], 4), round(p[1], 4)) for p in pts]
    edges = [(keys[i], keys[(i + 1) % n]) for i in range(n)]
    alive = [e[0] != e[1] for e in edges]
    open_by_edge: Dict[Tuple, List[int]] = {}
    paired = False
    for i, (a, b) in enumerate(edges):
        if not alive[i]:
            continue
        rev = open_by_edge.get((b, a))
        if rev:
            j = rev.pop()
            alive[i] = alive[j] = False
            paired = True
        else:
            open_by_edge.setdefault((a, b), []).append(i)
    if not paired:
        return pts, []
    rings: List[List[List[float]]] = []
    used = [not a for a in alive]
    for start in range(n):
        if used[start]:
            continue
        ring: List[List[float]] = []
        k = start
        while not used[k]:
            used[k] = True
            ring.append(list(keys[k]))
            end = edges[k][1]
            nxt = None
            for step in range(1, n + 1):
                c = (k + step) % n
                if not used[c] and edges[c][0] == end:
                    nxt = c
                    break
                if c == start and edges[c][0] == end:
                    nxt = c
                    break
            if nxt is None:
                break
            k = nxt
        if len(ring) >= 3:
            rings.append(ring)
    if not rings:
        return pts, []
    areas = [float(ring_moments(np.asarray(r, dtype=np.float64))[0]) for r in rings]
    order = sorted(range(len(rings)), key=lambda i: areas[i], reverse=True)
    holes = [rings[i] for i in order[1:] if areas[i] > 1e-6]
    return rings[order[0]], holes


def holes_still_present(polygon: Sequence[Sequence[float]],
                        holes: Sequence[Sequence[Sequence[float]]]) -> bool:
    """多边形被手工编辑后判断内孔是否仍在（内孔顶点全部保留才算）

    参数：
        polygon: 显示多边形
        holes: 内孔环列表
    """
    if not holes:
        return False
    keys = {(round(float(p[0]), 4), round(float(p[1]), 4)) for p in polygon or []}
    for hole in holes:
        for p in hole:
            if (round(float(p[0]), 4), round(float(p[1]), 4)) not in keys:
                return False
    return True


def _empty_metrics() -> Dict[str, Any]:
    """全零指标模板"""
    return {
        "area_pixel": 0.0,
        "perimeter_pixel": 0.0,
        "major_axis_pixel": 0.0,
        "minor_axis_pixel": 0.0,
        "equivalent_diameter_pixel": 0.0,
        "roundness": 0.0,
        "circularity": 0.0,
        "aspect_ratio": 0.0,
        "orientation_deg": 0.0,
        "bbox": [0.0, 0.0, 0.0, 0.0],
    }


def compute_ring_metrics(outer: Sequence[Sequence[float]],
                         holes: Optional[Sequence[Sequence[Sequence[float]]]] = None) -> Dict[str, Any]:
    """外环 + 内孔 → 像素单位形态指标（全部来自同一组环）

    定义：
        area = |外环| − Σ|内孔|
        perimeter = 外环 + 内孔周长（同一多边形精确边长，不含 keyhole 桥边）
        major/minor = 4√λ1 / 4√λ2（区域二阶中心矩协方差特征值，与 regionprops 一致）
        aspect_ratio = major / minor（≥1）
        circularity = 4πA / P²
        roundness = 4A / (π·major²)
        orientation_deg = 主轴与 x 轴夹角（图像坐标，y 向下，范围 (-90, 90]）

    参数：
        outer: 外环
        holes: 内孔环列表
    """
    metrics = _empty_metrics()
    outer_pts = _ring_array(outer)
    if outer_pts is None:
        return metrics
    moments = ring_moments(outer_pts)
    perimeter = _ring_length(outer_pts)
    for hole in holes or []:
        hole_pts = _ring_array(hole)
        if hole_pts is None:
            continue
        moments = moments - ring_moments(hole_pts)
        perimeter += _ring_length(hole_pts)
    m00, m10, m01, m20, m02, m11 = [float(v) for v in moments]
    metrics["bbox"] = polygon_bbox(outer)
    metrics["perimeter_pixel"] = perimeter
    if m00 <= 0:
        return metrics
    area = m00
    metrics["area_pixel"] = area
    metrics["equivalent_diameter_pixel"] = math.sqrt(4.0 * area / math.pi)
    if perimeter > 0:
        metrics["circularity"] = 4.0 * math.pi * area / (perimeter ** 2)
    cx = m10 / m00
    cy = m01 / m00
    mu20 = max(m20 / m00 - cx * cx - PIXEL_VARIANCE, 0.0)
    mu02 = max(m02 / m00 - cy * cy - PIXEL_VARIANCE, 0.0)
    mu11 = m11 / m00 - cx * cy
    half_diff = (mu20 - mu02) / 2.0
    root = math.sqrt(half_diff * half_diff + mu11 * mu11)
    lam1 = (mu20 + mu02) / 2.0 + root
    lam2 = max((mu20 + mu02) / 2.0 - root, 0.0)
    major = 4.0 * math.sqrt(max(lam1, 0.0))
    minor = 4.0 * math.sqrt(lam2)
    metrics["major_axis_pixel"] = major
    metrics["minor_axis_pixel"] = minor
    if minor > 0:
        metrics["aspect_ratio"] = major / minor
    if major > 0:
        metrics["roundness"] = 4.0 * area / (math.pi * major * major)
    angle = 0.5 * math.degrees(math.atan2(2.0 * mu11, mu20 - mu02))
    metrics["orientation_deg"] = 90.0 if angle <= -90.0 else angle
    return metrics


def compute_morphology(obj: ObjectDict) -> Dict[str, Any]:
    """对单个对象计算形态指标（像素单位），polygon 为外环，obj.holes 为内孔

    无多边形时退化为 bbox 矩形

    参数：
        obj: ObjectDict

    返回：
        指标字典（含 bbox）
    """
    if obj.polygon and len(obj.polygon) >= 3:
        return compute_ring_metrics(obj.polygon, getattr(obj, "holes", None) or [])
    x, y, w, h = [float(v) for v in (obj.bbox or [0, 0, 0, 0])[:4]]
    rect = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    return compute_ring_metrics(rect, [])


def enrich_object(obj: ObjectDict) -> Dict[str, Any]:
    """推理对象 → 入库/落盘结构：bbox 取自外环（M7），polygon 为显示多边形，holes 单独保存

    参数：
        obj: ObjectDict（polygon 为外环）
    """
    morph = compute_morphology(obj)
    holes = [h for h in (getattr(obj, "holes", None) or []) if h and len(h) >= 3]
    polygon = keyhole_merge(obj.polygon, holes) if holes and obj.polygon else obj.polygon
    return {
        "class_name": obj.class_name,
        "confidence": obj.confidence,
        **morph,
        "polygon": polygon,
        "holes": holes or None,
    }


def _draw_rings(canvas: np.ndarray, obj: ObjectDict, value) -> bool:
    """把对象（含孔）填充到画布；无多边形返回 False

    参数：
        canvas: 画布
        obj: ObjectDict
        value: 填充值
    """
    if not obj.polygon or len(obj.polygon) < 3:
        return False
    rings = [np.round(np.asarray(obj.polygon, dtype=np.float64)).astype(np.int32)]
    for hole in getattr(obj, "holes", None) or []:
        if hole and len(hole) >= 3:
            rings.append(np.round(np.asarray(hole, dtype=np.float64)).astype(np.int32))
    cv2.fillPoly(canvas, rings, value)
    return True


def overlay_objects(image_path: str, objects: List[ObjectDict],
                    out_path: str, color: Tuple[int, int, int] = (0, 255, 90)) -> str:
    """生成叠加 overlay JPG

    参数：
        image_path: 原图路径
        objects: 识别对象
        out_path: 输出路径
        color: BGR

    返回：
        输出路径
    """
    img = imread_bgr(image_path)
    if img is None:
        return out_path
    overlay = img.copy()
    for obj in objects:
        if _draw_rings(overlay, obj, color):
            pts = np.asarray(obj.polygon, dtype=np.int32)
            cv2.polylines(overlay, [pts], True, color, 2)
        else:
            x, y, w, h = [int(v) for v in obj.bbox]
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, blended, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path


def save_mask(image_shape: Tuple[int, int], objects: List[ObjectDict],
              out_path: str) -> str:
    """生成 mask PNG（单通道，对象编号作为像素值；内孔不填）

    参数：
        image_shape: (height, width)
        objects: 识别对象
        out_path: 输出路径
    """
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint16)
    for idx, obj in enumerate(objects, start=1):
        if not _draw_rings(mask, obj, idx):
            x, y, ww, hh = [int(v) for v in obj.bbox]
            mask[max(y, 0):y + hh, max(x, 0):x + ww] = idx
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, mask)
    return out_path
