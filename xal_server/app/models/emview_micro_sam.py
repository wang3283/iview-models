# 2026-06-17 - 创建 - μSAM（micro-sam）注册到 X-AnyLabeling-Server（TEM/SEM/LM 显微分割）
# 2026-12-11 - 修改 - R3 μSAM AIS：get_sam_model(return_state=True) 并把 state 传给
#                      get_predictor_and_segmenter（原先 assert state 空 AssertionError，
#                      日志 Inference error: 冒号后为空，平台显示 0 个形状）
# 2026-12-12 - 修改 - R3 AIS/AMG 可选分块：params.tile_shape + params.halo（须成对、正整数），
#                      分割器缓存按 (模式, 是否分块)，日志带 tile= / halo=；错误参数抛 ValueError
# 安装时复制到 X-AnyLabeling-Server/app/models/emview_micro_sam.py
from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from loguru import logger

from app.core.registry import register_model
from app.schemas.shape import Shape
from . import BaseModel


def _model_type_from_id(model_id: str, params: Dict[str, Any]) -> str:
    """XAL model_id → micro_sam model_type"""
    explicit = str(params.get("micro_sam_model_type") or "").strip()
    if explicit:
        return explicit
    mid = (model_id or "").lower()
    if mid.endswith("_vit_t_em_organelles"):
        return "vit_t_em_organelles"
    if mid.endswith("_vit_b_lm"):
        return "vit_b_lm"
    return "vit_b_em_organelles"


def _normalize_device_for_micro_sam(device: str) -> str:
    """micro-sam 仅接受 cpu / cuda / mps，不接受 cuda:0"""
    dev = str(device or "cuda").strip().lower()
    if dev.startswith("cuda"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "mps":
        return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    return "cpu"


def _prepare_microscopy_image(image: np.ndarray) -> np.ndarray:
    """BGR/OpenCV 输入 → micro_sam 可用的 2D uint8 灰度"""
    if image is None or image.size == 0:
        raise ValueError("empty image")
    if image.ndim == 2:
        gray = image
    elif image.shape[2] >= 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image[:, :, 0]
    if gray.dtype != np.uint8:
        g = gray.astype(np.float32)
        lo, hi = float(g.min()), float(g.max())
        if hi > lo:
            g = (g - lo) / (hi - lo) * 255.0
        gray = g.astype(np.uint8)
    return gray


def _mask_to_shapes(
    mask: np.ndarray,
    *,
    show_masks: bool,
    epsilon_factor: float,
    label: str = "AUTOLABEL_OBJECT",
) -> List[Shape]:
    """二值/标签 mask → polygon shapes"""
    if mask is None or not np.any(mask):
        return []
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shapes: List[Shape] = []
    for contour in contours:
        if cv2.contourArea(contour) < 4:
            continue
        epsilon = epsilon_factor * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = approx.reshape(-1, 2).tolist()
        if len(points) < 3:
            continue
        if points[0] != points[-1]:
            points.append(points[0])
        if not show_masks:
            continue
        shapes.append(Shape(
            label=label,
            shape_type="polygon",
            points=[[float(p[0]), float(p[1])] for p in points],
        ))
    return shapes


def _label_image_to_shapes(
    label_img: np.ndarray,
    *,
    min_area: int,
    show_masks: bool,
    epsilon_factor: float,
) -> List[Shape]:
    """实例标签图 → 多个 polygon"""
    shapes: List[Shape] = []
    if label_img is None:
        return shapes
    for label_id in np.unique(label_img):
        lid = int(label_id)
        if lid <= 0:
            continue
        m = (label_img == lid).astype(np.uint8)
        if int(m.sum()) < min_area:
            continue
        shapes.extend(_mask_to_shapes(
            m,
            show_masks=show_masks,
            epsilon_factor=epsilon_factor,
        ))
    return shapes


def _parse_tile_params(params: Dict[str, Any]):
    """读取可选的 tile_shape / halo，转成 (tile_shape, halo) 元组。

    两个都没给 → (None, None)，整图处理（与旧行为一致）。
    只给其中一个，或不是 2 个正整数 → ValueError（不悄悄忽略）。
    """
    raw_tile = params.get("tile_shape")
    raw_halo = params.get("halo")
    if raw_tile is None and raw_halo is None:
        return None, None
    if raw_tile is None or raw_halo is None:
        raise ValueError("tile_shape 与 halo 须同时提供（或都不提供）")

    def _to_pair(name: str, value: Any):
        if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 2:
            raise ValueError(f"{name} 须为 2 个正整数，如 [768, 768]，收到 {value!r}")
        out = []
        for v in value:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{name} 须为正整数，收到 {value!r}")
            if float(v) != int(v) or int(v) <= 0:
                raise ValueError(f"{name} 须为正整数，收到 {value!r}")
            out.append(int(v))
        return tuple(out)

    tile = _to_pair("tile_shape", raw_tile)
    halo = _to_pair("halo", raw_halo)
    if halo[0] * 2 >= tile[0] or halo[1] * 2 >= tile[1]:
        raise ValueError(f"halo 的 2 倍须小于 tile_shape，收到 tile_shape={list(tile)} halo={list(halo)}")
    return tile, halo


def _tile_log_text(tile, halo) -> str:
    """日志中的分块描述：tile=768x768 halo=128；不分块为 tile=none"""
    if tile is None:
        return "tile=none"
    return f"tile={tile[0]}x{tile[1]} halo={halo[0]}" + (
        "" if halo[0] == halo[1] else f"x{halo[1]}"
    )


def _exc_message(exc: BaseException) -> str:
    """异常文案：AssertionError 等 str(e) 为空时退回类型名"""
    text = str(exc).strip()
    if text:
        return text
    return repr(exc) or type(exc).__name__


@register_model(
    "micro_sam_vit_b_em_organelles",
    "micro_sam_vit_t_em_organelles",
    "micro_sam_vit_b_lm",
)
class EmviewMicroSam(BaseModel):
    """μSAM 显微分割：交互点/框 + 全图自动实例分割（AMG/AIS/APG）。"""

    def load(self):
        from micro_sam.util import get_sam_model

        try:
            import importlib.metadata as _md

            _pkg_ver = _md.version("micro-sam")
        except Exception:
            _pkg_ver = "unknown"
        model_type = _model_type_from_id(getattr(self, "model_id", ""), self.params)
        device = _normalize_device_for_micro_sam(self.params.get("device") or "cuda")
        logger.info(
            "Loading μSAM micro-sam={} model_type={} device={}",
            _pkg_ver,
            model_type,
            device,
        )
        self._model_type = model_type
        self._device = device
        # AIS / APG 需要 checkpoint 里的 decoder_state；return_state=True 一并取回
        loaded = get_sam_model(
            model_type=model_type,
            device=device,
            return_state=True,
        )
        if isinstance(loaded, tuple) and len(loaded) >= 2:
            self.predictor, self._state = loaded[0], loaded[1]
        else:
            self.predictor = loaded
            self._state = {}
        if not isinstance(self._state, dict):
            self._state = {}
        self._segmenter = None
        self._segmenter_mode = None
        has_decoder = "decoder_state" in self._state
        logger.info(
            "μSAM loaded: {} decoder_state={}",
            model_type,
            has_decoder,
        )

    def _resolve_device(self) -> str:
        return _normalize_device_for_micro_sam(self._device or "cuda")

    def _get_segmenter(self, segmentation_mode: str, is_tiled: bool = False):
        from micro_sam.automatic_segmentation import get_predictor_and_segmenter

        mode = (segmentation_mode or "ais").strip().lower()
        is_tiled = bool(is_tiled)
        state = self._state if isinstance(getattr(self, "_state", None), dict) else {}
        # AIS/APG 必须有 decoder；缺则退回 AMG，避免空 AssertionError
        if mode in ("ais", "apg", "auto") and "decoder_state" not in state:
            logger.warning(
                "μSAM mode={} 需要 decoder_state，当前权重无解码器，改用 amg",
                mode,
            )
            mode = "amg"
        # 缓存按“模式 + 是否分块”区分，分块与整图不共用同一个分割器
        cache_key = (mode, is_tiled)
        if self._segmenter is not None and self._segmenter_mode == cache_key:
            return self._segmenter, mode
        _predictor, segmenter = get_predictor_and_segmenter(
            model_type=self._model_type,
            device=self._resolve_device(),
            segmentation_mode=mode,
            is_tiled=is_tiled,
            predictor=self.predictor,
            state=state,
        )
        self._segmenter = segmenter
        self._segmenter_mode = cache_key
        return segmenter, mode

    def predict(self, image: np.ndarray, params: Dict[str, Any]) -> Dict[str, Any]:
        marks = params.get("marks") or []
        if marks:
            return self._predict_interactive(image, marks, params)
        return self._predict_automatic(image, params)

    def _predict_interactive(
        self,
        image: np.ndarray,
        marks: List[Dict[str, Any]],
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        gray = _prepare_microscopy_image(image)
        rgb = np.stack([gray, gray, gray], axis=-1)

        point_coords: List[List[float]] = []
        point_labels: List[int] = []
        box_coords: Optional[List[float]] = None

        for mark in marks:
            mtype = mark.get("type")
            data = mark.get("data") or []
            if mtype == "point" and len(data) == 2:
                point_coords.append([float(data[0]), float(data[1])])
                point_labels.append(int(mark.get("label", 1)))
            elif mtype == "rectangle" and len(data) == 4:
                box_coords = [float(v) for v in data]

        if not point_coords and box_coords is None:
            return {"shapes": [], "description": "", "replace": False}

        self.predictor.set_image(rgb)
        p_coords = np.array(point_coords) if point_coords else None
        p_labels = np.array(point_labels) if point_labels else None
        box = np.array(box_coords)[None, :] if box_coords else None

        masks, scores, _ = self.predictor.predict(
            point_coords=p_coords,
            point_labels=p_labels,
            box=box,
            multimask_output=bool(params.get(
                "multimask_output",
                self.params.get("multimask_output", False),
            )),
        )
        if masks is None or len(masks) == 0:
            return {"shapes": [], "description": "", "replace": False}

        best = masks[0]
        if isinstance(best, torch.Tensor):
            best = best.cpu().numpy()
        show_masks = bool(params.get("show_masks", self.params.get("show_masks", True)))
        epsilon = float(params.get(
            "epsilon_factor",
            self.params.get("epsilon_factor", 0.001),
        ))
        shapes = _mask_to_shapes(best, show_masks=show_masks, epsilon_factor=epsilon)
        return {"shapes": shapes, "description": "", "replace": False}

    def _predict_automatic(
        self,
        image: np.ndarray,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        from micro_sam.automatic_segmentation import automatic_instance_segmentation

        # 参数错误直接抛出，由 predict 接口返回错误，不显示“0 个对象”
        tile_shape, halo = _parse_tile_params(params)
        try:
            gray = _prepare_microscopy_image(image)
            mode = str(params.get(
                "segmentation_mode",
                self.params.get("segmentation_mode", "ais"),
            )).strip().lower()
            min_area = int(params.get(
                "min_area",
                self.params.get("min_area", 100),
            ))
            segmenter, mode = self._get_segmenter(mode, is_tiled=tile_shape is not None)
            tile_kwargs = {}
            if tile_shape is not None:
                tile_kwargs = {"tile_shape": tile_shape, "halo": halo}
            label_img = automatic_instance_segmentation(
                self.predictor,
                segmenter,
                gray,
                output_path=None,
                embedding_path=None,
                verbose=False,
                **tile_kwargs,
            )
            show_masks = bool(params.get("show_masks", self.params.get("show_masks", True)))
            epsilon = float(params.get(
                "epsilon_factor",
                self.params.get("epsilon_factor", 0.001),
            ))
            shapes = _label_image_to_shapes(
                label_img,
                min_area=min_area,
                show_masks=show_masks,
                epsilon_factor=epsilon,
            )
            logger.info(
                "μSAM automatic mode={} {} shapes={}",
                mode,
                _tile_log_text(tile_shape, halo),
                len(shapes),
            )
            return {"shapes": shapes, "description": "", "replace": False}
        except Exception as exc:
            logger.exception("μSAM automatic segmentation failed: {}", _exc_message(exc))
            raise RuntimeError(f"μSAM automatic failed: {_exc_message(exc)}") from exc

    def unload(self):
        if hasattr(self, "predictor"):
            del self.predictor
        self._segmenter = None
        self._segmenter_mode = None
        self._state = {}
        logger.info("μSAM unloaded")
