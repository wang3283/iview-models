# 2026-05-31 - 创建 - SAM2.1 Hiera 多尺度注册（Tiny / Small / Base+ / Large）
# 安装时复制到 X-AnyLabeling-Server/app/models/emview_sam2_variants.py
from app.core.registry import register_model
from app.models.segment_anything_2 import SegmentAnything2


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
