# 2026-05-27 - 创建 - 将 EMview 自定义 YOLO-seg 注册到 X-AnyLabeling-Server
# 安装时复制到 X-AnyLabeling-Server/app/models/_emview_plant_organelle.py
from app.core.registry import register_model
from app.models.yolo11_seg import YOLO11Segmentation


@register_model("plant_organelle_seg")
class PlantOrganelleSegmentation(YOLO11Segmentation):
    """EMview 植物细胞器 YOLO-seg（chloroplast / mitochondrion / nucleus）。"""

    pass
