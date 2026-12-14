# 2026-05-22 - 创建 - 推理适配器基类与统一返回结构
# 2026-12-10 - 修改 - ObjectDict 增加 holes（M3 带孔对象）
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ObjectDict:
    """单个识别对象的统一结构

    属性：
        class_name: 类别
        confidence: 置信度
        bbox: [x, y, w, h]
        polygon: 多边形顶点 [[x,y],...]
        mask_rle: 行程编码 mask（可选）
        holes: 内孔环列表 [[[x,y],...], ...]，polygon 为外环（M3）
    """
    class_name: str
    confidence: float
    bbox: List[float]
    polygon: List[List[float]] = field(default_factory=list)
    mask_rle: Optional[str] = None
    holes: List[List[List[float]]] = field(default_factory=list)


class BaseSegmenter:
    """分割器基类，所有适配器必须实现 predict"""

    def __init__(self, weights_path: Optional[str] = None, conf: float = 0.3):
        self.weights_path = weights_path
        self.conf = conf

    def load(self) -> None:
        """加载模型权重（子类按需实现）"""
        return None

    @property
    def fallback_mode(self) -> bool:
        """子类可覆盖：是否为降级/mock 推理"""
        return False

    @property
    def engine(self) -> str:
        """推理引擎标识"""
        return self.__class__.__name__

    def predict(self, image_path: str) -> List[ObjectDict]:
        """对单张图像执行推理

        参数：
            image_path: 图像绝对路径

        返回：
            ObjectDict 列表
        """
        raise NotImplementedError
