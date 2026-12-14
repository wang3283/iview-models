#!/usr/bin/env python3
# 2026-05-23 - 创建 - 导出 YOLO-seg ONNX 至 Triton 模型仓库（M63）
"""将 Ultralytics YOLO-seg 导出为 ONNX，供 native tritonserver onnxruntime backend 使用。

输出：
  back_emview/static/triton_models/emview_seg_onnx/1/model.onnx
  back_emview/static/triton_models/emview_seg_onnx/config.pbtxt
"""
from __future__ import annotations

import os
import shutil
import sys

from test_lib.bootstrap import back_emview_root, ensure_back_emview_path

ROOT = back_emview_root()
REPO = os.path.join(ROOT, "static/triton_models/emview_seg_onnx")
VERSION_DIR = os.path.join(REPO, "1")
ONNX_OUT = os.path.join(VERSION_DIR, "model.onnx")

CONFIG_PBTXT = """# 2026-05-23 - 创建 - YOLO-seg ONNX（M63，需 tritonserver + onnxruntime）
name: "emview_seg_onnx"
backend: "onnxruntime"
max_batch_size: 1

input [
  {
    name: "images"
    data_type: TYPE_FP32
    dims: [ 3, 640, 640 ]
  }
]

output [
  {
    name: "output0"
    data_type: TYPE_FP32
    dims: [ -1, -1, -1 ]
  }
]

instance_group [
  {
    count: 1
    kind: KIND_CPU
  }
]
"""


def _find_weights() -> str:
    """查找可用 YOLO 权重"""
    candidates = [
        os.path.join(ROOT, "static/ai_models/yolo/yolov8n-seg.pt"),
        os.path.join(ROOT, "static/ai_models/yolo/best.pt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return ""


def main() -> int:
    ensure_back_emview_path()
    os.makedirs(VERSION_DIR, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"[export_triton_onnx] FAIL: ultralytics 未安装: {exc}", file=sys.stderr)
        return 1

    weights = _find_weights()
    if not weights:
        print("[export_triton_onnx] 未找到本地权重，使用 yolov8n-seg.pt（首次可能下载）")
        model = YOLO("yolov8n-seg.pt")
    else:
        print(f"[export_triton_onnx] 使用权重 {weights}")
        model = YOLO(weights)

    export_path = model.export(format="onnx", imgsz=640, simplify=True)
    if not export_path or not os.path.isfile(str(export_path)):
        print("[export_triton_onnx] FAIL: export 未生成 onnx", file=sys.stderr)
        return 1

    src = str(export_path)
    if os.path.abspath(src) != os.path.abspath(ONNX_OUT):
        shutil.copy2(src, ONNX_OUT)

    cfg_path = os.path.join(REPO, "config.pbtxt")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        fh.write(CONFIG_PBTXT)

    size_mb = os.path.getsize(ONNX_OUT) / (1024 * 1024)
    print(f"[export_triton_onnx] wrote {ONNX_OUT} ({size_mb:.2f} MB)")
    print(f"[export_triton_onnx] config {cfg_path}")
    print("[export_triton_onnx] 注意: emview_seg_onnx 使用标准 YOLO 张量 I/O；")
    print("  业务 HTTP 客户端仍用 emview_seg (python/stub) 的 IMAGE/DETECTIONS 协议")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
