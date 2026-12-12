# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/train_seg.py (SHA-256 14b011a048b876685559370d05fe5e2b8f6b234c7afbd37ab49f089fb39eef43)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (3 occurrence(s)); everything else is unchanged.

import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

import cv2

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(2)

from ultralytics import YOLO



if __name__ == "__main__":

    model = YOLO(os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "yolo26m-seg.pt"))

    # model.load(os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "yolo26m-seg.pt"))

    # model.info()

    # print("Stride:", model.model.stride)

    model.train(
        data=os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "20261123_organelle7_instance/data.yaml"),
        # optimizer="auto",
        epochs=200,
        imgsz=1280,
        batch=8,
        device=[0,1],
        workers=8,
        nbs = 64,
        max_det=500,
        overlap_mask=False,
        mask_ratio=2, # 原来是2

        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,

        degrees=180,
        flipud=0.5,
        fliplr=0.5,

        mosaic=0.5,
        close_mosaic=20,

        amp=True,
        patience=50,

        project="runs/segment_20261123_organelle7_instance/yolo26m_1280",
        name="scheme_B_yolo26m_1280",
        plots=True,
    )