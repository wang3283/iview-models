# iview-models | AGPL-3.0 (see LICENSE)
# Training/evaluation script used for the iView task models (run on 2026-11-23/24).
# Original file: script/train_sem.py (SHA-256 85442a90d0979323bf3f00098a2f9888f21bc11842052ca67215405d2fba9a70)
# Only change: absolute data paths replaced by the environment variable IVIEW_DATA_ROOT
# (1 occurrence(s)); everything else is unchanged.


import os

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from ultralytics import YOLO


if __name__ == "__main__":

    model = YOLO("yolo26m-sem.pt")

    model.info()

    model.train(
        data=os.path.join(os.environ.get("IVIEW_DATA_ROOT", "."), "20261123_cell_wall_semantic/data.yaml"),

        # 基础参数
        epochs=200,
        imgsz=1280,
        batch=2,
        device=1,
        workers=8,

        # 优化器
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3,
        weight_decay=0.0005,
        nbs=64,

        # 灰度增强
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,

        # 减少细胞壁连续结构的破坏
        degrees=30,
        translate=0.05,
        scale=0.2,
        shear=0.0,
        perspective=0.0,

        flipud=0.5,
        fliplr=0.5,

        # 关闭混合增强
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=0,

        # 训练控制
        amp=True,
        patience=50,
        seed=42,
        deterministic=True,

        # 结果保存
        project="runs/semantic/20261123_cell_wall_semantic",
        name="20261123_cell_wall_yolo26m_1280",

        plots=True,
        save_period=10,
    )
