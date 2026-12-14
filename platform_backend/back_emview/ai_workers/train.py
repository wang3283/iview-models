# 2026-05-22 - 创建 - 训练入口（V2 启用）
# 2026-05-23 - 修改 - Ultralytics YOLO-seg 真实训练（G06）
# 2026-06-03 - 修改 - YOLO26 多任务训练、默认 imgsz=1280、训练产物收集
# 2026-11-18 - 修改 - 进度改为 0~1，避免 epoch1 的 progress=1 被当成 100%
# 2026-11-18 - 修改 - 支持从 last.pt resume 续训
# 2026-11-27 - 修改 - train() 传入电镜默认增强与掩膜参数
# 2026-12-10 - 修改 - T1 删除由 mAP50 换算 Dice/IoU；原样保存 Ultralytics 指标（mask/box 分开命名）
import glob
import multiprocessing
import os
import shutil
from typing import Any, Callable, Dict, List, Optional

from core.training.yolo26_catalog import (
    DEFAULT_BATCH,
    DEFAULT_EPOCHS,
    DEFAULT_IMGSZ,
    DEFAULT_SIZE,
    DEFAULT_LR,
    DEFAULT_PATIENCE,
    DEFAULT_WORKERS,
    EM_TRAIN_DEFAULTS,
    resolve_task_code,
    weight_filename,
)
from utils.log_util import get_logger

logger = get_logger("ai_train")


class TrainingCancelled(Exception):
    """用户主动取消训练"""


TRAINABLE_TYPES = (
    "yolo26_seg",
    "yolo26_detect",
    "yolo26_cls",
    "yolo_seg",
    "yolo",
    "yolov8_seg",
)


def _resolve_dataloader_workers(requested: int) -> int:
    """Celery prefork worker 为 daemon 进程，不能 spawn DataLoader 子进程"""
    try:
        n = int(requested)
    except (TypeError, ValueError):
        n = 0
    if n < 0:
        n = 0
    if n > 0 and multiprocessing.current_process().daemon:
        logger.info("训练进程是 daemon，DataLoader workers 从 %s 降为 0", n)
        return 0
    return n


def _parse_device(device: Any) -> Any:
    """把 "0,1" 转成 Ultralytics 双卡列表 [0, 1]"""
    if isinstance(device, (list, tuple)):
        return list(device)
    text = str(device or "cpu").strip()
    if "," not in text:
        return text
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if parts and all(p.isdigit() for p in parts):
        return [int(p) for p in parts]
    return text


def _collect_artifacts(run_dir: str, training_id: str) -> Dict[str, Any]:
    """收集 Ultralytics run 目录中的可视化产物"""
    if not run_dir or not os.path.isdir(run_dir):
        return {}
    rel_base = os.path.join("training", training_id, "artifacts")
    artifacts: Dict[str, Any] = {
        "run_dir": run_dir,
        "charts": [],
        "val_images": [],
        "weights": [],
    }
    chart_names = (
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "BoxPR_curve.png",
        "MaskF1_curve.png",
        "MaskP_curve.png",
        "MaskR_curve.png",
        "MaskPR_curve.png",
    )
    for name in chart_names:
        src = os.path.join(run_dir, name)
        if os.path.isfile(src):
            artifacts["charts"].append({"name": name, "path": src})
    val_paths = sorted(glob.glob(os.path.join(run_dir, "val_batch*.jpg")))[:2]
    for src in val_paths:
        artifacts["val_images"].append({
            "name": os.path.basename(src),
            "path": src,
        })
    weights_dir = os.path.join(run_dir, "weights")
    for name in ("best.pt", "last.pt"):
        src = os.path.join(weights_dir, name)
        if os.path.isfile(src):
            artifacts["weights"].append({"name": name, "path": src})
    csv_path = os.path.join(run_dir, "results.csv")
    if os.path.isfile(csv_path):
        artifacts["results_csv"] = csv_path
    artifacts["rel_prefix"] = rel_base
    return artifacts


def _copy_artifacts_to_media(artifacts: Dict[str, Any], training_id: str,
                             sync_fn: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """复制产物到 data/training/{id}/artifacts 供前端访问"""
    from utils.image_io import absolute_media_path, ensure_dir

    rel_prefix = os.path.join("training", training_id, "artifacts")
    abs_prefix = absolute_media_path(rel_prefix)
    ensure_dir(abs_prefix)
    out: Dict[str, Any] = {"charts": [], "val_images": [], "weights": []}

    def _copy_one(src: str, sub: str) -> str:
        name = os.path.basename(src)
        rel = os.path.join(rel_prefix, sub, name)
        dst = absolute_media_path(rel)
        ensure_dir(dst)
        shutil.copy2(src, dst)
        if sync_fn:
            sync_fn(rel)
        return rel

    for item in artifacts.get("charts") or []:
        rel = _copy_one(item["path"], "charts")
        out["charts"].append({"name": item["name"], "url": rel})
    for item in artifacts.get("val_images") or []:
        rel = _copy_one(item["path"], "val")
        out["val_images"].append({"name": item["name"], "url": rel})
    for item in artifacts.get("weights") or []:
        rel = _copy_one(item["path"], "weights")
        out["weights"].append({"name": item["name"], "url": rel})
    if artifacts.get("results_csv"):
        rel = _copy_one(artifacts["results_csv"], "charts")
        out["results_csv"] = rel
    return out


def run_training(data_yaml: str,
                 model_type: str,
                 output_dir: str,
                 base_model: Optional[str] = None,
                 epochs: int = DEFAULT_EPOCHS,
                 batch_size: int = DEFAULT_BATCH,
                 lr: float = DEFAULT_LR,
                 imgsz: int = DEFAULT_IMGSZ,
                 device: str = "cpu",
                 patience: int = DEFAULT_PATIENCE,
                 workers: int = DEFAULT_WORKERS,
                 train_overrides: Optional[Dict[str, Any]] = None,
                 progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
                 training_id: Optional[str] = None,
                 sync_media_fn: Optional[Callable[[str], None]] = None,
                 cancel_check: Optional[Callable[[], bool]] = None,
                 resume: bool = False,
                 ) -> Dict[str, Any]:
    """启动 YOLO26 / Ultralytics 训练

    参数：
        data_yaml: 数据集 data.yaml 或分类目录
        model_type: yolo26_seg / yolo26_detect / yolo26_cls 等
        output_dir: 训练 run 输出目录（绝对路径）
        base_model: 预训练权重名称或路径
        epochs: 训练轮数
        batch_size: 批大小
        lr: 初始学习率 lr0
        imgsz: 输入尺寸
        device: cpu / 0 / cuda
        patience: 早停 patience
        workers: dataloader workers
        progress_cb: 进度回调
        training_id: 训练 ID（用于产物归档）
        sync_media_fn: MinIO 同步回调
        cancel_check: 取消检查回调
        resume: 若 True 且存在 run/weights/last.pt，则从断点续训

    返回：
        {status, best_weights, metrics, run_dir, artifacts}
    """
    task_code = resolve_task_code(model_type)
    if task_code not in TRAINABLE_TYPES and model_type not in TRAINABLE_TYPES:
        raise ValueError(f"unsupported model_type for training: {model_type}")

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f"ultralytics not available: {exc}") from exc

    os.makedirs(output_dir, exist_ok=True)
    last_pt = os.path.join(output_dir, "run", "weights", "last.pt")
    do_resume = bool(resume) and os.path.isfile(last_pt)
    weights = (base_model or "").strip()
    if do_resume:
        weights = last_pt
    elif not weights:
        weights = weight_filename(task_code, DEFAULT_SIZE)
    if weights and not os.path.isabs(weights) and not weights.endswith(".pt"):
        weights = weight_filename(task_code, DEFAULT_SIZE)

    logger.info(
        "YOLO train start task=%s weights=%s imgsz=%s resume=%s",
        task_code, weights, imgsz, do_resume,
    )
    model = YOLO(weights)

    last_loss = None

    def _on_epoch_end(trainer) -> None:
        nonlocal last_loss
        if cancel_check and cancel_check():
            trainer.stop = True
            return
        ep = int(getattr(trainer, "epoch", 0)) + 1
        total = int(getattr(trainer, "epochs", epochs) or epochs)
        loss_val = None
        try:
            if hasattr(trainer, "loss_items") and trainer.loss_items is not None:
                loss_val = float(sum(trainer.loss_items))
            elif hasattr(trainer, "tloss") and trainer.tloss is not None:
                loss_val = float(trainer.tloss)
        except Exception:
            pass
        if loss_val is not None:
            last_loss = loss_val
        if not progress_cb:
            return
        # progress 用 0~1，避免 int(100*1/100)=1 被前端当成 100%
        progress_cb({
            "progress": float(ep) / float(max(total, 1)),
            "epoch": ep,
            "epochs": total,
            "loss": last_loss,
        })

    model.add_callback("on_train_epoch_end", _on_epoch_end)

    train_kwargs: Dict[str, Any] = {
        "data": data_yaml,
        "epochs": max(1, int(epochs)),
        "batch": max(1, int(batch_size)),
        "lr0": float(lr),
        "imgsz": int(imgsz),
        "project": output_dir,
        "name": "run",
        "exist_ok": True,
        "device": _parse_device(device),
        "patience": int(patience),
        "workers": _resolve_dataloader_workers(workers),
        "verbose": False,
    }
    train_kwargs.update(EM_TRAIN_DEFAULTS)
    for key, val in (train_overrides or {}).items():
        if key in EM_TRAIN_DEFAULTS and val is not None:
            train_kwargs[key] = val
    if do_resume:
        # Ultralytics：从 last.pt 恢复优化器/epoch，其余超参以 checkpoint 为准
        train_kwargs["resume"] = True
    try:
        results = model.train(**train_kwargs)
    except TrainingCancelled:
        raise
    except Exception as exc:
        if cancel_check and cancel_check():
            raise TrainingCancelled("training cancelled by user") from exc
        raise

    if cancel_check and cancel_check():
        raise TrainingCancelled("training cancelled by user")

    run_dir = str(getattr(results, "save_dir", os.path.join(output_dir, "run")))
    best_src = os.path.join(run_dir, "weights", "best.pt")
    if not os.path.isfile(best_src):
        best_src = os.path.join(run_dir, "weights", "last.pt")
    if not os.path.isfile(best_src):
        raise RuntimeError("training finished but best.pt not found")

    # Ultralytics results_dict 原样取值，名称照实写；Dice/IoU 只由测试集评估计算
    metrics: Dict[str, float] = {}
    keymap = {
        "metrics/mAP50(M)": "mask_map50",
        "metrics/mAP50-95(M)": "mask_map50_95",
        "metrics/precision(M)": "mask_precision",
        "metrics/recall(M)": "mask_recall",
        "metrics/mAP50(B)": "box_map50",
        "metrics/mAP50-95(B)": "box_map50_95",
        "metrics/precision(B)": "box_precision",
        "metrics/recall(B)": "box_recall",
        "metrics/accuracy_top1": "accuracy_top1",
        "metrics/accuracy_top5": "accuracy_top5",
    }
    rd = getattr(results, "results_dict", None) or {}
    for src_key, dst_key in keymap.items():
        if rd.get(src_key) is not None:
            try:
                metrics[dst_key] = float(rd[src_key])
            except (TypeError, ValueError):
                pass

    raw_artifacts = _collect_artifacts(run_dir, training_id or "unknown")
    media_artifacts: Dict[str, Any] = {}
    if training_id and raw_artifacts:
        media_artifacts = _copy_artifacts_to_media(
            raw_artifacts, training_id, sync_fn=sync_media_fn)

    return {
        "status": "completed",
        "best_weights": best_src,
        "metrics": metrics,
        "run_dir": run_dir,
        "artifacts": media_artifacts,
        "task_code": task_code,
        "base_weights": weights,
        "imgsz": int(imgsz),
    }
