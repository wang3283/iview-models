"""annotation_svc_training — split from annotation_service (behavior unchanged)"""
# 2026-12-10 - 修改 - T1 训练指标记出处、YOLO 训练后测试集评估；T2 正式环境拒绝 force_mock/seed_*，模拟模型标 is_mock
# 2026-12-10 - 修改 - T3 评估改由 model_eval_service 在快照 test 划分上做；无样本报错不回退；模型卡只由评估写入
# 2026-12-10 - 修改 - T5 nnU-Net meta 记录训练输入通道 channel_names
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session

from models.mysql.analysis import DetectedObject, ModelVersion
from models.mysql.annotation import (
    AnnotationTask,
    Dataset,
    DatasetImage,
    ImageClassLabel,
    TrainingJob,
)
from models.mysql.dict_data import DictSampleType
from models.mysql.image import Image
from models.mysql.user import User
from utils.database.mysql_db import SessionLocal
from utils.errors import BizError, ERR_ANNOTATION_INVALID, ERR_TASK_FAILED
from utils.image_io import absolute_media_path, ensure_dir
from utils.log_util import get_logger
from services.research_group_service import (
    apply_annotation_task_scope,
    apply_dataset_scope,
    apply_training_job_scope,
    ensure_user_can_access_annotation_task,
    ensure_user_can_access_dataset,
    ensure_user_can_access_training_job,
    is_admin,
)
from utils.class_name_util import parse_target_codes

from services.annotation_svc_common import *  # noqa: F403
from services.annotation_svc_common import _resolve_user_display_map
from services.annotation_svc_dataset import _append_train_log, register_model, validate_dataset_for_training

def get_yolo26_training_catalog() -> Dict[str, Any]:
    """YOLO26 训练目录（任务类型、尺寸、默认超参）"""
    from core.training.yolo26_catalog import build_catalog
    return build_catalog()
def get_nnunetv2_training_catalog() -> Dict[str, Any]:
    """nnUNet v2 训练目录（配置、折数、CLI 可用性）"""
    from core.training.nnunetv2_catalog import build_catalog
    return build_catalog()
def get_training_catalog_bundle() -> Dict[str, Any]:
    """YOLO26 + nnUNet v2 训练目录（前端架构选择）"""
    return {
        "yolo26": get_yolo26_training_catalog(),
        "nnunetv2": get_nnunetv2_training_catalog(),
    }
def ensure_yolo26_weights(task_code: str, size: Optional[str] = None) -> Dict[str, Any]:
    """预下载 YOLO26 权重"""
    from core.training.weight_manager import ensure_task_weights, ensure_weight
    from core.training.yolo26_catalog import weight_filename, resolve_task_code
    code = resolve_task_code(task_code)
    if size:
        return {"items": [ensure_weight(weight_filename(code, size))]}
    return {"items": ensure_task_weights(code)}
def check_yolo26_weight(task_code: str, size: Optional[str] = None) -> Dict[str, Any]:
    """检查 YOLO26 权重是否已在本地（不触发下载）"""
    from core.training.weight_manager import check_weight
    from core.training.yolo26_catalog import weight_filename, resolve_task_code, DEFAULT_SIZE
    code = resolve_task_code(task_code)
    sz = (size or DEFAULT_SIZE).lower()
    return check_weight(weight_filename(code, sz))
_MOCK_PARAM_KEYS = ("force_mock", "epoch_sleep")


def _mock_params_present(params: Optional[Dict[str, Any]]) -> List[str]:
    """参数中出现的模拟训练键（force_mock、seed_*）"""
    keys = []
    for key, val in (params or {}).items():
        if (key in _MOCK_PARAM_KEYS or str(key).startswith("seed_")) and val not in (None, False, "", 0):
            keys.append(str(key))
    return keys


def _reject_mock_params(params: Optional[Dict[str, Any]]) -> None:
    """T2：正式配置下提交/审批/执行带模拟训练参数时拒绝

    参数：
        params: 训练参数
    """
    import config
    if getattr(config, "TRAINING_ALLOW_MOCK", False):
        return
    keys = _mock_params_present(params)
    if keys:
        raise BizError(ERR_TASK_FAILED,
                       f"正式环境禁用模拟训练参数：{', '.join(sorted(keys))}",
                       http_status=400)


def _training_progress(training_id: str) -> Dict[str, Any]:
    """从 Redis 读取训练进度（返回 0~1 小数）

    YOLO 回调把 progress 写成 0–100 整数百分数，epoch=1 时值为 1，
    若按「≤1 即小数」会误当成 100%。有 epoch/epochs 时优先用轮次比。
    """
    from utils.database.redis_db import get_progress
    raw = get_progress(f"training:{training_id}") or {}
    epoch = raw.get("epoch")
    epochs = raw.get("epochs")
    progress = raw.get("progress")
    if epoch is not None and epochs not in (None, 0, "0"):
        try:
            progress = float(epoch) / float(max(int(epochs), 1))
        except (TypeError, ValueError):
            progress = None
    elif progress is not None:
        try:
            progress = float(progress)
            # YOLO 回调写 0–100；nnUNet 写 0–1。无轮次时仅 >1 按百分数换算
            if progress > 1.0:
                progress = progress / 100.0
        except (TypeError, ValueError):
            progress = None
    return {
        "progress": progress,
        "current_epoch": epoch,
        "total_epochs": epochs,
        "loss": raw.get("loss"),
    }
def _enrich_metrics_with_dataset_eval(db: Session, model_id: str,
                                      dataset_id: Optional[str],
                                      base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """训练完成后在数据集快照 test 划分上评估（T3），结果并入 final_metrics；模型卡由评估本身写回"""
    out: Dict[str, Any] = dict(base or {})
    try:
        eval_data = evaluate_model(db, model_id, dataset_id)
        qc = eval_data.get("metrics") or {}
        for key in ("precision", "recall", "f1", "pixel_dice", "pixel_iou", "mask_ap50", "mask_ap50_95"):
            if qc.get(key) is not None:
                out[f"test_{key}"] = qc[key]
        out["eval_sample_count"] = eval_data.get("evaluated_count")
        out["eval_total_samples"] = eval_data.get("sample_count")
        out["eval_set"] = eval_data.get("eval_set")
        out["eval_source"] = eval_data.get("source")
    except Exception as exc:
        logger.warning("训练后测试集评估失败 model=%s: %s", model_id, exc)
        out["eval_error"] = str(getattr(exc, "message", None) or exc)[:200]
    return out
def _apply_qc_metrics_to_model(db: Session, model_id: str,
                               metrics: Dict[str, Any]) -> None:
    """模型卡 P/R/Dice/IoU 只由测试集评估写入（run_test_evaluation 内已写回），此处不再覆盖"""
    return None
def _serialize_training_job(job: TrainingJob, include_detail: bool = False,
                            *, user_map: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
                            dataset_name: Optional[str] = None,
                            model_published: Optional[bool] = None) -> Dict[str, Any]:
    """训练任务序列化"""
    params = dict(job.parameter_config or {})
    prog = _training_progress(job.training_id)
    summary = params.get("training_summary") or {}
    umap = user_map or {}
    creator = umap.get(job.created_by) or {}
    review = params.get("review") or {}
    total_epochs = (
        prog.get("total_epochs")
        or params.get("epochs")
        or params.get("num_epochs")
    )
    row = {
        "training_id": job.training_id,
        "dataset_id": job.dataset_id,
        "dataset_name": dataset_name,
        "model_name": job.model_name,
        "model_type": job.model_type,
        "status": job.status,
        "output_model_id": job.output_model_id,
        "model_id": job.output_model_id,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "started_time": job.started_time.isoformat() if job.started_time else None,
        "finished_time": job.finished_time.isoformat() if job.finished_time else None,
        "created_by": job.created_by,
        "creator_username": creator.get("username"),
        "creator_full_name": creator.get("full_name"),
        "progress": prog.get("progress") if job.status in ("pending", "running") else (
            1.0 if job.status == "completed" else prog.get("progress")
        ),
        "current_epoch": prog.get("current_epoch") or summary.get("final_epoch"),
        "total_epochs": total_epochs,
        "loss": prog.get("loss") or summary.get("last_train_loss"),
        "gpu_id": job.gpu_id,
        "review_action": review.get("action"),
        "reviewed_at": review.get("reviewed_at"),
        "reject_reason": review.get("reason"),
        "legacy_no_review": (
            job.status in ("completed", "running", "pending", "failed", "cancelled")
            and not review.get("action")
            and job.status != "pending_approval"
        ),
    }
    if model_published is not None:
        row["model_published"] = bool(model_published)
    elif job.output_model_id:
        row["model_published"] = None
    if include_detail:
        row["parameter_config"] = params
        row["base_model"] = job.base_model
        row["artifacts"] = params.get("artifacts")
        row["final_metrics"] = params.get("final_metrics")
        row["error_message"] = params.get("error")
        review = params.get("review") or {}
        if review:
            row["review"] = review
            row["reject_reason"] = review.get("reason")
        from utils.database.redis_db import get_training_logs
        row["logs"] = get_training_logs(job.training_id)
    return row
def _training_cancelled(training_id: str) -> bool:
    """检查训练任务是否已被用户取消"""
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
        return bool(job and job.status == "cancelled")
    finally:
        db.close()
def cancel_training(db: Session, training_id: str,
                    cancelled_by: Optional[str] = None) -> Dict[str, Any]:
    """取消后台训练任务（pending/running）

    参数：
        db: Session
        training_id: 训练任务 ID
        cancelled_by: 操作人
    返回：
        {training_id, status}
    """
    job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
    if not job:
        raise BizError(ERR_TASK_FAILED, "训练任务不存在", http_status=404)
    if job.status in ("completed", "failed", "cancelled", "rejected"):
        raise BizError(ERR_TASK_FAILED,
                       f"当前状态不可取消: {job.status}",
                       http_status=400)
    job.status = "cancelled"
    job.finished_time = datetime.now()
    params = dict(job.parameter_config or {})
    params["cancelled_by"] = cancelled_by or "system"
    params["cancelled_at"] = datetime.now().isoformat()
    job.parameter_config = params
    db.commit()

    if job.celery_task_id:
        try:
            from celery.result import AsyncResult
            AsyncResult(job.celery_task_id).revoke(terminate=True)
        except Exception as exc:
            logger.warning("撤销训练 Celery 任务失败 %s: %s", training_id, exc)

    from utils.database.redis_db import publish_progress
    publish_progress(f"training:{training_id}", {
        "progress": 0,
        "training_id": training_id,
        "status": "cancelled",
        "message": "训练已取消",
    })
    logger.info("训练已取消 training_id=%s by=%s", training_id, cancelled_by)
    return {"training_id": training_id, "status": "cancelled"}
def start_training(db: Session, *,
                   dataset_id: str,
                   model_name: str,
                   model_type: str = "yolo_seg",
                   base_model: Optional[str] = None,
                   parameter_config: Optional[Dict[str, Any]] = None,
                   gpu_id: Optional[str] = None,
                   created_by: str = "system",
                   target_code: Optional[str] = None,
                   microscope_code: Optional[str] = None) -> str:
    """V2：发起一次训练任务

    参数：
        db: Session
        dataset_id: 训练集 ID
        model_name: 待训练模型名（同名将自动 +时间戳生成新版本）
        model_type: 模型架构 code
        base_model: 预训练权重（可空）
        parameter_config: 超参字典
        gpu_id: GPU 资源
        created_by: 创建人
        target_code / microscope_code: 用于训练后写回 ModelVersion
    返回：
        training_id
    """
    ds = db.query(Dataset).filter(Dataset.dataset_id == dataset_id).first()
    if not ds:
        raise BizError(ERR_TASK_FAILED, "数据集不存在", http_status=404)
    check = validate_dataset_for_training(db, dataset_id)
    if not check.get("ready"):
        n = check.get("unlabeled_count") or 0
        raise BizError(
            ERR_ANNOTATION_INVALID,
            f"数据集中有 {n} 张图像未完成标注，请先补全标注后再训练",
            http_status=400,
            detail=check,
        )
    _reject_mock_params(parameter_config)
    training_id = f"TR-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8]}"
    parameter_config = dict(parameter_config or {})
    from core.training.nnunetv2_catalog import is_nnunet_task
    if is_nnunet_task(model_type):
        from core.training.nnunetv2_catalog import (
            normalize_train_params as normalize_nnunet_params,
            resolve_task_code as resolve_nnunet_task,
        )
        task_code = resolve_nnunet_task(model_type)
        parameter_config = normalize_nnunet_params(task_code, parameter_config)
        model_type = task_code
        base_model = base_model or "nnunetv2_pretrained"
    else:
        from core.training.yolo26_catalog import (
            DEFAULT_SIZE, normalize_train_params, resolve_task_code,
        )
        task_code = resolve_task_code(model_type)
        size = parameter_config.get("size") or DEFAULT_SIZE
        parameter_config = normalize_train_params(task_code, size, parameter_config)
        if not base_model:
            base_model = parameter_config.get("base_weights")
        model_type = task_code
    parameter_config.setdefault("target_code", target_code or ds.target_code)
    parameter_config.setdefault("microscope_code",
                                microscope_code or ds.microscope_code)
    db.add(TrainingJob(
        training_id=training_id,
        dataset_id=dataset_id,
        model_name=model_name,
        model_type=model_type,
        base_model=base_model,
        parameter_config=parameter_config,
        gpu_id=gpu_id or parameter_config.get("device"),
        status="pending_approval",
        created_by=created_by,
    ))
    db.commit()
    logger.info(
        "训练任务已提交待审核 training_id=%s dataset=%s by=%s",
        training_id, dataset_id, created_by,
    )
    return training_id
def approve_training_job(db: Session, training_id: str, *,
                         reviewer_id: str,
                         parameter_config: Optional[Dict[str, Any]] = None,
                         gpu_id: Optional[str] = None,
                         note: Optional[str] = None) -> Dict[str, Any]:
    """管理员/工程师批准训练任务并自动启动 Celery 训练

    参数：
        db: Session
        training_id: 训练任务 ID
        reviewer_id: 审核人 user_id
        parameter_config: 可选，覆盖/微调超参
        gpu_id: 可选，覆盖 GPU 设备
        note: 可选，审核备注
    返回：
        {training_id, status, celery_task_id}
    """
    job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
    if not job:
        raise BizError(ERR_TASK_FAILED, "训练任务不存在", http_status=404)
    if job.status != "pending_approval":
        raise BizError(ERR_TASK_FAILED,
                       f"当前状态不可批准: {job.status}",
                       http_status=400)

    params = dict(job.parameter_config or {})
    if parameter_config:
        params.update(parameter_config)
    _reject_mock_params(params)
    from core.training.nnunetv2_catalog import is_nnunet_task
    if is_nnunet_task(job.model_type):
        from core.training.nnunetv2_catalog import (
            normalize_train_params as normalize_nnunet_params,
            resolve_task_code as resolve_nnunet_task,
        )
        task_code = resolve_nnunet_task(job.model_type or "nnunetv2_seg")
        params = normalize_nnunet_params(task_code, params)
    else:
        from core.training.yolo26_catalog import (
            DEFAULT_SIZE, normalize_train_params, resolve_task_code,
        )
        task_code = resolve_task_code(job.model_type or "yolo26_seg")
        size = params.get("size") or DEFAULT_SIZE
        params = normalize_train_params(task_code, size, params)
    if gpu_id is not None:
        job.gpu_id = str(gpu_id)
        params["device"] = str(gpu_id)
    elif job.gpu_id:
        params.setdefault("device", job.gpu_id)

    params["review"] = {
        "action": "approved",
        "reviewed_by": reviewer_id,
        "reviewed_at": datetime.now().isoformat(),
        "note": (note or "").strip() or None,
    }
    job.parameter_config = params
    if is_nnunet_task(task_code):
        job.base_model = job.base_model or "nnunetv2_pretrained"
    elif params.get("base_weights"):
        job.base_model = params.get("base_weights")
    job.model_type = task_code
    job.status = "pending"
    db.commit()

    from tasks.ai_tasks import run_training
    async_result = run_training.delay(training_id)
    job.celery_task_id = async_result.id
    db.commit()
    logger.info(
        "训练任务已批准并启动 training_id=%s reviewer=%s celery=%s",
        training_id, reviewer_id, async_result.id,
    )
    return {
        "training_id": training_id,
        "status": "pending",
        "celery_task_id": async_result.id,
    }
def reject_training_job(db: Session, training_id: str, *,
                        reviewer_id: str,
                        reason: str) -> Dict[str, Any]:
    """管理员/工程师驳回训练申请

    参数：
        db: Session
        training_id: 训练任务 ID
        reviewer_id: 审核人 user_id
        reason: 驳回理由（反馈给创建者）
    返回：
        {training_id, status, reason}
    """
    reason = (reason or "").strip()
    if len(reason) < 2:
        raise BizError(ERR_TASK_FAILED, "请填写驳回理由", http_status=400)

    job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
    if not job:
        raise BizError(ERR_TASK_FAILED, "训练任务不存在", http_status=404)
    if job.status != "pending_approval":
        raise BizError(ERR_TASK_FAILED,
                       f"当前状态不可驳回: {job.status}",
                       http_status=400)

    params = dict(job.parameter_config or {})
    params["review"] = {
        "action": "rejected",
        "reviewed_by": reviewer_id,
        "reviewed_at": datetime.now().isoformat(),
        "reason": reason,
    }
    job.parameter_config = params
    job.status = "rejected"
    job.finished_time = datetime.now()
    db.commit()
    logger.info(
        "训练任务已驳回 training_id=%s reviewer=%s reason=%s",
        training_id, reviewer_id, reason[:80],
    )
    return {"training_id": training_id, "status": "rejected", "reason": reason}
def list_pending_training_approvals(db: Session, *,
                                    limit: int = 50,
                                    user: Optional[dict] = None
                                    ) -> List[Dict[str, Any]]:
    """待批准的训练任务列表（审核中心；按课题组范围过滤）"""
    q = (
        db.query(TrainingJob)
        .filter(TrainingJob.status == "pending_approval")
    )
    q = apply_training_job_scope(q, db, user)
    rows = (
        q.order_by(TrainingJob.id.desc())
        .limit(max(1, min(limit, 200)))
        .all()
    )
    ds_ids = list({r.dataset_id for r in rows if r.dataset_id})
    ds_map: Dict[str, str] = {}
    if ds_ids:
        for did, dname in db.query(Dataset.dataset_id, Dataset.dataset_name).filter(
            Dataset.dataset_id.in_(ds_ids)
        ).all():
            ds_map[did] = dname
    user_map = _resolve_user_display_map(
        db, [r.created_by for r in rows if r.created_by])
    return [
        _serialize_training_job(
            j, include_detail=True,
            user_map=user_map,
            dataset_name=ds_map.get(j.dataset_id),
        )
        for j in rows
    ]
def _execute_training_nnunet(training_id: str,
                             progress_cb: Optional[Callable] = None) -> Dict[str, Any]:
    """nnUNet v2 训练链路（与 YOLO26 独立，不影响原有 execute_training 主体）"""
    import shutil

    from ai_workers.dataset_nnunet import export_dataset_to_nnunet
    from ai_workers.train_nnunet import TrainingCancelled, run_nnunet_training
    from utils.database.redis_db import publish_progress
    from utils.image_io import absolute_media_path, ensure_dir, sync_media_to_minio

    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
        if not job:
            raise BizError(ERR_TASK_FAILED, "训练任务不存在")
        if job.status == "cancelled":
            return {"status": "cancelled", "training_id": training_id}
        if job.status not in ("pending", "running"):
            raise BizError(
                ERR_TASK_FAILED,
                f"训练任务状态不可执行: {job.status}",
            )
        ds = db.query(Dataset).filter(Dataset.dataset_id == job.dataset_id).first()
        params: Dict[str, Any] = dict(job.parameter_config or {})

        job.status = "running"
        job.started_time = datetime.now()
        db.commit()
        db.refresh(job)
        if job.status == "cancelled":
            return {"status": "cancelled", "training_id": training_id}

        _append_train_log(
            training_id,
            f"nnUNet v2 训练启动 · 数据集 {job.dataset_id} · 模型 {job.model_name}",
        )

        if params.get("force_mock"):
            _reject_mock_params(params)
            return _execute_training_mock(training_id, job, ds, params,
                                          progress_cb, db)

        nnunet_rel = os.path.join("training", training_id, "nnunet")
        _append_train_log(training_id, "正在导出 nnUNet v2 训练集...")
        export_info = export_dataset_to_nnunet(
            db,
            job.dataset_id,
            nnunet_rel,
            training_id=training_id,
            default_class=params.get("class_name") or (ds.target_code if ds else None),
        )
        params["nnunet_dataset_id"] = export_info.get("nnunet_dataset_id")
        params["nnunet_folder"] = export_info.get("folder_name")
        _append_train_log(
            training_id,
            f"导出完成：{export_info.get('image_count', 0)} 张训练图像，"
            f"Dataset ID {export_info.get('nnunet_dataset_id')}",
        )

        nnunet_root_abs = absolute_media_path(nnunet_rel)

        def _progress(meta: Dict[str, Any]) -> None:
            payload = dict(meta)
            payload["training_id"] = training_id
            if payload.get("epoch") is not None and not payload.get("epochs"):
                payload["epochs"] = params.get("num_epochs")
            publish_progress(f"training:{training_id}", payload)
            ep = payload.get("epoch")
            if ep is not None:
                loss_txt = payload.get("loss")
                loss_str = f"{float(loss_txt):.4f}" if loss_txt is not None else "-"
                _append_train_log(
                    training_id,
                    f"Epoch {ep}/{payload.get('epochs') or params.get('num_epochs') or '?'} · loss={loss_str}",
                )
            if progress_cb:
                progress_cb(state="PROGRESS", meta=payload)

        _append_train_log(
            training_id,
            f"开始 nnUNet v2 · 配置 {params.get('configuration', '2d')} · fold={params.get('fold', 0)}",
        )

        train_out = run_nnunet_training(
            nnunet_root_abs=nnunet_root_abs,
            nnunet_dataset_id=int(export_info["nnunet_dataset_id"]),
            folder_name=str(export_info["folder_name"]),
            configuration=str(params.get("configuration") or "2d"),
            fold=params.get("fold", 0),
            device=str(params.get("device") or job.gpu_id or "cpu"),
            num_epochs=params.get("num_epochs"),
            verify_dataset_integrity=bool(params.get("verify_dataset_integrity", True)),
            continue_training=bool(params.get("continue_training", False)),
            trainer=params.get("trainer"),
            progress_cb=_progress,
            training_id=training_id,
            sync_media_fn=sync_media_to_minio,
            cancel_check=lambda: _training_cancelled(training_id),
        )

        if _training_cancelled(training_id):
            _append_train_log(training_id, "训练已取消", level="warning")
            return {"status": "cancelled", "training_id": training_id}

        _append_train_log(training_id, "训练完成，正在保存 checkpoint 与登记模型...")
        import json as _json

        model_base_rel = os.path.join("models", training_id)
        bundle_rel = os.path.join(model_base_rel, "nnunet_bundle")
        bundle_abs = absolute_media_path(bundle_rel)
        model_folder = train_out.get("model_folder") or os.path.dirname(train_out["best_weights"])
        if os.path.isdir(model_folder):
            if os.path.isdir(bundle_abs):
                shutil.rmtree(bundle_abs)
            shutil.copytree(model_folder, bundle_abs)
            sync_media_to_minio(bundle_rel)

        weights_rel = os.path.join(model_base_rel, "checkpoint_final.pth")
        weights_abs = absolute_media_path(weights_rel)
        ensure_dir(weights_abs)
        shutil.copy2(train_out["best_weights"], weights_abs)
        sync_media_to_minio(weights_rel)

        fold_val = params.get("fold", 0)
        meta_rel = os.path.join(model_base_rel, "nnunet_meta.json")
        meta_payload = {
            "framework": "nnunetv2",
            "configuration": params.get("configuration") or "2d",
            "fold": fold_val,
            "labels": export_info.get("labels") or {},
            "class_names": export_info.get("class_names") or [],
            "nnunet_dataset_id": export_info.get("nnunet_dataset_id"),
            "folder_name": export_info.get("folder_name"),
            "checkpoint": "checkpoint_final.pth",
            "trainer": params.get("trainer"),
            "channel_names": export_info.get("channel_names"),
        }
        meta_abs = absolute_media_path(meta_rel)
        ensure_dir(meta_abs)
        with open(meta_abs, "w", encoding="utf-8") as fp:
            _json.dump(meta_payload, fp, ensure_ascii=False, indent=2)
        sync_media_to_minio(meta_rel)

        metrics = dict(train_out.get("metrics") or {})
        training_summary = dict(train_out.get("training_summary") or {})
        if training_summary:
            params["training_summary"] = training_summary
        metrics["train_count"] = export_info.get("image_count")
        metrics["label_count"] = export_info.get("label_count")
        metrics["class_names"] = export_info.get("class_names")
        if training_summary.get("nnunet_val_dice") is not None:
            metrics["nnunet_val_dice"] = training_summary["nnunet_val_dice"]
        from services.model_metrics_service import SOURCE_NNUNET_VAL, metric_entries
        train_entries = metric_entries(
            metrics, source=SOURCE_NNUNET_VAL, keys=("nnunet_val_dice",),
            eval_set=f"{job.dataset_id}/nnU-Net fold {params.get('fold', 0)}",
            extra={"training_id": training_id},
        )

        version_tag = (params.get("version_tag")
                       or f"v{datetime.now().strftime('%Y%m%d%H%M')}")
        output_model_id = register_model(
            db,
            model_name=job.model_name,
            version=version_tag,
            model_type=job.model_type or "nnunetv2_seg",
            target_code=params.get("target_code") or (ds.target_code if ds else None),
            microscope_code=params.get("microscope_code")
                            or (ds.microscope_code if ds else None),
            file_path=bundle_rel,
            dataset_id=job.dataset_id,
            metrics=metrics,
            description=params.get("description")
                        or f"nnUNet v2 online train from {job.dataset_id}",
            created_by=job.created_by or "system",
            published=False,
            metric_entries=train_entries,
        )

        _append_train_log(training_id, "正在测试集上评估模型...")
        metrics = _enrich_metrics_with_dataset_eval(
            db, output_model_id, job.dataset_id, metrics,
        )
        _apply_qc_metrics_to_model(db, output_model_id, metrics)
        params["final_metrics"] = metrics
        params["artifacts"] = train_out.get("artifacts") or {}
        params["export_info"] = {
            "image_count": export_info.get("image_count"),
            "class_names": export_info.get("class_names"),
            "nnunet_dataset_id": export_info.get("nnunet_dataset_id"),
            "framework": "nnunetv2",
        }

        job.status = "completed"
        job.finished_time = datetime.now()
        job.output_model_id = output_model_id
        job.output_model_path = bundle_rel
        job.parameter_config = params
        db.commit()
        from utils.notify_util import notify_training_complete
        notify_training_complete(
            db,
            training_id=training_id,
            model_name=job.model_name or "",
            output_model_id=output_model_id,
            created_by=job.created_by,
        )
        _append_train_log(training_id, f"训练成功 · 模型 ID {output_model_id}")
        return {
            "status": "completed",
            "training_id": training_id,
            "output_model_id": output_model_id,
            "metrics": metrics,
        }
    except TrainingCancelled:
        logger.info("nnUNet 训练被用户取消 %s", training_id)
        _append_train_log(training_id, "训练已取消", level="warning")
        db2 = SessionLocal()
        try:
            j = db2.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
            if j and j.status != "cancelled":
                j.status = "cancelled"
                j.finished_time = datetime.now()
                db2.commit()
        finally:
            db2.close()
        return {"status": "cancelled", "training_id": training_id}
    except Exception as exc:
        logger.exception("nnUNet 训练失败 %s", training_id)
        _append_train_log(training_id, f"训练失败：{exc}", level="error")
        db2 = SessionLocal()
        try:
            j = db2.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
            if j:
                j.status = "failed"
                j.finished_time = datetime.now()
                p = dict(j.parameter_config or {})
                p["error"] = str(exc)
                j.parameter_config = p
                db2.commit()
        finally:
            db2.close()
        return {"status": "failed", "training_id": training_id,
                "error": str(exc)}
    finally:
        db.close()
def execute_training(training_id: str,
                     progress_cb: Optional[Callable] = None) -> Dict[str, Any]:
    """V2：在 Celery worker 内执行训练（YOLO26 或 nnUNet v2）

    参数：
        training_id: 训练任务 ID
        progress_cb: Celery 进度回调
    返回：
        {status, output_model_id, metrics}
    """
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
        if not job:
            raise BizError(ERR_TASK_FAILED, "训练任务不存在")
        from core.training.nnunetv2_catalog import is_nnunet_task
        if is_nnunet_task(job.model_type):
            return _execute_training_nnunet(training_id, progress_cb)
    finally:
        db.close()

    import shutil

    from ai_workers.dataset_yolo import export_dataset_to_yolo
    from ai_workers.train import TrainingCancelled, run_training as run_yolo_training
    from utils.database.redis_db import publish_progress
    from utils.image_io import absolute_media_path, ensure_dir, sync_media_to_minio

    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
        if not job:
            raise BizError(ERR_TASK_FAILED, "训练任务不存在")
        if job.status == "cancelled":
            return {"status": "cancelled", "training_id": training_id}
        if job.status not in ("pending", "running"):
            raise BizError(
                ERR_TASK_FAILED,
                f"训练任务状态不可执行: {job.status}",
            )
        ds = db.query(Dataset).filter(Dataset.dataset_id == job.dataset_id).first()
        params: Dict[str, Any] = dict(job.parameter_config or {})

        job.status = "running"
        job.started_time = datetime.now()
        db.commit()
        db.refresh(job)
        if job.status == "cancelled":
            return {"status": "cancelled", "training_id": training_id}

        _append_train_log(training_id, f"训练任务启动 · 数据集 {job.dataset_id} · 模型 {job.model_name}")

        if params.get("force_mock"):
            _reject_mock_params(params)
            return _execute_training_mock(training_id, job, ds, params,
                                        progress_cb, db)

        run_abs = absolute_media_path(os.path.join("training", training_id, "runs"))
        ensure_dir(run_abs)
        last_pt = os.path.join(run_abs, "run", "weights", "last.pt")
        do_resume = bool(params.get("resume")) and os.path.isfile(last_pt)

        yolo_rel = os.path.join("training", training_id, "yolo")
        data_yaml_abs = absolute_media_path(os.path.join(yolo_rel, "data.yaml"))
        if do_resume and os.path.isfile(data_yaml_abs):
            _append_train_log(training_id, "检测到断点 last.pt，跳过重新导出，从 checkpoint 续训...")
            export_info = {
                "data_yaml": data_yaml_abs,
                "image_count": params.get("export_image_count"),
                "label_count": params.get("export_label_count"),
                "splits": params.get("export_splits"),
            }
        else:
            do_resume = False
            _append_train_log(training_id, "正在导出 YOLO 训练集...")
            export_info = export_dataset_to_yolo(
                db, job.dataset_id, yolo_rel,
                default_class=params.get("class_name") or (ds.target_code if ds else None),
                export_mode=params.get("export_mode") or "seg",
            )
            params["export_image_count"] = export_info.get("image_count")
            params["export_label_count"] = export_info.get("label_count")
            params["export_splits"] = export_info.get("splits")
            job.parameter_config = params
            db.commit()
            _append_train_log(
                training_id,
                f"导出完成：{export_info.get('image_count', 0)} 张图像，"
                f"{export_info.get('label_count', 0)} 个标注",
            )

        def _progress(meta: Dict[str, Any]) -> None:
            payload = dict(meta)
            payload["training_id"] = training_id
            publish_progress(f"training:{training_id}", payload)
            ep = payload.get("epoch")
            if ep is not None:
                loss_txt = payload.get("loss")
                loss_str = f"{float(loss_txt):.4f}" if loss_txt is not None else "-"
                _append_train_log(
                    training_id,
                    f"Epoch {ep}/{payload.get('epochs') or params.get('epochs', '?')} · loss={loss_str}",
                )
            if progress_cb:
                progress_cb(state="PROGRESS", meta=payload)

        _append_train_log(
            training_id,
            f"{'续训' if do_resume else '开始'} Ultralytics 训练 · {job.model_type} · imgsz={params.get('imgsz', 1280)}",
        )
        from core.training.yolo26_catalog import (
            DEFAULT_BATCH,
            DEFAULT_EPOCHS,
            DEFAULT_LR,
            DEFAULT_PATIENCE,
            DEFAULT_WORKERS,
            EM_TRAIN_DEFAULTS,
        )
        train_out = run_yolo_training(
            data_yaml=export_info["data_yaml"],
            model_type=job.model_type or "yolo26_seg",
            output_dir=run_abs,
            base_model=job.base_model or params.get("base_weights"),
            epochs=int(params.get("epochs", DEFAULT_EPOCHS)),
            batch_size=int(params.get("batch_size", DEFAULT_BATCH)),
            lr=float(params.get("lr", DEFAULT_LR)),
            imgsz=int(params.get("imgsz", 1280)),
            device=str(params.get("device") or job.gpu_id or "cpu"),
            patience=int(params.get("patience", DEFAULT_PATIENCE)),
            workers=int(params.get("workers", DEFAULT_WORKERS)),
            train_overrides={
                key: params[key] for key in EM_TRAIN_DEFAULTS if key in params
            },
            progress_cb=_progress,
            training_id=training_id,
            sync_media_fn=sync_media_to_minio,
            cancel_check=lambda: _training_cancelled(training_id),
            resume=do_resume,
        )

        if _training_cancelled(training_id):
            _append_train_log(training_id, "训练已取消", level="warning")
            return {"status": "cancelled", "training_id": training_id}

        _append_train_log(training_id, "训练完成，正在保存权重与登记模型...")
        weights_rel = os.path.join("models", training_id, "best.pt")
        weights_abs = absolute_media_path(weights_rel)
        ensure_dir(weights_abs)
        shutil.copy2(train_out["best_weights"], weights_abs)
        sync_media_to_minio(weights_rel)

        metrics = dict(train_out.get("metrics") or {})
        metrics["train_count"] = export_info.get("image_count")
        metrics["label_count"] = export_info.get("label_count")
        metrics["export_splits"] = export_info.get("splits")
        from services.model_metrics_service import SOURCE_TRAIN_VAL, metric_entries
        val_split = "val"
        train_entries = metric_entries(
            metrics, source=SOURCE_TRAIN_VAL,
            eval_set=f"{job.dataset_id}/{val_split}",
            image_count=(export_info.get("splits") or {}).get(val_split),
            object_count=(export_info.get("split_labels") or {}).get(val_split),
            extra={"training_id": training_id},
        )
        params["final_metrics"] = metrics
        params["artifacts"] = train_out.get("artifacts") or {}
        params["export_info"] = {
            "image_count": export_info.get("image_count"),
            "class_names": export_info.get("class_names"),
            "export_mode": export_info.get("export_mode"),
        }

        version_tag = (params.get("version_tag")
                       or f"v{datetime.now().strftime('%Y%m%d%H%M')}")
        output_model_id = register_model(
            db,
            model_name=job.model_name,
            version=version_tag,
            model_type=job.model_type or "yolo26_seg",
            target_code=params.get("target_code") or (ds.target_code if ds else None),
            microscope_code=params.get("microscope_code")
                            or (ds.microscope_code if ds else None),
            file_path=weights_rel,
            dataset_id=job.dataset_id,
            metrics=metrics,
            description=params.get("description")
                        or f"YOLO26 online train from {job.dataset_id}",
            created_by=job.created_by or "system",
            published=False,
            metric_entries=train_entries,
        )

        _append_train_log(training_id, "正在测试集上评估模型...")
        metrics = _enrich_metrics_with_dataset_eval(
            db, output_model_id, job.dataset_id, metrics,
        )
        _apply_qc_metrics_to_model(db, output_model_id, metrics)
        params["final_metrics"] = metrics

        job.status = "completed"
        job.finished_time = datetime.now()
        job.output_model_id = output_model_id
        job.output_model_path = weights_rel
        job.parameter_config = params
        db.commit()
        from utils.notify_util import notify_training_complete
        notify_training_complete(
            db,
            training_id=training_id,
            model_name=job.model_name or "",
            output_model_id=output_model_id,
            created_by=job.created_by,
        )
        _append_train_log(training_id, f"训练成功 · 模型 ID {output_model_id}")
        return {
            "status": "completed",
            "training_id": training_id,
            "output_model_id": output_model_id,
            "metrics": metrics,
        }
    except TrainingCancelled:
        logger.info("训练被用户取消 %s", training_id)
        _append_train_log(training_id, "训练已取消", level="warning")
        db2 = SessionLocal()
        try:
            j = db2.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
            if j and j.status != "cancelled":
                j.status = "cancelled"
                j.finished_time = datetime.now()
                db2.commit()
        finally:
            db2.close()
        return {"status": "cancelled", "training_id": training_id}
    except Exception as exc:
        logger.exception("训练失败 %s", training_id)
        _append_train_log(training_id, f"训练失败：{exc}", level="error")
        db2 = SessionLocal()
        try:
            j = db2.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
            if j:
                j.status = "failed"
                j.finished_time = datetime.now()
                p = dict(j.parameter_config or {})
                p["error"] = str(exc)
                j.parameter_config = p
                db2.commit()
        finally:
            db2.close()
        return {"status": "failed", "training_id": training_id,
                "error": str(exc)}
    finally:
        db.close()
def _execute_training_mock(training_id: str, job: TrainingJob,
                           ds: Optional[Dataset], params: Dict[str, Any],
                           progress_cb: Optional[Callable],
                           db: Session) -> Dict[str, Any]:
    """占位训练（force_mock=true 时使用）"""
    import time

    from utils.database.redis_db import publish_progress
    from utils.image_io import ensure_dir, sync_media_to_minio, absolute_media_path

    _append_train_log(training_id, "Mock 训练模式（测试用）")
    epochs = int(params.get("epochs", 3))
    for ep in range(1, epochs + 1):
        if _training_cancelled(training_id):
            job.status = "cancelled"
            job.finished_time = datetime.now()
            db.commit()
            _append_train_log(training_id, "训练已取消", level="warning")
            return {"status": "cancelled", "training_id": training_id}
        time.sleep(float(params.get("epoch_sleep", 0.05)))
        progress = int(100 * ep / max(epochs, 1))
        payload = {"progress": progress, "epoch": ep, "epochs": epochs, "training_id": training_id}
        publish_progress(f"training:{training_id}", payload)
        _append_train_log(training_id, f"Mock Epoch {ep}/{epochs}")
        if progress_cb:
            progress_cb(state="PROGRESS", meta=payload)

    weights_rel = os.path.join("models", training_id, "best.pt")
    weights_abs = absolute_media_path(weights_rel)
    ensure_dir(weights_abs)
    with open(weights_abs, "wb") as fp:
        fp.write(b"mock-weights")
    sync_media_to_minio(weights_rel)

    metrics = {
        "dice": float(params.get("seed_dice", 0.85)),
        "iou": float(params.get("seed_iou", 0.78)),
        "precision": float(params.get("seed_precision", 0.88)),
        "recall": float(params.get("seed_recall", 0.82)),
        "train_count": (ds.train_count if ds else None),
        "mock": True,
    }
    version_tag = params.get("version_tag") or f"v{datetime.now().strftime('%Y%m%d%H%M')}"
    output_model_id = register_model(
        db,
        model_name=job.model_name,
        version=version_tag,
        model_type=job.model_type or "yolo_seg",
        target_code=params.get("target_code") or (ds.target_code if ds else None),
        microscope_code=params.get("microscope_code") or (ds.microscope_code if ds else None),
        file_path=weights_rel,
        dataset_id=job.dataset_id,
        metrics=metrics,
        description=params.get("description") or f"mock train from {job.dataset_id}",
        created_by=job.created_by or "system",
        published=False,
        metric_entries=[],
        is_mock=True,
    )
    job.status = "completed"
    job.finished_time = datetime.now()
    job.output_model_id = output_model_id
    job.output_model_path = weights_rel
    params["final_metrics"] = metrics
    job.parameter_config = params
    db.commit()
    _append_train_log(training_id, f"Mock 训练完成 · 模型 {output_model_id}")
    from utils.notify_util import notify_training_complete
    notify_training_complete(
        db,
        training_id=training_id,
        model_name=job.model_name or "",
        output_model_id=output_model_id,
        created_by=job.created_by,
    )
    return {
        "status": "completed",
        "training_id": training_id,
        "output_model_id": output_model_id,
        "metrics": metrics,
        "mock": True,
    }
def get_training_status(db: Session, training_id: str) -> Dict[str, Any]:
    """V2：查询训练任务状态（含 Redis 进度与训练产物）"""
    job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
    if not job:
        raise BizError(ERR_TASK_FAILED, "训练任务不存在", http_status=404)
    model_published = None
    if job.output_model_id:
        pub_row = db.query(ModelVersion.published).filter(
            ModelVersion.model_id == job.output_model_id
        ).first()
        if pub_row is not None:
            model_published = bool(pub_row[0])
    return _serialize_training_job(
        job, include_detail=True, model_published=model_published)
def list_training_jobs(db: Session, *,
                       dataset_id: Optional[str] = None,
                       status: Optional[str] = None,
                       publish_status: Optional[str] = None,
                       model_type: Optional[str] = None,
                       keyword: Optional[str] = None,
                       created_by: Optional[str] = None,
                       sort_by: str = "created_at",
                       sort_order: str = "desc",
                       page: int = 1,
                       page_size: int = 20,
                       user: Optional[dict] = None) -> Dict[str, Any]:
    """分页列出训练任务（支持筛选、排序、创建人展示）

    参数：
        publish_status: awaiting_publish | unpublished | published
    """
    q = db.query(TrainingJob)
    q = apply_training_job_scope(q, db, user)
    if dataset_id:
        q = q.filter(TrainingJob.dataset_id == dataset_id)
    pub = (publish_status or "").strip().lower()
    if pub == "awaiting_publish":
        q = (
            q.filter(
                TrainingJob.status == "completed",
                TrainingJob.output_model_id.isnot(None),
            )
            .join(
                ModelVersion,
                ModelVersion.model_id == TrainingJob.output_model_id,
            )
            .filter(ModelVersion.published.is_(False))
        )
    elif pub == "unpublished":
        q = (
            q.filter(TrainingJob.output_model_id.isnot(None))
            .join(
                ModelVersion,
                ModelVersion.model_id == TrainingJob.output_model_id,
            )
            .filter(ModelVersion.published.is_(False))
        )
    elif pub == "published":
        q = (
            q.filter(TrainingJob.output_model_id.isnot(None))
            .join(
                ModelVersion,
                ModelVersion.model_id == TrainingJob.output_model_id,
            )
            .filter(ModelVersion.published.is_(True))
        )
    if status:
        q = q.filter(TrainingJob.status == status)
    if model_type:
        q = q.filter(TrainingJob.model_type == model_type)
    if created_by:
        q = q.filter(TrainingJob.created_by == created_by)
    keyword = (keyword or "").strip()
    if keyword:
        like = f"%{keyword}%"
        creator_ids = [
            r[0] for r in db.query(User.user_id).filter(or_(
                User.username.like(like),
                User.full_name.like(like),
                User.user_id.like(like),
            )).all()
        ]
        keyword_filters = [
            TrainingJob.training_id.like(like),
            TrainingJob.model_name.like(like),
            TrainingJob.dataset_id.like(like),
        ]
        if creator_ids:
            keyword_filters.append(TrainingJob.created_by.in_(creator_ids))
        q = q.filter(or_(*keyword_filters))
    sort_cols = {
        "created_at": TrainingJob.created_at,
        "model_name": TrainingJob.model_name,
        "status": TrainingJob.status,
        "started_time": TrainingJob.started_time,
        "finished_time": TrainingJob.finished_time,
    }
    sort_col = sort_cols.get((sort_by or "created_at").strip(), TrainingJob.created_at)
    if (sort_order or "desc").lower() == "asc":
        q = q.order_by(sort_col.asc(), TrainingJob.id.asc())
    else:
        q = q.order_by(sort_col.desc(), TrainingJob.id.desc())
    total = q.count()
    rows = (
        q.offset(max(0, (page - 1) * page_size))
        .limit(page_size)
        .all()
    )
    ds_ids = list({r.dataset_id for r in rows if r.dataset_id})
    ds_map: Dict[str, str] = {}
    if ds_ids:
        for did, dname in db.query(Dataset.dataset_id, Dataset.dataset_name).filter(
            Dataset.dataset_id.in_(ds_ids)
        ).all():
            ds_map[did] = dname
    user_map = _resolve_user_display_map(
        db, [r.created_by for r in rows if r.created_by])
    model_ids = [r.output_model_id for r in rows if r.output_model_id]
    pub_map: Dict[str, bool] = {}
    if model_ids:
        for mid, pub in db.query(ModelVersion.model_id, ModelVersion.published).filter(
            ModelVersion.model_id.in_(model_ids)
        ).all():
            pub_map[mid] = bool(pub)
    items = [
        _serialize_training_job(
            j, include_detail=False,
            user_map=user_map,
            dataset_name=ds_map.get(j.dataset_id),
            model_published=pub_map.get(j.output_model_id) if j.output_model_id else None,
        )
        for j in rows
    ]
    return {"total": total, "page": page, "page_size": page_size, "items": items}
def batch_delete_training_jobs(db: Session,
                               training_ids: List[str],
                               user: Optional[dict] = None) -> Dict[str, Any]:
    """批量删除训练历史记录（不删除模型、数据集、图像与标注）

    pending/running 任务不可删除，需先取消。

    参数：
        db: Session
        training_ids: 训练任务 ID 列表
        user: 当前用户（无权限的任务记入 denied）

    返回：
        affected: 删除条数
        skipped: [{training_id, reason}]
        denied: 无权删除
    """
    if not training_ids:
        return {"affected": 0, "skipped": [], "denied": []}
    ids = list({str(t).strip() for t in training_ids if t and str(t).strip()})
    skipped: List[Dict[str, str]] = []
    denied: List[str] = []
    to_delete: List[str] = []
    for tid in ids:
        job = db.query(TrainingJob).filter(TrainingJob.training_id == tid).first()
        if not job:
            continue
        if user is not None:
            try:
                ensure_user_can_access_training_job(db, user, tid)
            except BizError:
                denied.append(tid)
                continue
        if job.status in ("pending", "running"):
            skipped.append({
                "training_id": tid,
                "reason": "任务进行中，请先取消后再删除",
            })
            continue
        to_delete.append(tid)
    if to_delete:
        db.query(TrainingJob).filter(
            TrainingJob.training_id.in_(to_delete)
        ).delete(synchronize_session=False)
        db.commit()
        from utils.database.redis_db import delete_training_logs
        for tid in to_delete:
            try:
                delete_training_logs(tid)
            except Exception:
                pass
        logger.info("批量删除训练任务 affected=%d skipped=%d",
                    len(to_delete), len(skipped))
    return {"affected": len(to_delete), "skipped": skipped, "denied": denied}
def _model_eval_meta(model: ModelVersion) -> Dict[str, Any]:
    """模型评估/发布抽屉共用的基础元数据"""
    return {
        "model_id": model.model_id,
        "model_name": model.model_name,
        "version": model.version,
        "published": bool(model.published),
        "description": model.description,
        "target_code": model.target_code,
    }
def evaluate_model(db: Session, model_id: str,
                   dataset_id: Optional[str] = None,
                   run: bool = True) -> Dict[str, Any]:
    """T3 模型测试集评估（实现见 services.model_eval_service）

    参数：
        db: Session
        model_id: 模型 ID
        dataset_id: 评估数据集 ID（默认用模型注册时的 dataset_id）
        run: True 重新推理评估并写回模型卡；False 只读取最近一次评估报告
    返回：
        {metrics, per_class, sample_count, evaluated_count, eval_set, source, ...}
    """
    from services.model_eval_service import get_eval_report, run_test_evaluation
    if not run:
        return get_eval_report(db, model_id)
    return run_test_evaluation(db, model_id, dataset_id)
def backfill_training_qc_metrics(db: Session, training_id: str) -> Dict[str, Any]:
    """补全已完成训练的 training_summary 与 QC 指标（维护/历史任务回填）。

    参数：
        db: 数据库会话
        training_id: 训练任务 ID
    """
    job = db.query(TrainingJob).filter(TrainingJob.training_id == training_id).first()
    if not job:
        raise ValueError(f"训练任务不存在: {training_id}")
    if job.status != "completed":
        raise ValueError(f"仅支持已完成任务，当前状态: {job.status}")

    params = dict(job.parameter_config or {})
    model_type = str(params.get("model_type") or job.model_type or "")
    model_id = job.output_model_id or params.get("model_id")
    if not model_id:
        raise ValueError("训练任务未关联 model_id")

    model = db.query(ModelVersion).filter(ModelVersion.model_id == model_id).first()
    if not model:
        raise ValueError(f"模型不存在: {model_id}")

    dataset_id = job.dataset_id or params.get("dataset_id")
    updated: Dict[str, Any] = {"training_id": training_id, "model_id": model_id}

    if model_type.startswith("nnunetv2_"):
        from ai_workers.train_nnunet import parse_training_log_summary

        bundle_rel = job.output_model_path or model.file_path or ""
        bundle_abs = absolute_media_path(bundle_rel) if bundle_rel else ""
        summary = parse_training_log_summary(bundle_abs)
        if summary:
            params["training_summary"] = summary
            updated["training_summary"] = summary

    final_metrics = dict(params.get("final_metrics") or {})
    qc = _enrich_metrics_with_dataset_eval(db, model_id, dataset_id, final_metrics)
    summary = params.get("training_summary") or updated.get("training_summary") or {}
    if summary.get("nnunet_val_dice") is not None:
        qc.setdefault("nnunet_val_dice", summary["nnunet_val_dice"])
    if summary.get("last_val_loss") is not None:
        qc.setdefault("last_val_loss", summary["last_val_loss"])
    params["final_metrics"] = qc
    _apply_qc_metrics_to_model(db, model_id, qc)
    job.parameter_config = params
    db.commit()
    db.refresh(job)
    updated["final_metrics"] = qc
    updated["model_metrics"] = {
        "precision": model.metric_precision,
        "recall": model.metric_recall,
        "dice": model.metric_dice,
        "iou": model.metric_iou,
    }
    return updated
def publish_model(db: Session, model_id: str, published: bool = True,
                  description: Optional[str] = None,
                  operator_id: Optional[str] = None) -> Dict[str, Any]:
    """V2：一键发布模型到模块3 模型库（仅管理员/工程师可发布）。

    参数：
        db: Session
        model_id: 模型 ID
        published: True 发布 / False 下线
        description: 发布时填写的模型用途说明（至少 8 字）
        operator_id: 操作人 user_id（用于审计，可选）
    返回：
        最新状态
    """
    _ = operator_id
    model = db.query(ModelVersion).filter(ModelVersion.model_id == model_id).first()
    if not model:
        raise BizError(ERR_TASK_FAILED, "模型不存在", http_status=404)
    if published:
        desc = (description or model.description or "").strip()
        if len(desc) < 8:
            raise BizError(ERR_TASK_FAILED, "发布模型需填写至少 8 字的用途说明", http_status=400)
        model.description = desc
    model.published = bool(published)
    db.commit()
    logger.info("模型 %s 发布状态 -> %s", model_id, published)

    from services import xal_model_sync
    xal_sync = xal_model_sync.maybe_sync_on_publish(
        db, model_id, published=bool(published))
    result = {
        "model_id": model_id,
        "published": model.published,
        "description": model.description,
    }
    if xal_sync is not None:
        result["xal_sync"] = xal_sync
    return result
