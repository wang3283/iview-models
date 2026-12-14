# Platform back-end code that uses Ultralytics

These files are taken from the iView platform back end (internal name EMview) as deployed on
2026-12-14. They are the back-end modules that call Ultralytics, together with the modules
that prepare data for it, start it and publish its results to the model service. Paths
below are relative to the platform source root; `SOURCES.tsv` gives the SHA-256 of each
deployed and published file and the few changes made (removed server paths and host, two
example model ids).

| File | What it does |
|---|---|
| `back_emview/ai_workers/train.py` | trains YOLO26 models with Ultralytics for the platform's "train model" function (progress, resume, metrics as reported by Ultralytics) |
| `back_emview/ai_workers/dataset_yolo.py` | exports an annotated dataset snapshot to YOLO format (segmentation, detection, classification) |
| `back_emview/services/annotation_svc_training.py` | training jobs: start, approval, cancellation, execution in the task worker (dataset export, then `train.py`) and evaluation on the test split of the dataset snapshot |
| `back_emview/core/training/yolo26_catalog.py` | YOLO26 tasks, sizes, pretrained weight names and default hyper-parameters |
| `back_emview/core/training/weight_manager.py` | makes sure the Ultralytics pretrained weights are available (downloaded on first use) |
| `back_emview/ai_workers/adapters/yolo_seg.py` | runs a YOLO-seg model with Ultralytics for single-image inference in the back end |
| `back_emview/ai_workers/adapters/base.py` | base class and object structure shared by the inference adapters |
| `back_emview/ai_workers/postprocess/morphology.py` | converts masks to polygons (with holes) and computes the shape measurements |
| `back_emview/utils/device_util.py` | chooses the PyTorch / Ultralytics device (auto, CUDA, MPS, CPU) |
| `back_emview/utils/model_path_util.py` | resolves and checks model weight paths |
| `back_emview/services/xal_model_sync.py` | publishes a trained model to the model service (`configs/auto_labeling/` and a registration module; see `xal_server/`) |
| `scripts/setup_xal_server.sh` | installs or updates X-AnyLabeling-Server with the iView model configurations |
| `scripts/export_triton_onnx.py` | exports a YOLO-seg model to ONNX for a Triton inference server |

These files are published to meet the AGPL-3.0 terms of Ultralytics and X-AnyLabeling-Server
and for reading; they do not run on their own. They import other platform modules that are
not part of this release, among them `config`, the database models (`models.mysql.*`),
`utils.image_io`, `utils.log_util`, `utils.class_name_util`, `utils.errors`,
`utils.database.*`, `utils.notify_util`, `services.dataset_snapshot_service`,
`services.model_eval_service`, `services.model_metrics_service`, `services.xal_server_client`,
`tasks.ai_tasks` and the nnU-Net modules. `setup_xal_server.sh` also calls other setup
scripts of the platform that are not included; the files it installs are those in
`xal_server/`.

Comments and messages are in Chinese, and each file starts with a dated change log.
Licence: GNU AGPL-3.0, as for the rest of this repository.
