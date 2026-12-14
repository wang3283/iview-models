# Notice: upstream projects and licences

This repository is distributed under the GNU Affero General Public License v3.0 (`LICENSE`).

## X-AnyLabeling-Server

- Project: https://github.com/CVHub520/X-AnyLabeling-Server
- Licence: AGPL-3.0. The `LICENSE` file of this repository is the licence text shipped with
  the X-AnyLabeling-Server version used by the platform (local version 0.0.10).
- Files in `xal_server/` are added to or replace files of that project:
  - `app/api/predict.py`: modified upstream file (error handling: HTTP 500 with the
    exception text instead of an empty message). Line endings converted to LF.
  - `app/models/emview_yolo26_em.py`: new; replaces the upstream `YOLO11Segmentation.predict`
    at import time (mask restoration without letterbox stretch, holes, one shape per
    detection) and registers `organelle7_instance` and `cell_wall_semantic`.
  - `app/models/emview_micro_sam.py`: new; registers micro-sam models.
  - `app/models/emview_sam2_variants.py`: new; registers SAM2.1 Hiera variants built on the
    upstream SAM2 wrapper, one object per prompt.
  - `configs/auto_labeling/*.yaml`: new or modified model configurations. Absolute paths
    were made relative to the server root (`weights/emview/...`), and one display name
    that described another user's project was shortened to the model id; nothing else was
    changed.
  - `configs/server.yaml`, `configs/models.yaml`: modified upstream files. The API key
    was removed and the platform host replaced by `YOUR-PLATFORM-HOST`.
  - `app/models/emview_plant_organelle*.py`, `_emview_plant_organelle.py`,
    `emview_cot_beta_1_seg.py`, `emview_sam2_hiera_tiny.py`: new; register further
    YOLO-seg and SAM2.1 model ids on upstream classes. Unchanged.
  - `SOURCES.tsv` lists every file with the SHA-256 of the deployed copy and of the
    published copy.
- Each file starts with a dated change log (in Chinese) describing the modifications.

## Ultralytics

- Project: https://github.com/ultralytics/ultralytics, licence AGPL-3.0.
- Used to train both models (8.4.216) and to run them in the model service (8.4.57).
- Imported by the platform back-end modules in `platform_backend/` (training of YOLO26
  models in the platform, single-image inference, pretrained-weight download). These
  modules are released under AGPL-3.0; the rest of the platform is not part of this
  repository.
  The weight files record the Ultralytics licence string in their metadata.

## Other models used by the model service (not distributed here)

- SAM 2 / SAM 2.1 (https://github.com/facebookresearch/sam2): Apache-2.0.
- micro-sam (https://github.com/computational-cell-analytics/micro-sam): MIT; its
  `vit_b_em_organelles` weights are downloaded by micro-sam itself.
- SAM 3 (https://github.com/facebookresearch/sam3), Qwen3-VL
  (https://github.com/QwenLM/Qwen3-VL) and YOLO11n-seg (Ultralytics): configured in
  the service; see their own licences.

The licences of these third-party models apply to their weights; check them before
redistribution.
