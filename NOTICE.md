# Notice: upstream projects and licences

This repository is distributed under the GNU Affero General Public License v3.0 (`LICENSE`).

## X-AnyLabeling-Server

- Project: https://github.com/CVHub520/X-AnyLabeling-Server
- Licence: AGPL-3.0. The `LICENSE` file of this repository is the licence text shipped with
  the X-AnyLabeling-Server version used by the platform (local version 0.0.10).
- Files in `xal_server/` are added to or replace files of that project:
  - `app/api/predict.py`: modified upstream file (error handling: HTTP 500 with the
    exception text instead of an empty message).
  - `app/models/emview_yolo26_em.py`: new; replaces the upstream `YOLO11Segmentation.predict`
    at import time (mask restoration without letterbox stretch, holes, one shape per
    detection) and registers `organelle7_instance` and `cell_wall_semantic`.
  - `app/models/emview_micro_sam.py`: new; registers micro-sam models.
  - `app/models/emview_sam2_variants.py`: new; registers SAM2.1 Hiera variants built on the
    upstream SAM2 wrapper, one object per prompt.
  - `configs/auto_labeling/*.yaml`: new model configurations. The weight paths were made
    relative to the server root (`weights/emview/...`); nothing else was changed.
- Each file starts with a dated change log (in Chinese) describing the modifications.

## Ultralytics

- Project: https://github.com/ultralytics/ultralytics, licence AGPL-3.0.
- Used to train both models (8.4.216) and to run them in the model service (8.4.57).
  The weight files record the Ultralytics licence string in their metadata.

## Other models used by the model service (not distributed here)

- SAM 2 / SAM 2.1 (https://github.com/facebookresearch/sam2): Apache-2.0.
- micro-sam (https://github.com/computational-cell-analytics/micro-sam): MIT; its
  `vit_b_em_organelles` weights are downloaded by micro-sam itself.

The licences of these third-party models apply to their weights; check them before
redistribution.
