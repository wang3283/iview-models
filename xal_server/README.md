# Model-service files (X-AnyLabeling-Server overlay)

These files are copied over a checkout of X-AnyLabeling-Server
(https://github.com/CVHub520/X-AnyLabeling-Server, AGPL-3.0; the platform runs local
version 0.0.10, upstream commit 754887f). Paths below are relative to the server root.

Since version 1.1.0 this folder holds every file that the deployed service adds to or
changes in that upstream commit (21 files, listed with `git status` on the server on
2026-12-14), including the configuration of models that the article does not use.

| File | Status |
|---|---|
| `app/api/predict.py` | replaces the upstream file |
| `app/models/emview_yolo26_em.py` | new |
| `app/models/emview_micro_sam.py` | new |
| `app/models/emview_sam2_variants.py` | new |
| `configs/auto_labeling/organelle7_instance.yaml` | new |
| `configs/auto_labeling/cell_wall_semantic.yaml` | new |
| `configs/auto_labeling/micro_sam_vit_b_em_organelles.yaml` | new |
| `configs/server.yaml` | replaces the upstream file (port, CORS, rate limit, queue size); API key removed, platform host replaced by a placeholder |
| `configs/models.yaml` | replaces the upstream file (list of enabled models) |
| `configs/auto_labeling/segment_anything_3.yaml` | replaces the upstream file (display name, weight paths) |
| `configs/auto_labeling/qwen3vl_grounding_transformers.yaml` | replaces the upstream file (display name) |
| `configs/auto_labeling/yolo11n_seg.yaml` | replaces the upstream file (display name) |
| `configs/auto_labeling/sam2_hiera_tiny.yaml` | new |
| `configs/auto_labeling/sam2_hiera_base_plus.yaml` | new |
| `configs/auto_labeling/plant_organelle_seg.yaml` | new (earlier plant organelle model; not enabled) |
| `configs/auto_labeling/cot-beta-1_seg.yaml` | new (model trained by another platform user; not enabled) |
| `app/models/emview_sam2_hiera_tiny.py` | new (older copy of the SAM2.1 registrations) |
| `app/models/emview_plant_organelle.py` | new (registers `plant_organelle_seg`) |
| `app/models/_emview_plant_organelle.py` | new (same content as the file above) |
| `app/models/emview_plant_organelle_seg.py` | new (registers `plant_organelle_seg`) |
| `app/models/emview_cot_beta_1_seg.py` | new (registers `cot-beta-1_seg`) |

The last files are left as deployed, including the duplicate registrations. Weights of
`plant_organelle_seg` and `cot-beta-1_seg` are not distributed; SAM 2.1, SAM 3 and
YOLO11n-seg weights come from their own projects.

The new model modules must be imported by the server's model package (the platform adds
them to the upstream model registry imports), and the model ids must be enabled in the
server's model list, as for any upstream model.

Weights: put `organelle7_yolo26m_1280.pt` and `cell_wall_yolo26m_1280.pt` (Zenodo record)
in `weights/emview/`; the other configurations expect `weights/emview/sam2/`,
`weights/emview/sam3/` and so on. Set your own `api_key` in `configs/server.yaml`. The `device` entries assume one CUDA GPU (`cuda:0`); change them for
CPU use.

Deployed defaults: organelle model confidence 0.25, NMS IoU 0.70, input 1280; cell-wall
model input sizes 640, 1280 and 2560 (mask union), minimum polygon area 80 px; polygon
simplification 0.001 x perimeter, at least 0.7 px.
