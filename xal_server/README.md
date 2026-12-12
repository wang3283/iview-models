# Model-service files (X-AnyLabeling-Server overlay)

These files are copied over a checkout of X-AnyLabeling-Server
(https://github.com/CVHub520/X-AnyLabeling-Server, AGPL-3.0; the platform runs local
version 0.0.10). Paths below are relative to the server root.

| File | Status |
|---|---|
| `app/api/predict.py` | replaces the upstream file |
| `app/models/emview_yolo26_em.py` | new |
| `app/models/emview_micro_sam.py` | new |
| `app/models/emview_sam2_variants.py` | new |
| `configs/auto_labeling/organelle7_instance.yaml` | new |
| `configs/auto_labeling/cell_wall_semantic.yaml` | new |
| `configs/auto_labeling/micro_sam_vit_b_em_organelles.yaml` | new |

The new model modules must be imported by the server's model package (the platform adds
them to the upstream model registry imports), and the model ids must be enabled in the
server's model list, as for any upstream model.

Weights: put `organelle7_yolo26m_1280.pt` and `cell_wall_yolo26m_1280.pt` (Zenodo record)
in `weights/emview/`. The `device` entries assume one CUDA GPU (`cuda:0`); change them for
CPU use.

Deployed defaults: organelle model confidence 0.25, NMS IoU 0.70, input 1280; cell-wall
model input sizes 640, 1280 and 2560 (mask union), minimum polygon area 80 px; polygon
simplification 0.001 x perimeter, at least 0.7 px.
