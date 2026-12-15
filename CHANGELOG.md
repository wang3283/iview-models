# Changelog

## Unreleased (2026-12-15)

- README: the complete platform source code is now published at
  https://github.com/wang3283/iview-platform.

## 1.2.0 (2026-12-14)

- New folder `platform_backend/`: the 13 platform back-end files that call Ultralytics or
  prepare data for it, start training and publish trained models to the model service,
  plus the model-service installation script and the ONNX export script. Server paths,
  the platform host and two example model ids were replaced; see `SOURCES.tsv`.

## 1.1.0 (2026-12-14)

- `xal_server/` now holds every file that the deployed model service adds to or changes
  in upstream X-AnyLabeling-Server (commit 754887f): 14 more files (server and model-list
  settings, configurations and registrations of other models). The API key, the platform
  host and absolute paths were removed; see `SOURCES.tsv`.
- `SOURCES.tsv`: `predict.py` entry corrected (line endings converted, content unchanged).

## 1.0.0 (2026-12-14)

- First public release; same files as 1.0.0-rc1. README and CITATION.cff now give the
  Zenodo DOI of the weights (10.5281/zenodo.25184360) and the repository URL.

## 1.0.0-rc1 (2026-12-12)

- First release candidate, prepared for the accompanying article.
- Training, threshold-search and test-split evaluation scripts of the two task models,
  with absolute data paths replaced by `IVIEW_DATA_ROOT`.
- Ultralytics `args.yaml` and `results.csv` of both training runs.
- Model cards for `organelle7_yolo26m_1280.pt` and `cell_wall_yolo26m_1280.pt`.
- Model-service files (X-AnyLabeling-Server overlay) as deployed on 2026-12-12.
