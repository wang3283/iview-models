# iview-models

Training scripts, training records, model cards and the model-service code for the two
task models of the iView electron-microscopy platform (Huazhong Agricultural University),
and the platform back-end code that uses Ultralytics.
Accompanying manuscript: Yuan J, He L, Wang X, Cao J, Gao P, Ma Y, Zhang Y. *iView: A Web
Platform for Calibrated Measurement, Segmentation and Replicate-Level Statistics in Plant
Electron Microscopy*.

| Model | Task | Card |
|---|---|---|
| `organelle7_yolo26m_1280.pt` | YOLO26m-seg instance segmentation, 7 organelle classes (TEM) | [model_cards/MODEL_CARD_organelle7.md](model_cards/MODEL_CARD_organelle7.md) |
| `cell_wall_yolo26m_1280.pt` | YOLO26m-sem semantic segmentation of cell walls (TEM) | [model_cards/MODEL_CARD_cell_wall.md](model_cards/MODEL_CARD_cell_wall.md) |

The weight files are **not** in this repository. They are archived on Zenodo:
https://doi.org/10.5281/zenodo.25184360 (check them with `SHA256SUMS` there).

The source code of the whole iView platform (web interface, server, database schema and model
service) is published separately at https://github.com/wang3283/iview-platform.

## Contents

```
LICENSE                 GNU AGPL-3.0, full text
NOTICE.md               upstream projects and licences
SOURCES.tsv             every published file, its original, both SHA-256 values and the change made
model_cards/            one card per weight file
training/               dataset building, training, threshold search and test-split evaluation scripts
runs/<model>/           Ultralytics args.yaml (all training arguments) and results.csv (per-epoch metrics)
xal_server/             the files of the model service (an X-AnyLabeling-Server deployment) that iView adds or modifies
platform_backend/       platform back-end modules that train and run YOLO models with Ultralytics
```

## Training scripts

The scripts are the ones that produced the two weight files. The only change is that the
absolute data paths of the training machine were replaced by the environment variable
`IVIEW_DATA_ROOT` (default: current directory). Hyper-parameters, seeds and logic are
unchanged; see `training/README.md` for the order in which they were run.

```bash
export IVIEW_DATA_ROOT=/path/to/your/data
python training/train_seg.py      # organelle model
python training/train_sem.py      # cell-wall model
```

Training images and annotations are not distributed; the model cards give the image and
instance counts, classes and species.

## Model service files

`xal_server/` contains the iView-specific files of the model service, which is a
deployment of [X-AnyLabeling-Server](https://github.com/CVHub520/X-AnyLabeling-Server)
(AGPL-3.0, local base version 0.0.10). Copy them over a checkout of that project, put the
weights in `weights/emview/`, and start the server as described upstream. See
`xal_server/README.md`. The model ids are `organelle7_instance`, `cell_wall_semantic` and
`micro_sam_vit_b_em_organelles`; SAM2.1 point/box prompting is registered by
`emview_sam2_variants.py`. Since 1.1.0 the folder also holds every other file that the
deployed service adds or changes (server settings without the API key, the list of
enabled models, configurations of other models); see `xal_server/README.md`. "EMview" in
file and class names is the platform's internal
development name.

Platform deployment: Python 3.10, PyTorch 2.5.1, Ultralytics 8.4.57 (inference),
sam2 1.1.0, micro_sam 1.8.2. Training: Python 3.13, Ultralytics 8.4.216.

## Platform back-end code

`platform_backend/` holds the back-end modules of the platform that call Ultralytics (the
"train model" function, single-image YOLO inference, pretrained-weight handling), the
modules that prepare data for them and publish trained models to the model service, and
the model-service installation script. They import other platform modules that are not
released, so they do not run on their own; see `platform_backend/README.md`.

## Licence

GNU Affero General Public License v3.0 (see `LICENSE`). The model-service files are
modifications of / additions to X-AnyLabeling-Server (AGPL-3.0); training and inference,
including the platform back-end code in `platform_backend/`, use Ultralytics (AGPL-3.0). See `NOTICE.md`.

## Citation

See `CITATION.cff`.
