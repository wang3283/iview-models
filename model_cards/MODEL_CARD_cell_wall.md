# Model card: cell_wall_yolo26m_1280 (YOLO26m-sem, cell wall)

| | |
|---|---|
| File | `cell_wall_yolo26m_1280.pt` |
| Task | Semantic segmentation of plant cell walls in transmission electron micrographs (TEM) |
| Architecture | Ultralytics YOLO26m-sem, started from the public pretrained YOLO26m-sem weights |
| Input size | 1280 px for training; the platform runs inference at 640, 1280 and 2560 px and takes the union of the masks (see below) |
| Classes (id: name) | 0 background, 1 cell_wall |
| Framework | Ultralytics 8.4.216, PyTorch, Python 3.13 |
| Weights saved | 2026-11-24 |
| Licence | AGPL-3.0 (trained with Ultralytics, which is AGPL-3.0) |
| Version | 1.0.0 |

## Checksums

| | SHA-256 |
|---|---|
| Published file (this release) | `8b78a2cf6e5fd8770c7b6191c6c23fc38bb8345492528ca08fbd8b5721a5e702` |
| Original training output, as deployed on the platform | `af84abb5e79b606205cbd3d5766dfc5d1ca7459d5ebed27972ed74581c7bbdcd` |

The published file differs from the original only in the pickled training metadata: the
absolute path of the training machine stored in `train_args` (dataset path) was replaced
by `${IVIEW_DATA_ROOT}/...`. All 424 model tensors and every other archive entry are
byte-identical, and predictions of the two files on test inputs are identical.

## Training data

A subset of the same TEM collection as the organelle model (exported from the iView
platform on 2026-11-23, polygon annotations rasterized to cell-wall masks), split at random
by image. Training images and annotations are not distributed.

| | Training | Validation | Test (internal) | Total |
|---|---|---|---|---|
| Described images | 275 | 19 | 37 | 331 |
| Images actually used | 291 | 20 | 39 | 350 |

The 19 images that were used but are not described come from the unrelated project
mentioned in the organelle model card; they are not described further. Per-species
counts were not compiled separately for this subset.

The split was made by image, not by sample, so neighbouring fields of the same sample can
occur in both the training and the validation or internal test part. Validation and
internal-test figures are therefore optimistic; the evaluation below uses a separate set.

## Training procedure

Scripts: `training/rebulid_dataset.py` (builds the semantic data set from the merged
annotation set), `training/train_sem.py`; full argument list in
`runs/cell_wall_yolo26m_1280/args.yaml`, per-epoch log in
`runs/cell_wall_yolo26m_1280/results.csv`.

- Up to 200 epochs, early-stopping patience 50; training stopped at epoch 169. The saved
  weights are from epoch 119, the best validation mIoU (0.872).
- Batch 2 on one GPU (RTX PRO 6000 Blackwell), about 0.8 h.
- AdamW, lr0 0.001, final lr factor 0.01, cosine schedule, 3 warm-up epochs, weight decay
  0.0005, nominal batch 64.
- Augmentation chosen to keep the continuous wall structure: rotation +/-30 deg,
  translation 0.05, scale 0.2, no shear or perspective, vertical and horizontal flips
  (p 0.5 each), brightness (HSV value) 0.2; mosaic, mixup and copy-paste off.
- Mixed precision, seed 42, deterministic mode.

## Evaluation (independent test set of 33 images)

- **Images:** the same 33 TEM images as for the organelle model (wheat 15, poplar 13,
  potato 3, species not recorded 2), not used for training or validation.
- **Reference:** 113 cell-wall objects drawn by an annotator who corrected and completed the
  model's predictions; filled into masks with holes subtracted. Because the reference
  started from model output, the figures may be biased in the model's favour.
- **Scoring per image, not per object:** the walls in one image form a connected network
  whose division into objects is arbitrary. Pixel precision, recall, Dice and IoU are
  pooled over all images; centre-line Dice (clDice) is computed per image.
- **Wall thickness:** twice the distance from the reference centre line to the background,
  median per image, relative to image width. Four wheat images have walls of 89-131 per
  mille of the image width; the other 29 are at most 31 per mille, with no images in
  between. The two groups are reported separately.

Platform re-check with the deployed setting (union of 640, 1280 and 2560 px, holes kept):

| Group | Images | Precision | Recall | Dice | IoU | Images with Dice < 0.5 |
|---|---|---|---|---|---|---|
| All | 33 | 0.845 | 0.397 | 0.540 | 0.370 | 8 |
| Normal wall thickness | 29 | 0.849 | 0.644 | 0.733 | 0.578 | 5 |
| Thick walls (4 wheat images) | 4 | 0.836 | 0.198 | 0.320 | 0.190 | 3 |

Median per-image Dice 0.760 and median per-image clDice 0.826 (all 33 images). Inference
took about 2-4 s per image; the output contained 52 holes. The group rows were computed
from the per-image records of the same platform re-check.

For comparison, a single input size of 1280 px (the platform's earlier setting) gave
pooled precision 0.88, recall 0.25, Dice 0.39 on all 33 images; Dice 0.66 on the 29
normal images and 0.08 on the 4 thick-walled images.

**Caveat:** the three-size union was chosen on these same 33 images, so the union figures
are not a fully independent estimate; they should be confirmed on further images.

## Known weaknesses

- **Low recall:** what the model marks as wall is nearly always wall (median centre-line
  precision 0.99 at 1280 px), but many walls are missed.
- **Thick-walled wheat cell walls** are largely missed: the model draws only thin strips
  along both edges of the wall and not the wall body.
- **Sensitive to input size:** whether a wall is recognised depends on how thick it
  appears at the inference size. No single size suits all images; at 1280 px alone two of
  the 33 images received no output at all. The three-size union reduces but does not remove
  this (still 8 images with Dice < 0.5); more training data are needed.
- Small test set (33 images, three named species); reference derived from model output.
- Trained on plant TEM images only; not evaluated on SEM, volume EM, or other organisms.
- Predictions should be reviewed and corrected by a person before quantitative use.

## Intended use

Pre-annotation of cell walls in plant TEM images for human correction, as used in the iView
platform (semantic-segmentation model service). Not intended for unattended quantitative
analysis.

## How to load

```python
from ultralytics import YOLO
model = YOLO("cell_wall_yolo26m_1280.pt")
masks = [model("image.png", imgsz=s)[0] for s in (640, 1280, 2560)]
```

The platform's multi-size union and polygon conversion are in
`xal_server/app/models/emview_yolo26_em.py` (`CellWallSemanticSeg`).
