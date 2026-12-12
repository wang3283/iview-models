# Model card: organelle7_yolo26m_1280 (YOLO26m-seg, 7 organelle classes)

| | |
|---|---|
| File | `organelle7_yolo26m_1280.pt` |
| Task | Instance segmentation of organelles in transmission electron micrographs (TEM) of plant and fungal cells |
| Architecture | Ultralytics YOLO26m-seg, started from the public pretrained YOLO26m-seg weights |
| Input size | 1280 px (long side, letterbox) |
| Classes (id: name) | 0 chloroplast, 1 mitochondria, 2 nucleus, 3 starch_granule, 4 thylakoid (grana stacks), 5 endoplasmic_reticulum, 6 plastoglobule |
| Framework | Ultralytics 8.4.216, PyTorch, Python 3.13 |
| Weights saved | 2026-11-24 |
| Licence | AGPL-3.0 (trained with Ultralytics, which is AGPL-3.0) |
| Version | 1.0.0 |

## Checksums

| | SHA-256 |
|---|---|
| Published file (this release) | `78e2d1fb692cf3e120a752b2f143f0ad5aaf711a160569892b07a19d9bbe68b2` |
| Original training output, as deployed on the platform | `c93adb32ff8beced74ad79071dd8d70641cc6d324d2a51546c7a35634d4b5b4a` |

The published file differs from the original only in the pickled training metadata: the
absolute paths of the training machine stored in `train_args` (dataset and start-weight
paths) were replaced by `${IVIEW_DATA_ROOT}/...`. All 904 model tensors and every other
archive entry are byte-identical, and predictions of the two files on test inputs are
identical.

## Training data

TEM images with polygon annotations, exported from the iView platform on 2026-11-23 and
split at random by image into training, validation and test parts. Training images and
annotations are not distributed.

| | Training | Validation | Test (internal) | Total |
|---|---|---|---|---|
| Described images | 653 | 80 | 81 | 814 |
| of which negatives (no target object) | 15 | 0 | 1 | 16 |
| Images actually used | 802 | 101 | 103 | 1006 |

The 192 images that were used but are not described come from an unrelated project; they
are not described further.

The split was made by image, not by sample, so neighbouring fields of the same sample can
occur in both the training and the validation or internal test part. Validation and
internal-test figures are therefore optimistic; the evaluation below uses a separate set.

Instances per class in the described images:

| Class | Training | Validation | Test (internal) | Total |
|---|---|---|---|---|
| chloroplast | 4144 | 790 | 352 | 5286 |
| starch_granule | 3235 | 598 | 256 | 4089 |
| plastoglobule | 1906 | 132 | 173 | 2211 |
| thylakoid (grana) | 1565 | 96 | 249 | 1910 |
| mitochondria | 918 | 118 | 152 | 1188 |
| nucleus | 771 | 96 | 44 | 911 |
| endoplasmic_reticulum | 415 | 29 | 73 | 517 |

Species of the 814 described images: pumpkin 136, oilseed rape 135, tobacco 103, fungal
hyphae 42, rice 39, *Arabidopsis* 29, lettuce 21, citrus 19, maize 11, species not
recorded 279.

## Training procedure

Scripts: `training/build_dataset.py`, `training/rebulid_dataset.py`, `training/train_seg.py`;
full argument list in `runs/organelle7_yolo26m_1280/args.yaml`, per-epoch log in
`runs/organelle7_yolo26m_1280/results.csv`.

- Up to 200 epochs, early-stopping patience 50; all 200 epochs ran. The saved weights are
  from epoch 157, the best epoch by the Ultralytics fitness on the validation part
  (weighted box and mask mAP).
- Batch 8 on two GPUs (2 x RTX PRO 6000 Blackwell), about 1.3 h.
- Optimizer selected automatically by Ultralytics, lr0 0.01, 3 warm-up epochs.
- Augmentation: rotation +/-180 deg, vertical and horizontal flips (p 0.5 each), scale 0.5,
  translation 0.1, brightness (HSV value) 0.2, no hue or saturation change, mosaic 0.5
  switched off for the last 20 epochs.
- `max_det` 500, `overlap_mask` False, `mask_ratio` 2, mixed precision, seed 0,
  deterministic mode.
- Best validation mask mAP50 during training: 0.726. This is a training-time validation
  figure; the test results below are the reference.

## Evaluation (independent test set of 33 images)

- **Images:** 33 TEM images that were not used for training or validation: wheat 15,
  poplar 13, potato 3, species not recorded 2. Wheat, poplar and potato do not occur among
  the training images with a recorded species; the 279 training images without a recorded
  species cannot be checked. Three further images of the same collection were left out:
  one SEM image, one image annotated with a different class scheme, and one image without
  annotated objects.
- **Reference:** 1225 objects, made by an annotator who corrected and completed the
  model's own predictions (including SAM2-assisted drawing). Because the reference started
  from model output, the figures may be biased in the model's favour, especially for
  object boundaries.
  Of the 1225 objects, 1087 belong to the seven classes of this model, 113 are cell walls
  (see the cell-wall model card) and 25 belong to classes that neither model predicts.
- **Prediction:** the platform's model service as deployed (`xal_server/`), confidence
  >= 0.25, NMS IoU 0.70, input 1280, one shape per detection (largest connected component
  with its holes). 1023 detections on the 33 images.
- **Object level:** within each class, one-to-one matching at mask IoU >= 0.5; precision,
  recall, F1 and the mean IoU of the matched pairs.
- **Pixel level:** per image and class the union mask; Dice and IoU over all images pooled.

| Class | Reference objects | Predicted objects | Matched (TP) | Precision | Recall | F1 | Mean IoU of matches | Pixel Dice | Pixel IoU |
|---|---|---|---|---|---|---|---|---|---|
| chloroplast | 191 | 172 | 155 | 0.901 | 0.812 | 0.854 | 0.867 | 0.935 | 0.877 |
| mitochondria | 515 | 609 | 406 | 0.667 | 0.788 | 0.722 | 0.835 | 0.681 | 0.517 |
| nucleus | 40 | 23 | 20 | 0.870 | 0.500 | 0.635 | 0.929 | 0.663 | 0.496 |
| starch_granule | 128 | 20 | 19 | 0.950 | 0.148 | 0.257 | 0.903 | 0.711 | 0.552 |
| thylakoid | 118 | 95 | 81 | 0.853 | 0.686 | 0.761 | 0.755 | 0.731 | 0.576 |
| endoplasmic_reticulum | 72 | 81 | 20 | 0.247 | 0.278 | 0.261 | 0.736 | 0.330 | 0.197 |
| plastoglobule | 23 | 23 | 16 | 0.696 | 0.696 | 0.696 | 0.714 | 0.601 | 0.430 |

## Known weaknesses

- **Starch granules:** very low recall (0.148). Most granules in the test images are missed
  although they are the second most frequent class in training; the detections that are
  made are almost always correct.
- **Endoplasmic reticulum:** low precision and recall (F1 0.261). ER is thin, often
  fragmented and the least frequent training class.
- **Nucleus:** half of the reference nuclei are missed (recall 0.50).
- **Mitochondria:** about one detection in three is a false positive (precision 0.667).
- The test set is small (33 images, three named species) and its reference was derived
  from model output (see above).
- Trained on TEM images of plant and fungal cells only. Not evaluated on SEM, serial-block-face
  or FIB-SEM data, on animal cells, or on other staining and imaging protocols.
- Predictions should be reviewed and corrected by a person before quantitative use.

## Intended use

Pre-annotation of organelles in plant and fungal TEM images for human correction, as used
in the iView platform (instance-segmentation model service). Not intended for unattended
quantitative analysis or for diagnostic use.

## How to load

```python
from ultralytics import YOLO
model = YOLO("organelle7_yolo26m_1280.pt")
result = model("image.png", imgsz=1280, conf=0.25, iou=0.70)[0]
```

The platform's post-processing (mask restoration without letterbox stretch, holes,
largest component per detection, polygon simplification) is in
`xal_server/app/models/emview_yolo26_em.py`.
