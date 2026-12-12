# Training scripts

All paths are relative to `IVIEW_DATA_ROOT` (environment variable, default: the current
directory). Apart from that replacement the scripts are unchanged; the header of each
file names the original and its SHA-256 (also listed in `../SOURCES.tsv`). Comments and
messages are in Chinese, as in the originals.

Order used for the released models:

1. `annotations_count.py`: counts images and instances per class and split in the
   exported annotation files (`<root>/20261123/annotations`).
2. `build_dataset.py`: merges synonymous class names, keeps classes with at least 100
   images and more than 800 instances, adds negative images (target 10 % of each split;
   only candidates confirmed in the review CSV are used, so the actual number is lower),
   and writes a YOLO segmentation data set. The train/validation/test assignment is taken
   from the `split` field of each exported annotation file. Run with `--mode prepare`
   first, review the negative-candidate CSV, then `--mode build`.
3. `rebulid_dataset.py`: splits the merged eight-class data set into the cell-wall
   semantic data set (`20261123_cell_wall_semantic`) and the seven-class instance data
   set (`20261123_organelle7_instance`).
4. `train_seg.py`: organelle model (YOLO26m-seg, 1280 px, 200 epochs, two GPUs).
5. `train_sem.py`: cell-wall model (YOLO26m-sem, 1280 px, 200 epochs, AdamW, one GPU).
6. `get_best_conf.py`: per-class confidence search on the validation split (not used by
   the platform, which uses one threshold of 0.25).
7. `predict_seg.py`, `predict_sem.py`: evaluation on the internal test split.

The figures in the model cards come from a separate, independent test set of 33 images,
not from step 7.

Seeds: negative-image selection 42 (`RANDOM_SEED` in `build_dataset.py`); training seed 0
(organelle model, Ultralytics default) and 42 (cell-wall model).
