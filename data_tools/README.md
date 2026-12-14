# Dataset tools

Checks, cleans and splits YOLO datasets before training. Run each tool from the repository root, for example `python -m data_tools.audit_dataset --help`.

| File | Purpose |
|---|---|
| `audit_dataset.py` | Audit one dataset: bad images, bad labels, duplicates, box statistics |
| `normalize_dataset.py` | Merge and rename sources, remove duplicates, convert polygons to boxes, log removals |
| `group_images.py` | Group visually similar images (ResNet18 features) |
| `build_registry.py` | Build the image registry and the group-based train/val/test split |
| `leakage_check.py` | Compare a test set with the registry and exclude matching images |
| `make_experiment_data.py` | Build one YOLO dataset per data mix in `configs/experiments.yaml` |
| `make_folds.py` | Create grouped folds for cross-validation |
| `make_cv_data.py` | Build the cross-validation datasets |
| `augment.py` | Offline augmentation, for training images only, after the split |
| `common.py` | Shared helpers: dataset scan, label parsing, image hashing, CSV and JSON |
