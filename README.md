# Pothole Detection in Hue City: Dataset QA and YOLO11n

Graduation project. It builds and checks a local pothole dataset, trains YOLO11n under controlled conditions, and tests how much local data matters compared with a public dataset.

## Dataset quality control

Every dataset goes through these checks before training (`data_tools/`):

| Check | Tool |
|---|---|
| Unreadable images, missing or orphan labels, malformed lines, wrong class ids, out-of-range, zero-size or duplicate boxes | `audit_dataset.py` |
| Exact duplicates (SHA-1) and near duplicates (dHash) | `audit_dataset.py`, `normalize_dataset.py` |
| Polygon labels converted to bounding boxes, consistent file names, log of every removed image | `normalize_dataset.py` |
| Similar images grouped (ResNet18 features) so a group never crosses train/val/test | `group_images.py`, `build_registry.py` |
| Test set compared with all train/val images | `leakage_check.py`, `tools/verify_test_leakage.py` |

| Source | Files in | Duplicates removed | Images kept | With potholes | Background | Boxes |
|---|---|---|---|---|---|---|
| Hue (collected locally) | 488 | 40 | 448 | 321 | 127 | 854 |
| Public (Roboflow) | 1,302 | 17 | 1,285 | 857 | 428 | 2,140 |

In the public set, 379 polygon labels were converted to boxes and 351 near-duplicate pairs were flagged and kept in the same group. The 80-image Hue test set has 0 exact and 0 near duplicates (dHash <= 4) with the other 1,653 images. See [`reports/`](reports).

## Results

Hue test set: 80 images, 128 potholes. Mean and standard deviation over 3 seeds, 250 original training images per setup.

| Training data | Precision | Recall | F1 | mAP@50 |
|---|---|---|---|---|
| Public only | 48.2 ± 7.9 | 17.2 ± 5.9 | 25.2 ± 7.6 | 20.4 ± 9.4 |
| 50% public, 50% Hue | 70.4 ± 5.2 | 51.0 ± 3.6 | 59.1 ± 3.6 | 58.4 ± 1.2 |
| Hue only | 80.4 ± 2.4 | 63.8 ± 6.7 | 71.0 ± 4.2 | **72.6 ± 2.1** |

Precision, recall and F1 use confidence 0.5 and IoU 0.5. Grouped 5-fold cross-validation gives the same ranking, with Hue-only at 62.0 ± 4.3 mAP@50.

The model in `models/` adds new field photos to the Hue data. It reaches 75.0 mAP@50 on the same test set (3-seed mean).

## Limitations

- The test set is small, so differences of 2 to 3 points should not be interpreted.
- On 21 new field photos, recall of the final setup drops to 35.6%. The model still misses many potholes.
- Wet roads and reflective puddles still cause false alarms. Adding wet-road images did not improve validation results.
- On an Intel i7-7500U CPU the full video pipeline runs at about 4 to 5 FPS, which is below real time.

## Video application

`app/` runs on images, video, webcam or a phone camera (WebRTC). It skips blurred or shaky frames, tracks potholes with BoT-SORT, logs each one once, and can place them on a map from a GPX file. `tools/mark_video_gt.py` and `tools/eval_video_events.py` score the log per pothole: recall, false alarms per minute and duplicate counts.

## Project structure

| Folder | Contents |
|---|---|
| [`data_tools/`](data_tools) | Dataset audit, cleaning, grouping, splitting and leakage checks |
| [`src/`](src) | Training, evaluation, metrics and result tables |
| [`tools/`](tools) | Labelling, video scoring, error analysis and benchmarks |
| [`app/`](app) | Detection and tracking application |
| `kaggle/` | Notebooks: 01 prepare data, 02 train, 03 evaluate, 04 field photos, 05 cross-validation, 06 wet roads |
| `configs/` | Experiment, training and cross-validation settings |
| `reports/` | Generated result tables (Vietnamese) |
| `docs/` | Labelling guide for wet roads (Vietnamese) |
| `models/` | YOLO11n weights used by the app |

## Usage

```bash
pip install -r requirements/windows.txt

# audit a YOLO dataset (folders named images/ and labels/)
python -m data_tools.audit_dataset --root path/to/dataset --name hue --out registry/audit

# inference
python -m app.main image path/to/images
python -m app.main video road.mp4 --save
```

Training runs on Kaggle with the notebooks in `kaggle/`. Set your own username in `configs/kaggle.yaml`. The app guide is in [`app/README.md`](app/README.md) (Vietnamese).

## Data and labels

- Images are not included: road photos can show people and licence plates, and web images belong to their publishers.
- The Hue images were labelled in Roboflow with one class, `pothole`.
- A small set of web images of wet roads was pre-labelled by the model and then reviewed. It was used for training only, never for validation or testing.

## Third-party code

`app/vdoninja/` is the VDO.Ninja Python SDK by Steve Seguin (MPL-2.0). Detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

## Author

**Trần Lê Trường Thịnh** ([@TLTT245](https://github.com/TLTT245)), lead developer

Co-authors of the related paper: Trần Văn Tuấn Đạt and Nguyễn Thị Hà Phương (School of Engineering and Technology, Hue University).
