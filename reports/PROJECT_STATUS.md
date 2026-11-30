# Project Status

## Implemented

- Binary bird/drone classification data loader with train-only augmentation
- Custom CNN, ResNet50, EfficientNet-B0, and MobileNetV3-Small model options
- Training with class weights, early stopping, best-checkpoint saving, and training curves
- Held-out evaluation with per-class precision/recall/F1, confusion matrix, and report files
- Single-image and folder prediction command
- Streamlit image desk with optional YOLO box rendering
- Chart-first project overview with annotation mix, label coverage, class-by-split, bounding-box size, shape, and location charts; classifier metric charts and training history curves appear after measured model runs
- Shareable aggregate `reports/dataset_profile.json` for the hosted dashboard, containing counts and binned geometry only (no images, filenames, or raw labels)
- YOLO dataset YAML builder and optional training command
- Model comparison report generator

## Current workspace inventory

The root contains the YOLO detection export. The current folder scan found:

| Split | Images | Label files | Paired images | Unpaired images |
|---|---:|---:|---:|---:|
| Train | 2,804 | 2,728 | 2,728 | 76 |
| Validation | 448 | 448 | 448 | 0 |
| Test | 224 | 224 | 224 | 0 |
| **Total** | **3,476** | **3,400** | **3,400** | **76** |

The paired labels contain 4,859 boxes: 3,157 Bird and 1,702 drone. The scan found no orphan label files and no malformed YOLO rows. Review the 76 unpaired training images before detector training. The historical project brief lists different split sizes, so use the current folder scan for this local export.

The checked-in `data.yaml` uses paths relative to the project root (`Train/Images`, `valid/images`, and `test/images`). Rerun `prepare_yolo.py --data-dir . --class-names Bird drone` after moving the project or changing the dataset paths.

## Still needed

- The separate classifier data in `datasets/classification_dataset/{train,valid,test}/{bird,drone}`
- Trained classifier checkpoints and held-out evaluation reports
- Optional YOLO training after reviewing unpaired images
- A trained classifier or detector if image-level predictions are required in the app
