# Project Status

## Implemented

- Bird/drone image-classification data loader with training-only augmentation
- Four classifier choices: Custom CNN, ResNet-50, EfficientNet-B0, and MobileNetV3-Small
- Classifier training with class weights, early stopping, best-checkpoint saving, and training curves
- Held-out classifier evaluation with per-class Precision, Recall, F1, confusion matrix, and report files
- Single-image and folder prediction commands
- Streamlit Image Desk with the bundled YOLOv8 bird/drone detector, object boxes, and per-class counts
- Chart-first project overview with detection annotation mix, label coverage, split counts, box area, shape, and location charts
- Classifier comparison and training-history charts when real classifier reports exist
- Shareable aggregate `reports/dataset_profile.json` containing counts and binned geometry only (no images, filenames, or raw labels)
- YOLO dataset YAML builder and optional retraining command
- Model comparison report generator

## Current workspace inventory

The local project includes a YOLO detection export. The folder scan found:

| Split | Images | Label files | Paired images | Unpaired images |
|---|---:|---:|---:|---:|
| Train | 2,804 | 2,728 | 2,728 | 76 |
| Validation | 448 | 448 | 448 | 0 |
| Test | 224 | 224 | 224 | 0 |
| **Total** | **3,476** | **3,400** | **3,400** | **76** |

The paired labels contain 4,859 boxes: 3,157 Bird and 1,702 drone. The scan found no orphan label files or malformed YOLO rows. Review the 76 unpaired training images before future detector retraining. The project brief lists historical counts that differ from this local folder scan.

The checked-in `data.yaml` uses paths relative to the project root (`Train/Images`, `valid/images`, and `test/images`). Run `prepare_yolo.py --data-dir . --class-names Bird drone` after moving the project or changing the dataset paths.

## Bundled detector evaluation

The app includes `models/bird_drone_yolov8n.pt`. It was evaluated on the 224-image held-out detection test split (273 labeled objects):

| Metric | Result |
|---|---:|
| Precision | 0.478 |
| Recall | 0.570 |
| F1-score (calculated from the reported Precision and Recall) | 0.520 |
| mAP@0.5 | 0.531 |
| mAP@0.5:0.95 | 0.287 |

Per-class Precision / Recall / mAP@0.5 / mAP@0.5:0.95:

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Bird | 0.311 | 0.452 | 0.349 | 0.184 |
| drone | 0.645 | 0.688 | 0.712 | 0.390 |

This is a capstone demonstration checkpoint, not a dependable safety or surveillance system. Bird detection is especially weak, and the short CPU training run leaves room for improvement. The test figures are object-detection metrics and do not substitute for whole-image classifier scores.

## Still needed for whole-image classification

- The separate class-folder data at `datasets/classification_dataset/{train,valid,test}/{bird,drone}`
- Trained classifier checkpoints and held-out classification reports for the four model comparison
- Review of the 76 unpaired detection training images before future detector retraining
