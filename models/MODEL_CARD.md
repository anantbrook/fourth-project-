# AeroScope Bird / Drone Detector

## Summary

`bird_drone_yolov8n.pt` is the bundled YOLOv8n object detector used by the AeroScope Streamlit Image Desk. It predicts bounding boxes for two labels: `Bird` and `drone`. Uploading an image runs this model automatically and displays the annotated image, object counts, and average detection confidence.

This checkpoint performs **object detection**. It does not provide the whole-image classification scores from the four classifier models described in the project notebook.

## Training and artifact

- Base architecture: YOLOv8n, initialized from the Ultralytics `yolov8n.pt` pretrained weights
- Fine-tuning data: this project’s YOLO-format bird/drone export; 2,728 paired training images, 448 validation images, and 224 held-out test images
- Training image size: 320 px
- Training duration: a short CPU run; six initial subset epochs and one completed full-training-set epoch were used to select the saved checkpoint
- Classes: `0 = Bird`, `1 = drone`
- File: `bird_drone_yolov8n.pt` (about 6.5 MB)
- Runtime: Ultralytics 8.4.223; the Streamlit app uses the detector’s default inference confidence threshold

There are 76 additional training images without matching labels. They were not paired with object annotations; review them before future training.

## Held-out test results

Ultralytics test evaluation covered 224 images and 273 labeled objects:

| Metric | Result |
|---|---:|
| Precision | 0.478 |
| Recall | 0.570 |
| F1-score (calculated from the reported Precision and Recall) | 0.520 |
| mAP@0.5 | 0.531 |
| mAP@0.5:0.95 | 0.287 |

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Bird | 0.311 | 0.452 | 0.349 | 0.184 |
| drone | 0.645 | 0.688 | 0.712 | 0.390 |

Bird performance is limited. Expect missed or incorrect detections, especially for small, blurry, distant, or partially hidden birds. These results are for a capstone demonstration and are not evidence for safety-critical use.

## Intended use and limits

Use the checkpoint to demonstrate object detection on aerial bird/drone imagery and to inspect example model predictions. Do not use it as the only input to safety, security, wildlife, or flight decisions. The test set comes from this project’s dataset and may not represent images from other cameras, locations, weather, or operating conditions.

## Data and license notes

The dataset attribution supplied with the project identifies the source data as CC BY 4.0; retain the attribution in `README.dataset.txt` and `README.roboflow.txt` when redistributing the dataset.

The checkpoint was built with Ultralytics YOLOv8. Ultralytics identifies its code and models as AGPL-3.0 by default unless an Enterprise license applies. Review the current [Ultralytics license terms](https://www.ultralytics.com/license) before redistributing or deploying this checkpoint. This model card does not assign an additional license to the rest of the AeroScope project.
