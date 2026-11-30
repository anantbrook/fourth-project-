# AeroScope: Bird and drone image intelligence

AeroScope is a capstone project for analyzing aerial images of **birds** and **drones**. It includes a YOLOv8 object detector for locating both classes and a four-model whole-image classification workflow. The Streamlit app provides an image desk for inference and a project overview for dataset readiness and measured model metrics.

![AeroScope project overview](assets/aeroscope-preview.png)

## Project status

The current workspace includes the YOLO detection export, with 3,476 images and 3,400 paired label files. Seventy-six training images have no matching label and should be reviewed before further detector training. The Streamlit app ships with a YOLO detector checkpoint trained from this export and runs it on uploaded images, returning object boxes and per-class counts. Its held-out detection metrics and limitations are documented in [`models/MODEL_CARD.md`](models/MODEL_CARD.md). The separate class-folder dataset and whole-image classifier checkpoints are not in this workspace, so classifier Precision, Recall, and F1 scores are still unavailable. The app and notebook report that honestly instead of showing placeholder scores.

The supplied project brief and evaluation screenshots describe the project scope and presentation rubric. The runnable source code and actual files in this repository determine the current data counts and results.

## Quick start on Windows

Use Python 3.11 or newer. Create an environment and install the project requirements:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches the computer's CUDA setup using the [official PyTorch install selector](https://pytorch.org/get-started/locally/). The first transfer-learning run can download ImageNet weights.

### Run the classifier workflow and open Streamlit

Place the classification dataset under `datasets/classification_dataset/` using this layout:

```text
datasets/classification_dataset/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

Then run this one-click workflow from the project folder:

```powershell
.\run_all.bat
```

When the classification folders are present, it trains and evaluates all four classifiers, writes the comparison report, refreshes the shareable detection dashboard profile, and opens Streamlit. If the dataset is not present, it clearly skips training and still opens the app so the setup status is visible. Keep the command window open while using the app.

For a menu that can also open the project report, video, and speaking script, start:

```powershell
.\AeroScope_Launcher.bat
```

The launcher offers the standard four-model workflow and the optional YOLO training workflow, along with shortcuts to the explanation materials in `output/project_explanation/`.

YOLO object detection is separate from whole-image classification. The app includes `models/bird_drone_yolov8n.pt` and runs it on uploaded images by default. To retrain the detector, review the 76 unpaired training images, then run:

```powershell
python -m pip install -r requirements-yolo.txt
.\run_all.bat --with-yolo
```

That option prepares `data.yaml`, trains the detector, then proceeds to the comparison report and Streamlit. YOLO training may take a while and may download pretrained weights. The default batch run does not start detector retraining; its packaged detector remains available. See the model card for the checkpoint's training setup, held-out metrics, and license note.

## Models and evaluation

The notebook compares the four architectures supported by the project code:

| Model | Purpose |
|---|---|
| Custom CNN | Train-from-scratch baseline |
| ResNet-50 | Residual transfer-learning model |
| EfficientNet-B0 | Efficient transfer-learning model |
| MobileNetV3-Small | Lightweight transfer-learning model |

Open [`output/jupyter-notebook/bird_drone_model_comparison.ipynb`](output/jupyter-notebook/bird_drone_model_comparison.ipynb) in JupyterLab or VS Code. The notebook includes data preflight and EDA, a class-balance pie chart, real YOLO annotation-size, shape, and position summaries, training-only augmentation, class imbalance handling, model rationale, evaluation, bar and line comparisons, saved learning curves, and capstone explanation notes. It also writes [`reports/dataset_profile.json`](reports/dataset_profile.json), an aggregate-only dashboard profile with no images, filenames, or raw labels; this keeps the hosted website’s charts useful without publishing the data. When classifier folders are absent, its classifier EDA charts use the DOCX counts only as clearly labeled reference data; model scores are never fabricated. Training is opt-in in the notebook configuration cell; the batch file runs the same four model workflows when the dataset is ready.

### Run the notebook on another computer or in Google Colab

[Open the notebook in Google Colab](https://colab.research.google.com/github/anantbrook/fourth-project-/blob/main/output/jupyter-notebook/bird_drone_model_comparison.ipynb). Its setup cell searches the current folder and parent folders for this repository; if it is not there, it clones the public project source automatically. It installs only missing notebook dependencies and selects CUDA, Apple MPS, or CPU automatically.

The classification images are not stored in GitHub. Keep the folder layout below on your computer or Google Drive:

```text
classification_dataset/
├── train/{bird,drone}/
├── valid/{bird,drone}/
└── test/{bird,drone}/
```

In the notebook configuration cell, set `DATA_DIR_OVERRIDE` to the dataset folder. In Colab, set `MOUNT_GOOGLE_DRIVE = True`, mount Drive when prompted, then set the override to a path such as `Path("/content/drive/MyDrive/AeroScope/classification_dataset")`. To keep checkpoints and reports after a Colab session ends, set `RESULTS_EXPORT_DIR` to a folder on Drive. On a local computer, point those settings to folders available on that computer.

Run the notebook from the first cell down. Training is opt-in: set `RUN_TRAINING = True` only after the preflight reports all three class-folder splits are ready. In Colab, choose a GPU runtime for faster training; `DEVICE = "auto"` uses an available accelerator and falls back to CPU. Install the notebook-only dependencies locally with:

```bash
python -m pip install -r requirements-notebook.txt
```

This smaller dependency list avoids installing the Streamlit and YOLO deployment packages when you only want to run the classifier notebook.

Install notebook support in the active environment if needed:

```powershell
python -m pip install jupyterlab ipykernel
```

The evaluation reports **per-class and macro Precision, Recall, and F1-score**, accuracy, support, confusion matrices, training curves, and runtime. Macro scores weight bird and drone equally. Each model checkpoint is selected using validation macro F1; the held-out test split is reserved for final reporting. YOLO box-level detection metrics are a separate task and are not mixed with classifier scores.

After training, open the app directly with:

```powershell
python -m streamlit run aerial_ai/streamlit_app.py
```

The app opens on **Project overview**, with a chart-first dashboard. Its YOLO section shows annotation mix, label coverage, boxes by split, bounding-box area, bounding-box shape, and object-position heatmap from the current dataset scan or the committed aggregate profile. Switch to **Bird/Drone classification** for the classifier split charts; when class folders are missing, these use the clearly labeled Project Title.docx reference counts. Model comparison charts and training loss/F1 curves appear only when real run reports and histories exist. Use **Refresh project scan** after running training while the app is open. In **Image desk**, upload an image to run the bundled detector and render YOLO boxes. If a trained classifier checkpoint is present, the app also shows whole-image class probabilities.

The overview also includes the four proposed field applications from the capstone brief. Its classifier workflow card offers the comparison notebook as a direct download; after running it from the project root, refresh the scan to show the generated metrics and charts.

## Capstone explanation pack

The detailed report and narrated presentation are in [`output/project_explanation/`](output/project_explanation/): [editable DOCX report](output/project_explanation/AeroScope_Project_Explanation_Report.docx), [PDF report](output/project_explanation/AeroScope_Project_Explanation_Report.pdf), [narrated 10-minute video](output/project_explanation/AeroScope_10_Minute_Project_Explanation.mp4), [speaking script](output/project_explanation/AeroScope_10_Minute_Speaking_Script.md), and [subtitle file](output/project_explanation/AeroScope_10_Minute_Subtitles.srt). The video includes a selectable English caption track. The report and talk track distinguish the brief's reference counts from the current local YOLO scan and do not invent classifier results.

## Manual classifier commands

```powershell
python -m aerial_ai.train --data-dir datasets/classification_dataset --model custom_cnn
python -m aerial_ai.evaluate --checkpoint artifacts/custom_cnn/best.pt --data-dir datasets/classification_dataset
python compare_models.py
```

Available models are `custom_cnn`, `resnet50`, `efficientnet_b0`, and `mobilenet_v3_small`. The trainer supports `--epochs`, `--batch-size`, `--learning-rate`, `--patience`, `--image-size`, `--seed`, `--num-workers`, and `--device auto|cpu|cuda|mps` (MPS is available on supported Apple systems). Data augmentation is applied only to training images; class weights are computed from the training split.

## Dataset and YOLO notes

The root `data.yaml` uses paths relative to the repository, with class ID order `0 = Bird`, `1 = drone`. To rebuild it after changing the detection folder layout, run:

```powershell
python prepare_yolo.py --data-dir . --class-names Bird drone
python train_yolo.py --data data.yaml --epochs 50
```

The local detection folder scan differs from historical counts in the project brief; `reports/PROJECT_STATUS.md` records the measured local inventory. The dataset attribution and license information are included in `README.dataset.txt` and `README.roboflow.txt` (CC BY 4.0). Follow the dataset provider's attribution terms when redistributing data.

Raw dataset folders, temporary files, and browser review screenshots are excluded from Git. The bundled detector checkpoint, notebook, source code, app theme, documentation, and status reports are included.
