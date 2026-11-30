"""Build the AeroScope explanation report and narrated 10-minute project video."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import wave
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TMP = ROOT / "tmp" / "project-explainer"
SLIDE_DIR = TMP / "slides"
CHART_DIR = TMP / "charts"
AUDIO_DIR = TMP / "audio"
APP_PREVIEW = ROOT / "assets" / "aeroscope-preview.png"
WIDTH, HEIGHT = 1920, 1080
INK = "#17382F"
GREEN = "#53896A"
GOLD = "#D3A04F"
MIST = "#F3F7F2"
PAPER = "#FFFFFF"
MUTED = "#61756D"
LINE = "#DCE8DE"
FONT_REG = Path(r"C:\Windows\Fonts\segoeui.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\segoeuib.ttf")

CLASS_SPLITS = {
    "Train": {"Bird": 1414, "Drone": 1248},
    "Validation": {"Bird": 217, "Drone": 225},
    "Test": {"Bird": 121, "Drone": 94},
}
DETECTION_SPLITS = {"Train": 2804, "Validation": 448, "Test": 224}
BOX_COUNTS = {"Bird": 3157, "Drone": 1702}


REPORT_SECTIONS = [
    ("1. Executive summary", [
        ("p", "AeroScope is a computer vision capstone project for aerial images. Its main task is to classify an image as Bird or Drone. A second, optional task uses YOLOv8 to find objects and draw boxes around them. A Streamlit app gives the user an image desk and a project overview, while a Jupyter notebook explains the data, trains four classifiers, compares their evaluation reports, and prepares charts."),
        ("callout", "Project status: the repository contains the local YOLO detection export, but it does not contain the separate Bird/Drone class-folder dataset or trained classifier checkpoints. Therefore, there are no measured classifier Precision, Recall, F1-score, accuracy, or winning model to report yet."),
        ("p", "This report separates reference counts written in the supplied Project Title.docx from the files scanned in the current project folder. It describes implemented code separately from optional work that still needs data or weights."),
        ("table", ["Area", "What exists now"], [
            ["Classification", "Four model workflows and evaluation code; dataset and checkpoints still needed."],
            ["Detection", "YOLO-format data, YAML preparation, optional training and inference workflow."],
            ["Interface", "Streamlit image desk, project scan, dataset charts, and places for measured results."],
            ["Reproducibility", "Notebook, modular Python package, documentation, and run_all.bat workflow."],
        ]),
    ]),
    ("2. Problem, objective, and scope", [
        ("p", "Birds and drones can both appear as small moving objects in aerial or surveillance images. A wrong label can waste an operator's time or cause a missed safety concern. AeroScope tests a clear first step: use a computer vision model to classify an image as Bird or Drone, show a confidence score, and optionally use object detection to show where objects appear."),
        ("h2", "Project objectives"),
        ("bullet", "Inspect image folders, split sizes, class balance, labels, and sample images before training."),
        ("bullet", "Prepare classification images at 224 by 224 pixels and apply training-only image variation."),
        ("bullet", "Compare a custom CNN with three transfer-learning models using the same task and data splits."),
        ("bullet", "Report per-class and macro Precision, Recall, and F1-score, plus accuracy, confusion matrices, and training time."),
        ("bullet", "Provide an interactive Streamlit experience and a repeatable batch workflow."),
        ("h2", "Two related but different tasks"),
        ("table", ["Task", "Question answered", "Typical output"], [
            ["Image classification", "What is the main class in this image?", "Bird or Drone, with a confidence value."],
            ["Object detection", "Where are the objects, and what are they?", "One or more labeled boxes with confidence values."],
        ]),
        ("p", "Classifier scores and YOLO box metrics describe different tasks. They should be reported in separate tables and should not be compared as if they were the same score."),
    ]),
    ("3. Business use cases", [
        ("table", ["Use case", "How the project could help"], [
            ["Wildlife protection", "Flag bird activity near wind farms or airports for a person to review."],
            ["Security and defense", "Help identify a possible drone in restricted airspace so an operator can check it."],
            ["Airport bird-strike prevention", "Support monitoring of bird activity near runway zones."],
            ["Environmental research", "Help organize aerial images used to study bird populations."],
        ]),
        ("p", "These are proposed applications, not proven deployments. A real safety system needs field testing, alert thresholds, human review, and careful measurement of missed detections and false alarms."),
    ]),
    ("4. Data and exploratory analysis", [
        ("p", "The supplied Project Title.docx gives these classification split counts. They are historical reference counts from the project brief; the corresponding class folders are not present in this repository."),
        ("table", ["Split", "Bird images", "Drone images", "Total"], [
            ["Train", "1,414", "1,248", "2,662"],
            ["Validation", "217", "225", "442"],
            ["Test", "121", "94", "215"],
            ["Total", "1,752", "1,567", "3,319"],
        ]),
        ("figure", "classifier_reference.png", "Figure 1. Classification split profile from Project Title.docx. These are reference counts, not a scan of local classifier folders."),
        ("p", "The current local folder scan finds a different dataset: the YOLO detection export. It has 2,804 training images, 448 validation images, and 224 test images, for 3,476 images total. There are 3,400 paired label files. Seventy-six training images do not have a matching label. The paired labels contain 4,859 boxes: 3,157 Bird and 1,702 Drone. The local scan found no orphan label files and no malformed YOLO rows."),
        ("figure", "detection_inventory.png", "Figure 2. Current local YOLO detection inventory. Image counts are not box counts; the pie shows labeled objects."),
        ("callout", "The DOCX mentions 3,319 images with detection splits of 2,662, 442, and 215. The present local detector export has 3,476 images. These numbers describe different versions or folders; this report keeps the historical brief and current local scan separate."),
        ("h2", "What EDA should check"),
        ("bullet", "Confirm each split has both classes and count images per class."),
        ("bullet", "View example images and check image size, color, blur, and label quality."),
        ("bullet", "Compare class balance and split sizes before interpreting model scores."),
        ("bullet", "For YOLO data, check image-label pairs, class IDs, and normalized box values."),
    ]),
    ("5. Image preparation and augmentation", [
        ("p", "The classifier loader reads RGB images from train, valid or val, and test folders. Each image is resized to 224 by 224 pixels. It converts pixel values to tensors and normalizes channels using the ImageNet mean and standard deviation expected by the transfer-learning models."),
        ("table", ["Step", "Implemented behavior"], [
            ["Resize", "224 by 224 pixels by default."],
            ["Training variation", "Random horizontal flip, rotation up to 12 degrees, and small brightness, contrast, and saturation changes."],
            ["Validation and test", "Resize and normalize only; no random augmentation."],
            ["Class balance", "Training class weights are passed to the loss function."],
        ]),
        ("p", "The project brief also suggests zoom, crop, and additional brightness changes. The current training code implements flips, rotation, and color jitter; it does not currently implement random crop or zoom. This distinction is useful during a live evaluation because the report should describe the code that actually runs."),
        ("p", "For raw images, the convolution layers learn visual features such as edges, shapes, and textures. The current project does not create a separate hand-built feature table. Explainability such as Grad-CAM is a possible future addition, not a current result."),
    ]),
    ("6. Models and reasons for comparing them", [
        ("table", ["Model", "Role in the comparison", "Simple explanation"], [
            ["Custom CNN", "Baseline trained from project data.", "A small stack of convolution, batch-normalization, pooling, and dropout layers learns its own filters."],
            ["ResNet-50", "Transfer-learning candidate.", "Starts from a widely used image model and replaces its final layer for two classes."],
            ["EfficientNet-B0", "Efficient transfer-learning candidate.", "A compact image architecture designed to balance model size and accuracy."],
            ["MobileNetV3-Small", "Lightweight transfer-learning candidate.", "A smaller architecture to consider when speed or limited hardware matters."],
        ]),
        ("p", "The custom CNN is the baseline because it shows what a model trained from scratch can do. The other three use ImageNet weights by default and replace the final classifier layer. This transfer-learning setup starts with general image patterns and adapts them to birds and drones. The comparison is fair only when each model uses the same splits, input size, and evaluation rules."),
        ("callout", "Four models are implemented. No fifth model is required to explain the current project, and no architecture can be called the winner until the classification data is added and the evaluations finish."),
    ]),
    ("7. Training plan and overfitting controls", [
        ("table", ["Setting", "Current default"], [
            ["Maximum epochs", "20"], ["Batch size", "32"], ["Optimizer", "AdamW"],
            ["Learning rate", "0.001"], ["Weight decay", "0.0001"],
            ["Early stopping patience", "5 validation checks"], ["Random seed", "42"],
            ["Device", "Automatic choice of CPU or CUDA when available"],
        ]),
        ("p", "During each epoch, the trainer learns from the training split and checks the validation split. Class weights give the less common training class more influence in the loss. A learning-rate scheduler reduces the learning rate when validation macro F1 stops improving. The best checkpoint is saved when validation macro F1 improves. Training stops after five checks without improvement or after the epoch limit."),
        ("p", "The test split is held aside until final evaluation. It should not be used to choose model settings. This helps prevent the team from quietly tuning a model to the answers it will later report."),
        ("p", "The default run uses a fixed setup rather than a broad hyperparameter search. A future study could compare a small, documented set of image sizes, learning rates, and augmentation settings using validation results only."),
    ]),
    ("8. Evaluation metrics in plain language", [
        ("table", ["Metric", "Formula", "Question it answers"], [
            ["Precision", "TP / (TP + FP)", "When the model says Drone, how often is that label correct?"],
            ["Recall", "TP / (TP + FN)", "Of the true drones, how many did the model find?"],
            ["F1-score", "2 x Precision x Recall / (Precision + Recall)", "How well are precision and recall balanced?"],
            ["Accuracy", "Correct predictions / all predictions", "What share of all predictions is correct?"],
        ]),
        ("p", "TP means true positive, FP means false positive, and FN means false negative for the class being measured. A confusion matrix shows actual labels on one side and predicted labels on the other. It makes it easier to see whether birds are being called drones, drones are being missed, or both."),
        ("p", "The report includes Precision, Recall, and F1 for each class and macro averages. A macro average gives Bird and Drone equal weight. That is useful when a class imbalance could make a single overall accuracy score look reassuring while one class performs poorly. The project also records accuracy, loss, sample count, inference time, and training time."),
        ("callout", "Model selection uses validation macro F1. The held-out test report is final evidence after selection. No metric value is reported here because no local classifier evaluation file exists."),
    ]),
    ("9. Comparing models and selecting a final model", [
        ("p", "The notebook and comparison script are designed to compare validation macro F1, test macro F1, macro Precision and Recall, accuracy, test sample count, training time, and inference time. The validation-to-test F1 gap can signal that a model does not generalize as well as its validation score suggested."),
        ("p", "The final candidate should have strong validation macro F1 and balanced per-class results. The team should also consider inference speed, model size, and the hardware available for the Streamlit demonstration. A high score on only one split is not enough."),
        ("p", "A formal statistical comparison has not been run because there are no paired test predictions from trained models. After training, a paired bootstrap interval or McNemar test could help judge whether two models differ beyond random variation. These are future analysis steps, not completed experiments."),
        ("callout", "Current result: model ranking is pending. The notebook and app leave scores blank until real reports are produced."),
    ]),
    ("10. Optional YOLOv8 object detection", [
        ("p", "The optional detector answers a different question from the classifier. Instead of choosing one label for a whole image, it predicts a class and a bounding box for each object it finds. YOLO text labels use a class ID followed by normalized center coordinates, width, and height."),
        ("p", "The project includes a data.yaml builder, an optional YOLO training script, and app support for drawing predicted boxes when detector weights are available. The current local export has 3,476 images and 3,400 matching labels. There are 4,859 boxes in the paired labels: 3,157 Bird and 1,702 Drone."),
        ("p", "The 76 training images without labels should be reviewed before training. They may be empty scenes, missed annotations, or files that need correction. The detector has not been trained in this workspace, so there are no measured mAP, precision, recall, or detection examples to present as results."),
    ]),
    ("11. Streamlit website and user experience", [
        ("p", "The app is called AeroScope. It uses a calm green-and-cream visual theme, short labels, bordered cards, and a responsive layout. The Image desk is intended for uploading an image and showing the classifier prediction and confidence when a trained checkpoint exists. If YOLO weights exist, the same image can also show detection boxes."),
        ("p", "The Project overview scans the current folder for dataset files, checkpoints, reports, and training histories. Its Dataset Signals control switches between YOLO charts and Bird/Drone classification charts. When local classifier folders are missing, the class pie and split line chart are clearly marked as reference counts from Project Title.docx. Model metric charts appear only after measured reports exist."),
        ("figure", "aeroscope-preview.png", "Figure 3. Current AeroScope Streamlit project overview. The interface marks classifier data and evaluation as pending until those files are available."),
        ("p", "This is a local project app, not a live surveillance service. It helps demonstrate the project workflow and inspect results. A human should review predictions before any real operational decision."),
    ]),
    ("12. Reproducibility and how to run the project", [
        ("p", "The classifier data should use this folder layout. The loader accepts valid, val, or validation as the validation folder name."),
        ("code", "datasets/classification_dataset/\n  train/bird/ and train/drone/\n  valid/bird/ and valid/drone/\n  test/bird/ and test/drone/"),
        ("number", "Install the packages from requirements.txt in a Python environment."),
        ("number", "Add the Bird/Drone class folders to datasets/classification_dataset."),
        ("number", "Run .\\run_all.bat from the project root. It trains and evaluates the four classifier models, builds a comparison report, and starts Streamlit."),
        ("number", "For optional detector training, first review the 76 unpaired images, install requirements-yolo.txt, then run .\\run_all.bat --with-yolo."),
        ("number", "Open the app, use Image desk for an image, and use Refresh project scan after new reports are written."),
        ("p", "The project also includes manual module commands and an editable notebook. Training is intentionally skipped when classifier folders are absent. This avoids accidentally presenting example metrics as if they came from a trained model."),
    ]),
    ("13. Limitations and honest current status", [
        ("bullet", "The local Bird/Drone classification folders are missing, so the four classifiers have not been measured in this workspace."),
        ("bullet", "There are no trained classifier checkpoints or held-out evaluation reports."),
        ("bullet", "The optional YOLO model has not been trained; only data and labels have been inspected."),
        ("bullet", "Seventy-six local detector training images have no paired label and need review."),
        ("bullet", "No feature-importance or Grad-CAM explanation is implemented yet."),
        ("bullet", "No formal statistical significance test or hyperparameter search has been completed."),
        ("p", "These limits do not prevent explaining the system design and workflow, but they do limit claims about model quality. In a live evaluation, state what is implemented, what is measured, and what still needs a dataset or a trained checkpoint."),
    ]),
    ("14. Next steps", [
        ("number", "Add the correct classification dataset and confirm the class counts, split boundaries, and image-label quality."),
        ("number", "Run the four models with the same splits, save their histories, and inspect validation curves for overfitting."),
        ("number", "Compare macro Precision, Recall, and F1 by class; select a candidate using validation macro F1."),
        ("number", "Evaluate the selected candidate once on the held-out test split, then review the confusion matrix and inference speed."),
        ("number", "Review the 76 unpaired YOLO images, train the optional detector if useful, and report its detection metrics separately."),
        ("number", "Refresh the app scan, capture a real demonstration, and consider Grad-CAM or paired statistical analysis as a documented extension."),
    ]),
    ("15. Capstone presentation and rubric map", [
        ("table", ["Evaluation slot", "Time", "Suggested content"], [
            ["Self introduction", "3 minutes", "Name, project name, and one-line domain description."],
            ["Problem and project explanation", "12 minutes", "Problem, data, workflow, models, metrics, app, limits, and next steps."],
            ["Technology mock questions", "10 minutes", "One or two questions from each technology."],
            ["Feedback", "5 minutes", "Listen, note changes, and thank the panel."],
            ["Total", "30 minutes", "The requested video covers the project explanation in about 10 minutes."],
        ]),
        ("table", ["Rubric item", "Marks", "Evidence to show"], [
            ["Code quality and data transformations", "10", "Modular loader, train-only augmentation, normalized inputs, documented split handling."],
            ["Documentation", "10", "README, notebook, this explanation report, and clear status notes."],
            ["Code reusability / modular programming / DAX standard", "10", "Python code is split into modules; DAX does not apply to this Python project."],
            ["Presentation", "10", "Simple explanation, clear charts, live app, and honest results."],
            ["Task accomplishment", "10", "Show completed code and clearly list the data-dependent work still pending."],
            ["Five mock questions", "10", "Prepare direct answers about CNNs, transfer learning, metrics, YOLO, and Streamlit."],
        ]),
    ]),
    ("16. Short mock interview answers", [
        ("h2", "Why use macro F1?"),
        ("p", "It gives Bird and Drone equal influence. This makes it harder for a strong score on the larger class to hide weak results on the other class."),
        ("h2", "Why keep a test split?"),
        ("p", "The validation split helps choose the model. The test split is kept aside for a final check on data the model did not use for selection."),
        ("h2", "Why compare transfer learning with a custom CNN?"),
        ("p", "The custom CNN is a baseline trained from scratch. Transfer learning starts with general visual patterns learned from a larger image collection."),
        ("h2", "What is the difference between classification and detection?"),
        ("p", "Classification assigns a label to the image. Detection also estimates where each object is by drawing a box."),
        ("h2", "Which model is best?"),
        ("p", "There is no measured winner yet. After adding the class-folder data, I will select a candidate from validation macro F1 and confirm it on the test split."),
    ]),
    ("17. Glossary and source notes", [
        ("table", ["Term", "Plain meaning"], [
            ["CNN", "A neural network that learns useful patterns from image pixels."],
            ["Transfer learning", "Starting with a model trained on many images and adapting its final layer to this task."],
            ["Epoch", "One pass through the training data."],
            ["Overfitting", "When a model learns training examples too closely and performs worse on new images."],
            ["Checkpoint", "A saved copy of model weights that can be loaded later."],
            ["YOLO", "A family of models that predicts object classes and boxes in an image."],
            ["Macro average", "The mean of per-class scores, giving each class equal weight."],
        ]),
        ("p", "Source materials reviewed: Project Title.docx; Capstone Explanation Guideline.pdf; the supplied live-evaluation and workflow screenshots; the repository README and project status; the notebook; the training, data, model, metric, evaluation, comparison, and Streamlit source files; and the current local dataset folder scan."),
        ("p", "The project repository is https://github.com/anantbrook/fourth-project-. Counts and implementation details in this report reflect the workspace review on 30 November 2026."),
    ]),
]


SLIDES = [
    {
        "title": "Can a model tell birds from drones?", "kicker": "AERIAL IMAGE INTELLIGENCE", "visual": "cover",
        "bullets": ["A simple computer vision capstone", "Classify aerial images", "Optional object detection with YOLOv8"],
        "narration": "Hello. My project is AeroScope, an aerial image intelligence project. It asks one practical question: does an aerial image show a bird or a drone? These objects can look similar, but people may need to respond differently. The main task is image classification. An optional YOLO task finds objects and draws boxes. I will explain the problem, data, four models, evaluation, Streamlit app, and next steps. I will also separate current workspace findings from counts listed only in the project brief.",
    },
    {
        "title": "Why this problem matters", "kicker": "THE PROBLEM", "visual": "cases",
        "bullets": ["Similar shapes can lead to a wrong response", "People need a quick signal to review", "The model supports a person; it does not replace one"],
        "narration": "Bird and drone images can be hard to tell apart when an object is small, blurry, or seen from above. A wrong label can waste review time or hide a safety concern. A drone may enter restricted airspace. A bird near an airport or wind farm may need attention. Researchers may want to count birds from aerial images. AeroScope explores a tool that sorts images and helps a person review them. It is a capstone prototype, not a live safety system. A person must check its output before an operational decision.",
    },
    {
        "title": "One project, two different tasks", "kicker": "SCOPE", "visual": "two_tasks",
        "bullets": ["Classification labels the whole image", "Detection labels objects and draws boxes", "Their scores are reported separately"],
        "narration": "The first task is image classification. It receives one image and gives one answer, Bird or Drone, with a confidence value. Object detection finds one or more objects, gives each a class, and draws an estimated box around it. These tasks answer different questions and use different score systems. The main project compares image classifiers. YOLO detection is optional and adds a visual feature after training. We report classifier and detector results separately so the comparison stays clear.",
    },
    {
        "title": "What data do we have?", "kicker": "DATA REVIEW", "visual": "data",
        "bullets": ["Classifier counts in the DOCX are references", "Local YOLO scan: 3,476 images", "76 training images need label review"],
        "narration": "There are two data stories, so I keep them separate. The project document lists 2,662 training, 442 validation, and 215 test images for classification. These add to 3,319, but those class folders are not in the current workspace. They are reference counts, not a local scan. The local folder contains a YOLO export with 3,476 images and 3,400 paired label files. Those labels contain 4,859 boxes: 3,157 Bird and 1,702 Drone. Seventy-six training images have no label file and need review before detector training.",
    },
    {
        "title": "Prepare images carefully", "kicker": "PREPROCESSING", "visual": "prep",
        "bullets": ["Resize to 224 by 224", "Normalize channels for the image models", "Change training images slightly; keep validation and test stable"],
        "narration": "Before training, each color image is resized to 224 by 224 pixels. The loader turns pixel values into tensors and normalizes the color channels for the models. Only training images receive random changes. The current code can flip an image, rotate it by up to 12 degrees, and make small brightness, contrast, and color changes. Validation and test images stay unchanged. The brief also suggests cropping and zooming, but the code does not use those yet. I describe the code that runs, not only the plan.",
    },
    {
        "title": "Compare four models", "kicker": "MODEL LINEUP", "visual": "models",
        "bullets": ["Custom CNN: baseline", "ResNet-50: transfer learning", "EfficientNet-B0: efficient transfer learning", "MobileNetV3-Small: lightweight option"],
        "narration": "The project compares four models. A custom convolutional neural network, or CNN, is the baseline. It learns image patterns from project data. ResNet-50, EfficientNet-B0, and MobileNetV3-Small use transfer learning. They start with general image knowledge, then adapt their final layer to predict Bird or Drone. The smaller MobileNet model is useful when speed or limited hardware matters. All four use the same classes and splits. There is no measured winner until real evaluations are available.",
    },
    {
        "title": "Train with a fair process", "kicker": "TRAINING", "visual": "training",
        "bullets": ["Train on the training split", "Use validation macro F1 to save the best checkpoint", "Keep test images for the final check"],
        "narration": "Training uses three data splits for three roles. The training split teaches the model. Validation helps choose when to stop and which checkpoint to save. Test is held aside for the final check. Current defaults allow 20 epochs, use 32 images per batch, and use the AdamW optimizer. Class weights help with uneven class sizes. A learning rate scheduler slows learning when validation macro F one stops improving. Training also stops after five checks without improvement. These steps save time and help reduce overfitting.",
    },
    {
        "title": "What do Precision, Recall, and F1 mean?", "kicker": "EVALUATION", "visual": "metrics",
        "bullets": ["Precision: when a label is predicted, how often is it right?", "Recall: how many true examples were found?", "F1: a balance of Precision and Recall"],
        "narration": "Precision, Recall, and F one answer different questions. Precision asks: when the model predicts Drone, how often is it right? Recall asks: of all real drones, how many did the model find? F one balances Precision and Recall. We calculate each score for Bird and Drone, then calculate a macro average. Macro gives both classes equal weight. This matters when one class has more images. Accuracy is reported too, but it can hide weak results on the smaller class. A confusion matrix shows which classes were mixed up.",
    },
    {
        "title": "Choose the model without peeking", "kicker": "MODEL COMPARISON", "visual": "comparison",
        "bullets": ["Choose a candidate using validation macro F1", "Report the held-out test results once", "Compare speed and class balance too"],
        "narration": "The notebook and comparison script bring the results together. They report per-class and macro Precision, Recall, and F one, accuracy, training time, inference time, and confusion matrices. A model candidate is chosen using validation macro F one, not the test score. The test split is saved for the final check. We should also ask if both classes perform well and if the model is fast enough for the app. There are no model reports yet because classifier data is missing. The ranking is pending, not guessed.",
    },
    {
        "title": "Optional: locate objects with YOLO", "kicker": "OBJECT DETECTION", "visual": "yolo",
        "bullets": ["YOLO predicts a class and a box", "The current data is prepared in YOLO format", "Training and detection scores are still pending"],
        "narration": "The optional YOLO feature shows where an object appears. It predicts a class and a rectangle, called a bounding box, around each object. Label files store the class ID and box position as normalized numbers. The project has a data configuration builder, an optional training script, and app support for drawing predicted boxes. But trained YOLO weights are not in this workspace. The 76 images without labels need review first. Detector scores must be reported separately from classifier scores because they measure different tasks.",
    },
    {
        "title": "AeroScope: the Streamlit website", "kicker": "USER EXPERIENCE", "visual": "app",
        "bullets": ["Image desk for a single image", "Project overview for data and model files", "Dataset view switches between YOLO and classifier charts"],
        "narration": "The website is built with Streamlit and is called AeroScope. In Image desk, a person can upload an image and view its Bird or Drone prediction when a trained checkpoint is ready. YOLO boxes can appear when detector weights are available. Project overview scans the folder and shows data and evaluation status. Its Dataset Signals control switches between YOLO charts and Bird and Drone classifier charts. If classifier folders are missing, the charts say that counts come from the project document. Model scores appear only when real evaluation reports exist.",
    },
    {
        "title": "Run the project with one batch file", "kicker": "REPRODUCIBILITY", "visual": "workflow",
        "bullets": ["Add the class-folder dataset", "Run run_all.bat", "Train, evaluate, compare, then open Streamlit"],
        "narration": "To run the classifier workflow, place Bird and Drone folders under train, validation, and test. Then run the batch file called run all dot bat. It trains the four classifiers, evaluates each on the test split, creates a comparison report, and starts Streamlit. If the data is missing, it skips training and still opens the app. Optional YOLO training uses an extra flag, after reviewing the unpaired images. The Jupyter notebook gives a step-by-step view of the analysis.",
    },
    {
        "title": "What is complete, and what is pending?", "kicker": "HONEST PROJECT STATUS", "visual": "status",
        "bullets": ["Code, notebook, report flow, and app are ready", "Classifier data and model metrics are not in this workspace", "YOLO label pairing needs a final review"],
        "narration": "It is important to be clear about the current status. The model code, training workflow, evaluation, notebook, app, and data scan are prepared. But the classifier folders and trained checkpoints are not here. There are no measured classifier scores or final model to show. YOLO data is present, but 76 training images have no labels and detector weights are missing. These are next steps, not hidden results. Clear status makes the presentation trustworthy and shows the panel what evidence is available.",
    },
    {
        "title": "Next steps and closing", "kicker": "FROM PROTOTYPE TO EVIDENCE", "visual": "closing",
        "bullets": ["Add and verify classification data", "Train and compare all four models", "Review detector labels and run the optional workflow", "Refresh the app with measured results"],
        "narration": "The next steps are simple. Add the classification data and verify its counts and labels. Train all four models on the same splits. Choose a candidate using validation macro F one, then report its test results and confusion matrix. Review the 76 unpaired YOLO images before detector training. Finally, refresh AeroScope to show real charts and predictions. The goal is to help people review images for wildlife, airport safety, and airspace security. AeroScope is a useful start. The next step is adding the data that lets us measure how well it works. Thank you.",
    },
]


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_BOLD if bold else FONT_REG
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def wrap_pixels(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines() or [""]:
        words = paragraph.split()
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and draw.textlength(candidate, font=font) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    return lines


def draw_wrapped(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
                 font: ImageFont.FreeTypeFont, fill: str, width: int,
                 line_gap: int = 12) -> int:
    x, y = xy
    line_height = font.getbbox("Ag")[3] - font.getbbox("Ag")[1]
    for line in wrap_pixels(draw, text, font, width):
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height + line_gap
    return y


def rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str,
            outline: str | None = None, radius: int = 28, width: int = 2) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def add_pie(draw: ImageDraw.ImageDraw, center: tuple[int, int], radius: int,
            values: list[int], colors: list[str]) -> None:
    total = sum(values)
    angle = -90.0
    for value, color in zip(values, colors):
        end = angle + 360.0 * value / total
        draw.pieslice((center[0] - radius, center[1] - radius,
                       center[0] + radius, center[1] + radius),
                      start=angle, end=end, fill=color, outline=PAPER, width=5)
        angle = end


def make_report_charts() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    font_title = get_font(34, True)
    font_label = get_font(24)
    font_small = get_font(20)

    chart = Image.new("RGB", (1500, 650), PAPER)
    d = ImageDraw.Draw(chart)
    d.text((50, 34), "CLASSIFICATION SPLITS - DOCUMENT REFERENCE", font=font_title, fill=INK)
    add_pie(d, (280, 330), 155, [1414, 1248], [GREEN, GOLD])
    d.text((173, 310), "2,662", font=get_font(32, True), fill=INK)
    d.text((146, 354), "train images", font=font_small, fill=MUTED)
    d.ellipse((92, 530, 116, 554), fill=GREEN)
    d.text((127, 526), "Bird 1,414", font=font_label, fill=INK)
    d.ellipse((325, 530, 349, 554), fill=GOLD)
    d.text((360, 526), "Drone 1,248", font=font_label, fill=INK)

    plot_x, plot_y, plot_w, plot_h = 670, 155, 745, 350
    max_y = 1500
    for tick in [0, 500, 1000, 1500]:
        y = plot_y + plot_h - round(plot_h * tick / max_y)
        d.line((plot_x, y, plot_x + plot_w, y), fill=LINE, width=2)
        d.text((plot_x - 64, y - 15), f"{tick:,}", font=font_small, fill=MUTED)
    xs = [plot_x + 60, plot_x + plot_w // 2, plot_x + plot_w - 60]
    split_names = list(CLASS_SPLITS)
    for x, name in zip(xs, split_names):
        d.text((x - 50, plot_y + plot_h + 18), name, font=font_small, fill=INK)
    for label, color in [("Bird", GREEN), ("Drone", GOLD)]:
        points = []
        for x, split in zip(xs, split_names):
            value = CLASS_SPLITS[split][label]
            y = plot_y + plot_h - round(plot_h * value / max_y)
            points.append((x, y))
        d.line(points, fill=color, width=6)
        for x, y in points:
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color)
    d.ellipse((835, 575, 859, 599), fill=GREEN)
    d.text((870, 570), "Bird", font=font_label, fill=INK)
    d.ellipse((1000, 575, 1024, 599), fill=GOLD)
    d.text((1035, 570), "Drone", font=font_label, fill=INK)
    d.text((50, 610), "Source: Project Title.docx. Reference only; local classifier folders are unavailable.",
           font=font_small, fill=MUTED)
    chart.save(CHART_DIR / "classifier_reference.png")

    chart = Image.new("RGB", (1500, 650), PAPER)
    d = ImageDraw.Draw(chart)
    d.text((50, 34), "LOCAL YOLO DETECTION DATASET", font=font_title, fill=INK)
    add_pie(d, (280, 330), 155, [3157, 1702], [GREEN, GOLD])
    d.text((171, 310), "4,859", font=get_font(32, True), fill=INK)
    d.text((185, 354), "labeled boxes", font=font_small, fill=MUTED)
    d.ellipse((92, 530, 116, 554), fill=GREEN)
    d.text((127, 526), "Bird 3,157", font=font_label, fill=INK)
    d.ellipse((325, 530, 349, 554), fill=GOLD)
    d.text((360, 526), "Drone 1,702", font=font_label, fill=INK)
    plot_x, plot_y, plot_w, plot_h = 670, 155, 745, 350
    max_y = 3000
    for tick in [0, 1000, 2000, 3000]:
        y = plot_y + plot_h - round(plot_h * tick / max_y)
        d.line((plot_x, y, plot_x + plot_w, y), fill=LINE, width=2)
        d.text((plot_x - 75, y - 15), f"{tick:,}", font=font_small, fill=MUTED)
    bar_w = 130
    xs = [plot_x + 100, plot_x + 365, plot_x + 630]
    for x, (name, value) in zip(xs, DETECTION_SPLITS.items()):
        bar_h = round(plot_h * value / max_y)
        d.rounded_rectangle((x, plot_y + plot_h - bar_h, x + bar_w, plot_y + plot_h),
                            radius=14, fill=GREEN)
        d.text((x + 20, plot_y + plot_h - bar_h - 38), f"{value:,}", font=font_label, fill=INK)
        d.text((x + 4, plot_y + plot_h + 18), name, font=font_small, fill=INK)
    d.text((50, 610), "3,476 image files; 3,400 paired labels. 76 training images have no matching label.",
           font=font_small, fill=MUTED)
    chart.save(CHART_DIR / "detection_inventory.png")


def slide_background() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), MIST)
    draw = ImageDraw.Draw(image)
    top = (248, 250, 247)
    bottom = (235, 244, 235)
    for y in range(HEIGHT):
        t = y / (HEIGHT - 1)
        c = tuple(round(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line((0, y, WIDTH, y), fill=c)
    draw.ellipse((1570, -300, 2100, 230), fill="#E7F2D9")
    draw.ellipse((1640, -230, 2025, 155), outline="#D2E4C5", width=3)
    return image


def add_rounded_image(canvas: Image.Image, source: Path, box: tuple[int, int, int, int],
                      radius: int = 24, crop: bool = True) -> None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    source_img = Image.open(source).convert("RGB")
    if crop:
        ratio = max(w / source_img.width, h / source_img.height)
        source_img = source_img.resize((round(source_img.width * ratio), round(source_img.height * ratio)),
                                       Image.Resampling.LANCZOS)
        left = (source_img.width - w) // 2
        top = (source_img.height - h) // 2
        source_img = source_img.crop((left, top, left + w, top + h))
    else:
        source_img.thumbnail((w, h), Image.Resampling.LANCZOS)
        x1 += (w - source_img.width) // 2
        y1 += (h - source_img.height) // 2
        w, h = source_img.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    canvas.paste(source_img, (x1, y1), mask)


def draw_chart_card(draw: ImageDraw.ImageDraw, img_path: Path,
                    box: tuple[int, int, int, int]) -> None:
    x1, y1, x2, y2 = box
    rounded(draw, box, PAPER, outline=LINE, radius=28, width=2)
    chart = Image.open(img_path).convert("RGB")
    chart.thumbnail((x2 - x1 - 40, y2 - y1 - 45), Image.Resampling.LANCZOS)
    x = x1 + (x2 - x1 - chart.width) // 2
    y = y1 + (y2 - y1 - chart.height) // 2
    canvas = draw._image
    canvas.paste(chart, (x, y))


def draw_card_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int],
                   title: str, body: str, color: str = GREEN) -> None:
    x1, y1, x2, y2 = box
    rounded(draw, box, PAPER, outline=LINE, radius=24, width=2)
    draw.rounded_rectangle((x1 + 24, y1 + 25, x1 + 38, y2 - 25), radius=7, fill=color)
    draw.text((x1 + 64, y1 + 28), title, font=get_font(30, True), fill=INK)
    draw_wrapped(draw, (x1 + 64, y1 + 76), body, get_font(23), MUTED, x2 - x1 - 92, 10)


def draw_visual(canvas: Image.Image, slide: dict) -> None:
    draw = ImageDraw.Draw(canvas)
    visual = slide["visual"]
    right = (965, 300, 1835, 900)
    rounded(draw, right, PAPER, outline=LINE, radius=34, width=2)

    if visual == "cover":
        add_rounded_image(canvas, APP_PREVIEW, (945, 280, 1850, 850), 30, crop=True)
        draw = ImageDraw.Draw(canvas)
        draw.text((100, 315), "BIRD OR\nDRONE?", font=get_font(90, True), fill=INK, spacing=10)
        draw_wrapped(draw, (105, 550), "A clear, honest look at an aerial image classification project.",
                     get_font(34), MUTED, 700, 15)
        for x, label, col in [(105, "IMAGE CLASSIFICATION", GREEN), (440, "OPTIONAL YOLO", GOLD)]:
            rounded(draw, (x, 715, x + 300, 775), "#FFFFFF", outline=LINE, radius=25)
            draw.text((x + 22, 733), label, font=get_font(19, True), fill=col)
        return

    if visual == "cases":
        cards = [
            ((1010, 345, 1385, 565), "Wildlife", "Check bird activity near wind farms."),
            ((1410, 345, 1785, 565), "Airport safety", "Review bird activity near runways."),
            ((1010, 620, 1385, 840), "Airspace", "Flag possible drones for a human check."),
            ((1410, 620, 1785, 840), "Research", "Organize aerial footage for bird studies."),
        ]
        for i, (box, title, body) in enumerate(cards):
            draw_card_text(draw, box, title, body, GREEN if i % 2 == 0 else GOLD)
        return

    if visual == "two_tasks":
        draw.text((1030, 350), "CLASSIFICATION", font=get_font(23, True), fill=GREEN)
        draw.text((1440, 350), "OBJECT DETECTION", font=get_font(23, True), fill=GOLD)
        rounded(draw, (1025, 420, 1370, 735), "#F7FAF6", outline=LINE, radius=26)
        draw.ellipse((1110, 465, 1285, 640), fill="#EAF2E8", outline=GREEN, width=4)
        draw.text((1148, 520), "IMAGE", font=get_font(28, True), fill=INK)
        draw.text((1110, 665), "Bird or Drone", font=get_font(25, True), fill=INK)
        rounded(draw, (1420, 420, 1780, 735), "#F7FAF6", outline=LINE, radius=26)
        draw.rectangle((1500, 485, 1695, 640), outline=GOLD, width=7)
        draw.ellipse((1550, 520, 1645, 610), fill="#EAF2E8", outline=GREEN, width=4)
        draw.text((1514, 665), "Class + location box", font=get_font(23, True), fill=INK)
        draw.line((1385, 570, 1410, 570), fill=MUTED, width=5)
        draw.polygon([(1410, 570), (1396, 560), (1396, 580)], fill=MUTED)
        draw.text((1060, 800), "Different tasks need separate scores.", font=get_font(23), fill=MUTED)
        return

    if visual == "data":
        draw_chart_card(draw, CHART_DIR / "classifier_reference.png", right)
        return

    if visual == "prep":
        draw.text((1030, 350), "A CONSISTENT INPUT", font=get_font(23, True), fill=GREEN)
        rounded(draw, (1025, 420, 1330, 730), "#F7FAF6", outline=LINE, radius=28)
        draw.rectangle((1080, 475, 1275, 670), fill="#E6F0E5", outline=GREEN, width=4)
        draw.ellipse((1112, 510, 1215, 615), fill=GREEN)
        draw.text((1085, 682), "224 x 224 pixels", font=get_font(23, True), fill=INK)
        draw.text((1390, 435), "TRAINING ONLY", font=get_font(22, True), fill=GOLD)
        for y, label in [(500, "Flip"), (565, "Rotate up to 12 degrees"), (630, "Small color changes")]:
            rounded(draw, (1385, y, 1765, y + 48), "#F7FAF6", outline=LINE, radius=20)
            draw.text((1410, y + 9), label, font=get_font(22), fill=INK)
        draw.text((1390, 750), "Validation and test stay stable.", font=get_font(22), fill=MUTED)
        return

    if visual == "models":
        cards = [
            ((1015, 350, 1400, 555), "Custom CNN", "Baseline trained from scratch", GREEN),
            ((1420, 350, 1805, 555), "ResNet-50", "Transfer learning", GOLD),
            ((1015, 610, 1400, 815), "EfficientNet-B0", "Efficient transfer model", GOLD),
            ((1420, 610, 1805, 815), "MobileNetV3-Small", "Lightweight option", GREEN),
        ]
        for box, title, body, color in cards:
            draw_card_text(draw, box, title, body, color)
        return

    if visual == "training":
        steps = [("1", "Train", "Learn patterns"), ("2", "Validate", "Choose best checkpoint"), ("3", "Test", "Final check")]
        xs = [1030, 1300, 1570]
        for idx, ((num, title, body), x) in enumerate(zip(steps, xs)):
            rounded(draw, (x, 470, x + 220, 730), "#F7FAF6", outline=LINE, radius=25)
            draw.ellipse((x + 78, 395, x + 142, 459), fill=GREEN if idx != 2 else GOLD)
            draw.text((x + 101, 407), num, font=get_font(28, True), fill=PAPER)
            draw.text((x + 35, 520), title, font=get_font(27, True), fill=INK)
            draw_wrapped(draw, (x + 28, 570), body, get_font(21), MUTED, 164, 8)
            if idx < 2:
                draw.line((x + 225, 595, x + 260, 595), fill=MUTED, width=4)
                draw.polygon([(x + 260, 595), (x + 248, 587), (x + 248, 603)], fill=MUTED)
        draw.text((1040, 790), "Best checkpoint is selected on validation macro F1.", font=get_font(22), fill=MUTED)
        return

    if visual == "metrics":
        metric_cards = [
            ((1010, 355, 1275, 800), "PRECISION", "TP / (TP + FP)", "How often a predicted class is right?", GREEN),
            ((1290, 355, 1555, 800), "RECALL", "TP / (TP + FN)", "How many real examples were found?", GOLD),
            ((1570, 355, 1820, 800), "F1-SCORE", "2 x P x R / (P + R)", "A balance of precision and recall.", GREEN),
        ]
        for box, title, formula, body, color in metric_cards:
            rounded(draw, box, "#F7FAF6", outline=LINE, radius=24)
            draw.text((box[0] + 22, box[1] + 28), title, font=get_font(22, True), fill=color)
            draw_wrapped(draw, (box[0] + 22, box[1] + 105), formula, get_font(25, True), INK,
                         box[2] - box[0] - 44, 10)
            draw_wrapped(draw, (box[0] + 22, box[1] + 215), body, get_font(21), MUTED,
                         box[2] - box[0] - 44, 10)
        draw.text((1020, 825), "Macro average gives Bird and Drone equal weight.", font=get_font(23), fill=MUTED)
        return

    if visual == "comparison":
        draw.text((1030, 355), "MEASURED MODEL SCORES", font=get_font(22, True), fill=GREEN)
        draw.text((1030, 425), "Pending classification data", font=get_font(34, True), fill=INK)
        draw_wrapped(draw, (1030, 485), "Scores will appear here after the four models are trained and evaluated. No placeholder ranking is shown.",
                     get_font(23), MUTED, 690, 12)
        for y, name in [(630, "Custom CNN"), (685, "ResNet-50"), (740, "EfficientNet-B0"), (795, "MobileNetV3-Small")]:
            draw.text((1035, y), name, font=get_font(22, True), fill=INK)
            draw.text((1570, y), "Awaiting report", font=get_font(21), fill=MUTED)
        return

    if visual == "yolo":
        draw_chart_card(draw, CHART_DIR / "detection_inventory.png", right)
        return

    if visual == "app":
        add_rounded_image(canvas, APP_PREVIEW, (1000, 335, 1800, 785), 24, crop=True)
        draw = ImageDraw.Draw(canvas)
        labels = [(1030, "IMAGE DESK"), (1280, "PROJECT OVERVIEW"), (1580, "DATASET CHARTS")]
        for x, label in labels:
            rounded(draw, (x, 815, x + 220, 860), "#F7FAF6", outline=LINE, radius=20)
            draw.text((x + 15, 825), label, font=get_font(16, True), fill=GREEN)
        return

    if visual == "workflow":
        steps = ["Add class folders", "Run four models", "Compare reports", "Open Streamlit"]
        x0 = 1010
        for i, label in enumerate(steps):
            x = x0 + i * 205
            rounded(draw, (x, 475, x + 180, 660), "#F7FAF6", outline=LINE, radius=22)
            draw.text((x + 18, 505), f"STEP {i + 1}", font=get_font(18, True), fill=GREEN)
            draw_wrapped(draw, (x + 18, 555), label, get_font(22, True), INK, 145, 10)
            if i < 3:
                draw.line((x + 182, 560, x + 203, 560), fill=MUTED, width=4)
                draw.polygon([(x + 203, 560), (x + 192, 552), (x + 192, 568)], fill=MUTED)
        rounded(draw, (1020, 725, 1785, 810), "#EFF5EC", outline=LINE, radius=20)
        draw.text((1060, 748), ".\\run_all.bat", font=get_font(30, True), fill=INK)
        draw.text((1365, 753), "Optional detector: add --with-yolo", font=get_font(20), fill=MUTED)
        return

    if visual == "status":
        cards = [
            ((1010, 375, 1270, 750), "READY", "Code, notebook, app, and dataset scan." , GREEN),
            ((1290, 375, 1550, 750), "PENDING", "Classifier folders, checkpoints, and real scores.", GOLD),
            ((1570, 375, 1820, 750), "REVIEW", "76 local YOLO training images lack labels.", GOLD),
        ]
        for box, title, body, color in cards:
            rounded(draw, box, "#F7FAF6", outline=LINE, radius=25)
            draw.text((box[0] + 24, box[1] + 32), title, font=get_font(24, True), fill=color)
            draw_wrapped(draw, (box[0] + 24, box[1] + 105), body, get_font(23), INK,
                         box[2] - box[0] - 48, 12)
        return

    if visual == "closing":
        draw.text((1040, 375), "THE SIMPLE PLAN", font=get_font(22, True), fill=GREEN)
        for i, line in enumerate([
            "1. Add and verify the classifier data.",
            "2. Train, compare, and measure all four models.",
            "3. Review YOLO labels and train if needed.",
            "4. Refresh AeroScope with real results.",
        ]):
            draw_wrapped(draw, (1040, 450 + i * 92), line, get_font(24, True), INK, 700, 10)
        draw.text((1040, 850), "Thank you", font=get_font(34, True), fill=GREEN)


def render_slides() -> None:
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    for index, slide in enumerate(SLIDES, start=1):
        canvas = slide_background()
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle((80, 52, 250, 116), radius=24, fill=INK)
        d.text((106, 67), "AEROSCOPE", font=get_font(25, True), fill=PAPER)
        d.text((1510, 72), "CAPSTONE EXPLANATION  /  10 MINUTES", font=get_font(18, True), fill=MUTED)
        d.text((100, 152), slide["kicker"], font=get_font(20, True), fill=GREEN)
        draw_wrapped(d, (98, 192), slide["title"], get_font(57, True), INK, 1680, 8)
        if slide["visual"] != "cover":
            draw_wrapped(d, (105, 365), slide["bullets"][0], get_font(29, True), INK, 720, 12)
            y = 470
            for bullet in slide["bullets"][1:]:
                d.ellipse((110, y + 11, 126, y + 27), fill=GOLD if index % 2 == 0 else GREEN)
                y = draw_wrapped(d, (150, y), bullet, get_font(25), MUTED, 690, 8) + 25
        draw_visual(canvas, slide)
        d = ImageDraw.Draw(canvas)
        d.line((90, 1000, 1830, 1000), fill=LINE, width=2)
        d.text((100, 1018), "BIRD / DRONE IMAGE CLASSIFICATION  |  OPTIONAL YOLOv8 DETECTION",
               font=get_font(16, True), fill=MUTED)
        d.text((1760, 1012), f"{index:02d} / {len(SLIDES):02d}", font=get_font(19, True), fill=GREEN)
        canvas.save(SLIDE_DIR / f"slide_{index:02d}.png", optimize=True)


def _shade_cell(cell, fill: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill.lstrip("#"))
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_text(cell, text: str, *, bold: bool = False, color: str = INK, size: int = 9) -> None:
    from docx.shared import RGBColor
    from docx.shared import Pt

    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = 0
    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))


def _add_word_table(document, headers: list[str], rows: list[list[str]]) -> None:
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.shared import Inches

    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        _shade_cell(table.rows[0].cells[i], INK)
        _set_cell_text(table.rows[0].cells[i], header, bold=True, color=PAPER, size=8)
    for row_index, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            _shade_cell(cells[i], "F1F6F0" if row_index % 2 == 0 else "FFFFFF")
            _set_cell_text(cells[i], value, size=8)
    document.add_paragraph().paragraph_format.space_after = 2


def _add_page_field(paragraph) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for item in (begin, instruction, separate, text, end):
        run._r.append(item)


def build_docx() -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(9.5)
    normal.font.color.rgb = RGBColor.from_string("243D35")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.08
    for style_name, size, color in [("Title", 28, INK), ("Heading 1", 18, INK), ("Heading 2", 12, GREEN)]:
        style = document.styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color.lstrip("#"))
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(5)

    header = section.header.paragraphs[0]
    header.text = "AEROSCOPE  |  PROJECT EXPLANATION REPORT"
    header.style = "Caption"
    header.runs[0].font.color.rgb = RGBColor.from_string(GREEN.lstrip("#"))
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("AeroScope  |  ")
    _add_page_field(footer)

    title = document.add_paragraph()
    title.paragraph_format.space_before = Pt(80)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = title.add_run("AeroScope")
    run.bold = True
    run.font.name = "Aptos Display"
    run.font.size = Pt(36)
    run.font.color.rgb = RGBColor.from_string(INK.lstrip("#"))
    subtitle = document.add_paragraph()
    r = subtitle.add_run("Bird and Drone Image Classification\nwith Optional YOLOv8 Detection")
    r.font.name = "Aptos Display"
    r.font.size = Pt(19)
    r.font.color.rgb = RGBColor.from_string(GREEN.lstrip("#"))
    document.add_paragraph("Detailed capstone explanation report", style="Subtitle")
    document.add_paragraph("Prepared from the project brief, capstone guideline, notebook, source code, app, and local data scan.")
    if APP_PREVIEW.exists():
        p = document.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(APP_PREVIEW), width=Inches(6.8))
    callout = document.add_table(rows=1, cols=1)
    _shade_cell(callout.cell(0, 0), "EAF2E8")
    _set_cell_text(callout.cell(0, 0),
                   "Status note: the classifier dataset and trained checkpoints are not in this workspace. This report does not invent model scores.",
                   bold=True, color=INK, size=10)
    p = document.add_paragraph("Project review edition | 30 November 2026")
    p.paragraph_format.space_before = Pt(12)
    p.runs[0].font.color.rgb = RGBColor.from_string(MUTED.lstrip("#"))
    document.add_page_break()

    for title_text, blocks in REPORT_SECTIONS:
        if title_text.startswith("15."):
            document.add_page_break()
        document.add_heading(title_text, level=1)
        for block in blocks:
            kind = block[0]
            if kind == "p":
                document.add_paragraph(block[1])
            elif kind == "h2":
                document.add_heading(block[1], level=2)
            elif kind == "bullet":
                document.add_paragraph(block[1], style="List Bullet")
            elif kind == "number":
                document.add_paragraph(block[1], style="List Number")
            elif kind == "callout":
                table = document.add_table(rows=1, cols=1)
                _shade_cell(table.cell(0, 0), "EFF5EC")
                _set_cell_text(table.cell(0, 0), block[1], bold=True, color=INK, size=9)
                document.add_paragraph().paragraph_format.space_after = Pt(2)
            elif kind == "table":
                _add_word_table(document, block[1], block[2])
            elif kind == "figure":
                path = CHART_DIR / block[1] if block[1].endswith(".png") and block[1] != "aeroscope-preview.png" else ROOT / "assets" / block[1]
                if path.exists():
                    p = document.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(path), width=Inches(6.8))
                    caption = document.add_paragraph(block[2])
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    caption.style = "Caption"
            elif kind == "code":
                table = document.add_table(rows=1, cols=1)
                _shade_cell(table.cell(0, 0), "F2F5F3")
                _set_cell_text(table.cell(0, 0), block[1], color=INK, size=9)
                document.add_paragraph().paragraph_format.space_after = Pt(2)
    path = OUT / "AeroScope_Project_Explanation_Report.docx"
    document.save(path)
    print(f"Saved {path}")


def build_pdf() -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image as PdfImage, PageBreak, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    regular = FONT_REG if FONT_REG.exists() else None
    bold = FONT_BOLD if FONT_BOLD.exists() else None
    if regular and bold:
        pdfmetrics.registerFont(TTFont("Aero", str(regular)))
        pdfmetrics.registerFont(TTFont("Aero-Bold", str(bold)))
        face, face_bold = "Aero", "Aero-Bold"
    else:
        face, face_bold = "Helvetica", "Helvetica-Bold"

    path = OUT / "AeroScope_Project_Explanation_Report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=letter, rightMargin=0.65 * inch,
                            leftMargin=0.65 * inch, topMargin=0.72 * inch,
                            bottomMargin=0.65 * inch, title="AeroScope Project Explanation Report",
                            author="AeroScope Project")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="AeroTitle", parent=styles["Title"], fontName=face_bold,
                              fontSize=30, leading=36, textColor=colors.HexColor(INK), alignment=TA_LEFT,
                              spaceAfter=12))
    styles.add(ParagraphStyle(name="AeroSubtitle", parent=styles["Normal"], fontName=face,
                              fontSize=16, leading=21, textColor=colors.HexColor(GREEN), spaceAfter=12))
    styles.add(ParagraphStyle(name="AeroH1", parent=styles["Heading1"], fontName=face_bold,
                              fontSize=16, leading=20, textColor=colors.HexColor(INK),
                              spaceBefore=12, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle(name="AeroH2", parent=styles["Heading2"], fontName=face_bold,
                              fontSize=11, leading=14, textColor=colors.HexColor(GREEN),
                              spaceBefore=8, spaceAfter=3, keepWithNext=True))
    styles.add(ParagraphStyle(name="AeroBody", parent=styles["BodyText"], fontName=face,
                              fontSize=8.7, leading=12, textColor=colors.HexColor("#243D35"),
                              spaceAfter=6))
    styles.add(ParagraphStyle(name="AeroCaption", parent=styles["BodyText"], fontName=face,
                              fontSize=7.6, leading=10, textColor=colors.HexColor(MUTED),
                              alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle(name="AeroCell", parent=styles["BodyText"], fontName=face,
                              fontSize=7.3, leading=9.4, textColor=colors.HexColor("#243D35")))
    styles.add(ParagraphStyle(name="AeroCellHeader", parent=styles["BodyText"], fontName=face_bold,
                              fontSize=7.3, leading=9.4, textColor=colors.white))

    def page_frame(canvas, document):
        canvas.saveState()
        w, h = letter
        canvas.setFillColor(colors.HexColor(INK))
        canvas.rect(0, h - 0.34 * inch, w, 0.34 * inch, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont(face_bold, 8)
        canvas.drawString(0.65 * inch, h - 0.23 * inch, "AEROSCOPE  |  PROJECT EXPLANATION REPORT")
        canvas.setStrokeColor(colors.HexColor(LINE))
        canvas.line(0.65 * inch, 0.45 * inch, w - 0.65 * inch, 0.45 * inch)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.setFont(face, 8)
        canvas.drawRightString(w - 0.65 * inch, 0.29 * inch, f"Page {document.page}")
        canvas.restoreState()

    story = [Spacer(1, 0.7 * inch), Paragraph("AeroScope", styles["AeroTitle"]),
             Paragraph("Bird and Drone Image Classification<br/>with Optional YOLOv8 Detection", styles["AeroSubtitle"]),
             Paragraph("Detailed capstone explanation report", styles["AeroBody"]),
             Paragraph("Prepared from the project brief, capstone guideline, notebook, source code, app, and local data scan.", styles["AeroBody"])]
    if APP_PREVIEW.exists():
        cover_image = PdfImage(str(APP_PREVIEW), width=6.9 * inch, height=4.85 * inch, kind="proportional")
        story.extend([Spacer(1, 0.15 * inch), cover_image])
    note = Table([[Paragraph("<b>Status note:</b> the classifier dataset and trained checkpoints are not in this workspace. This report does not invent model scores.", styles["AeroBody"])]],
                 colWidths=[7.0 * inch])
    note.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EAF2E8")),
                              ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(LINE)),
                              ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                              ("TOPPADDING", (0, 0), (-1, -1), 9), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.extend([Spacer(1, 0.16 * inch), note,
                  Paragraph("Project review edition | 30 November 2026", styles["AeroCaption"]), PageBreak()])

    available_width = 7.0 * inch
    for section_title, blocks in REPORT_SECTIONS:
        if section_title.startswith("15."):
            story.append(PageBreak())
        story.append(Paragraph(escape(section_title), styles["AeroH1"]))
        for block in blocks:
            kind = block[0]
            if kind == "p":
                story.append(Paragraph(escape(block[1]).replace("\n", "<br/>"), styles["AeroBody"]))
            elif kind == "h2":
                story.append(Paragraph(escape(block[1]), styles["AeroH2"]))
            elif kind == "bullet":
                story.append(Paragraph("&#8226; &nbsp;" + escape(block[1]), styles["AeroBody"]))
            elif kind == "number":
                story.append(Paragraph(escape(block[1]), styles["AeroBody"]))
            elif kind == "callout":
                callout = Table([[Paragraph("<b>" + escape(block[1]) + "</b>", styles["AeroBody"])]],
                                 colWidths=[available_width])
                callout.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF5EC")),
                                             ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(LINE)),
                                             ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                                             ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
                story.extend([callout, Spacer(1, 5)])
            elif kind == "table":
                headers, rows = block[1], block[2]
                data = [[Paragraph(escape(str(c)), styles["AeroCellHeader"]) for c in headers]]
                data.extend([[Paragraph(escape(str(c)).replace("\n", "<br/>"), styles["AeroCell"]) for c in row]
                             for row in rows])
                widths = [available_width / len(headers)] * len(headers)
                tbl = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
                tbl.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F1F6F0"), colors.white]),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(LINE)),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]))
                story.extend([tbl, Spacer(1, 7)])
            elif kind == "figure":
                image_path = CHART_DIR / block[1] if block[1].endswith(".png") and block[1] != "aeroscope-preview.png" else ROOT / "assets" / block[1]
                if image_path.exists():
                    picture = PdfImage(str(image_path), width=available_width, height=3.05 * inch, kind="proportional")
                    story.extend([Spacer(1, 4), picture, Paragraph(escape(block[2]), styles["AeroCaption"])])
            elif kind == "code":
                code_table = Table([[Paragraph("<font name='Courier'>" + escape(block[1]).replace("\n", "<br/>") + "</font>", styles["AeroBody"])]],
                                   colWidths=[available_width])
                code_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F2F5F3")),
                                                ("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
                                                ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                                                ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
                story.extend([code_table, Spacer(1, 6)])
    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    print(f"Saved {path}")


def prepare_voice_files() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, slide in enumerate(SLIDES, start=1):
        jobs.append({
            "number": index,
            "audio": str((AUDIO_DIR / f"voice_{index:02d}.wav").resolve()),
            "events": str((AUDIO_DIR / f"events_{index:02d}.json").resolve()),
            "narration": slide["narration"],
        })
    input_path = AUDIO_DIR / "speech_jobs.json"
    input_path.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")
    script_path = AUDIO_DIR / "render_speech.ps1"
    script_path.write_text(r'''
Add-Type -AssemblyName System.Speech
$jobs = Get-Content -Raw -Encoding UTF8 '__JOBS__' | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('Microsoft David Desktop')
$s.Rate = -1
foreach ($job in $jobs) {
    $words = New-Object System.Collections.Generic.List[object]
    $handler = [System.EventHandler[System.Speech.Synthesis.SpeakProgressEventArgs]] {
        param($sender, $eventArgs)
        $words.Add([pscustomobject]@{
            text = $eventArgs.Text
            start = $eventArgs.AudioPosition.TotalSeconds
            pos = $eventArgs.CharacterPosition
            count = $eventArgs.CharacterCount
        })
    }
    $s.add_SpeakProgress($handler)
    $s.SetOutputToWaveFile($job.audio)
    $s.Speak($job.narration)
    $s.remove_SpeakProgress($handler)
    $s.SetOutputToNull()
    ConvertTo-Json -InputObject @($words.ToArray()) -Depth 3 |
        Set-Content -LiteralPath $job.events -Encoding UTF8
}
$s.Dispose()
'''.replace("__JOBS__", str(input_path.resolve()).replace("'", "''")), encoding="utf-8")
    print(f"Prepared voice-over jobs for {len(jobs)} slide sections: {script_path}")


def _srt_timestamp(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _make_caption_cues(slide_text: str, events: list[dict], offset: float,
                       audio_length: float) -> list[tuple[float, float, str]]:
    cleaned = []
    for event in events:
        try:
            pos, count, start = int(event["pos"]), int(event["count"]), float(event["start"])
        except (KeyError, TypeError, ValueError):
            continue
        if count > 0 and 0 <= pos < len(slide_text):
            cleaned.append({"pos": pos, "count": count, "start": start})
    cues = []
    index = 0
    while index < len(cleaned):
        first = index
        last = index
        while last + 1 < len(cleaned) and last - first < 7:
            next_word = cleaned[last + 1]
            current_end = cleaned[last]["pos"] + cleaned[last]["count"]
            phrase = slide_text[cleaned[first]["pos"]:current_end]
            if re.search(r"[.!?]$", phrase.strip()) or next_word["start"] - cleaned[first]["start"] > 4.1:
                break
            if len(slide_text[cleaned[first]["pos"]:next_word["pos"] + next_word["count"]]) > 74:
                break
            last += 1
        start = cleaned[first]["start"]
        text = slide_text[cleaned[first]["pos"]:cleaned[last]["pos"] + cleaned[last]["count"]].strip()
        if last + 1 < len(cleaned):
            end = cleaned[last + 1]["start"] - 0.04
        else:
            end = audio_length - 0.12
        end = max(start + 0.55, min(end, audio_length))
        cues.append((offset + start, offset + end, text))
        index = last + 1
    return cues


def finalize_video() -> None:
    audio_path = AUDIO_DIR / "narration.wav"
    first = AUDIO_DIR / "voice_01.wav"
    if not first.exists():
        raise FileNotFoundError("Voice-over WAV files are missing. Run the generated render_speech.ps1 first.")
    gap_seconds = 0.28
    duration_list: list[float] = []
    cue_list: list[tuple[float, float, str]] = []
    with wave.open(str(first), "rb") as first_reader:
        params = first_reader.getparams()
    with wave.open(str(audio_path), "wb") as output_wave:
        output_wave.setparams(params)
        offset = 0.0
        silence_frames = round(params.framerate * gap_seconds)
        silence = b"\x00" * silence_frames * params.nchannels * params.sampwidth
        for index, slide in enumerate(SLIDES, start=1):
            audio_file = AUDIO_DIR / f"voice_{index:02d}.wav"
            event_file = AUDIO_DIR / f"events_{index:02d}.json"
            with wave.open(str(audio_file), "rb") as reader:
                current_params = reader.getparams()
                if (current_params.nchannels, current_params.sampwidth, current_params.framerate, current_params.comptype) != (params.nchannels, params.sampwidth, params.framerate, params.comptype):
                    raise ValueError(f"Voice format changed at slide {index}.")
                length = reader.getnframes() / reader.getframerate()
                output_wave.writeframes(reader.readframes(reader.getnframes()))
            duration_list.append(length)
            try:
                events = json.loads(event_file.read_text(encoding="utf-8-sig"))
                if isinstance(events, dict):
                    events = [events]
            except (OSError, json.JSONDecodeError):
                events = []
            cue_list.extend(_make_caption_cues(slide["narration"], events, offset, length))
            offset += length
            if index < len(SLIDES):
                output_wave.writeframes(silence)
                offset += gap_seconds

    total_duration = offset
    total_words = sum(len(re.findall(r"[\w']+", slide["narration"])) for slide in SLIDES)
    script_path = OUT / "AeroScope_10_Minute_Speaking_Script.md"
    script_lines = [
        "# AeroScope - 10-minute project explanation script",
        "",
        f"**Recorded narration:** {int(total_duration // 60)} minutes {round(total_duration % 60):02d} seconds  ",
        f"**Word count:** about {total_words:,} words  ",
        "**Voice:** Microsoft David Desktop, English (US)  ",
        "**Style:** simple spoken English. Pause briefly between sections.",
        "",
        "The video uses the following voice-over. The written project report is more detailed; the voice-over is shortened for a 10-minute talk.",
    ]
    elapsed = 0.0
    for index, (slide, duration) in enumerate(zip(SLIDES, duration_list), start=1):
        start = elapsed
        elapsed += duration + (gap_seconds if index < len(SLIDES) else 0)
        script_lines.extend([
            "", f"## {index:02d}. {slide['title']}",
            f"**Time:** {_srt_timestamp(start)[:-4]} to {_srt_timestamp(min(elapsed, total_duration))[:-4]}",
            "", slide["narration"],
        ])
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")

    subtitle_path = OUT / "AeroScope_10_Minute_Subtitles.srt"
    subtitle_lines = []
    for cue_number, (start, end, text) in enumerate(cue_list, start=1):
        # Keep subtitle lines short enough to read on a phone.
        words = text.split()
        lines = []
        line = ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if line and len(candidate) > 44:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        subtitle_lines.extend([str(cue_number), f"{_srt_timestamp(start)} --> {_srt_timestamp(end)}",
                               "\n".join(lines), ""])
    subtitle_path.write_text("\n".join(subtitle_lines), encoding="utf-8-sig")

    concat_path = TMP / "video_slides.ffconcat"
    concat_lines = ["ffconcat version 1.0"]
    for index, duration in enumerate(duration_list, start=1):
        image_path = (SLIDE_DIR / f"slide_{index:02d}.png").resolve().as_posix()
        concat_lines.extend([f"file '{image_path}'", f"duration {duration + (gap_seconds if index < len(SLIDES) else 0):.6f}"])
    # The final image is repeated so ffmpeg honors the last duration.
    concat_lines.append(f"file '{(SLIDE_DIR / f'slide_{len(SLIDES):02d}.png').resolve().as_posix()}'")
    concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    video_path = OUT / "AeroScope_10_Minute_Project_Explanation.mp4"
    vf = "fps=24,scale=1920:1080,format=yuv420p"
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-f", "concat", "-safe", "0",
        "-i", str(concat_path), "-i", str(audio_path), "-i", str(subtitle_path),
        "-map", "0:v:0", "-map", "1:a:0", "-map", "2:s:0", "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", "-c:s", "mov_text",
        "-metadata:s:s:0", "title=English captions", "-disposition:s:0", "0",
        "-shortest", "-movflags", "+faststart",
        str(video_path),
    ]
    subprocess.run(command, cwd=OUT, check=True)
    print(f"Narration duration: {total_duration:.1f} seconds; script words: {total_words}")
    print(f"Subtitle cues: {len(cue_list)}")
    print(f"Saved {script_path}")
    print(f"Saved {subtitle_path}")
    print(f"Saved {video_path} ({video_path.stat().st_size / (1024 * 1024):.1f} MB)")


def prepare_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    make_report_charts()
    render_slides()
    build_docx()
    build_pdf()
    prepare_voice_files()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "finalize"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare_all()
    else:
        finalize_video()


if __name__ == "__main__":
    main()



