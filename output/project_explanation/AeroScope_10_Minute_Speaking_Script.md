# AeroScope - 10-minute project explanation script

**Recorded narration:** 9 minutes 48 seconds  
**Word count:** about 1,194 words  
**Voice:** Microsoft David Desktop, English (US)  
**Style:** simple spoken English. Pause briefly between sections.

The video uses the following voice-over. The written project report is more detailed; the voice-over is shortened for a 10-minute talk.

## 01. Can a model tell birds from drones?
**Time:** 00:00:00 to 00:00:40

Hello. My project is AeroScope, an aerial image intelligence project. It asks one practical question: does an aerial image show a bird or a drone? These objects can look similar, but people may need to respond differently. The main task is image classification. An optional YOLO task finds objects and draws boxes. I will explain the problem, data, four models, evaluation, Streamlit app, and next steps. I will also separate current workspace findings from counts listed only in the project brief.

## 02. Why this problem matters
**Time:** 00:00:40 to 00:01:19

Bird and drone images can be hard to tell apart when an object is small, blurry, or seen from above. A wrong label can waste review time or hide a safety concern. A drone may enter restricted airspace. A bird near an airport or wind farm may need attention. Researchers may want to count birds from aerial images. AeroScope explores a tool that sorts images and helps a person review them. It is a capstone prototype, not a live safety system. A person must check its output before an operational decision.

## 03. One project, two different tasks
**Time:** 00:01:19 to 00:01:58

The first task is image classification. It receives one image and gives one answer, Bird or Drone, with a confidence value. Object detection finds one or more objects, gives each a class, and draws an estimated box around it. These tasks answer different questions and use different score systems. The main project compares image classifiers. YOLO detection is optional and adds a visual feature after training. We report classifier and detector results separately so the comparison stays clear.

## 04. What data do we have?
**Time:** 00:01:58 to 00:02:54

There are two data stories, so I keep them separate. The project document lists 2,662 training, 442 validation, and 215 test images for classification. These add to 3,319, but those class folders are not in the current workspace. They are reference counts, not a local scan. The local folder contains a YOLO export with 3,476 images and 3,400 paired label files. Those labels contain 4,859 boxes: 3,157 Bird and 1,702 Drone. Seventy-six training images have no label file and need review before detector training.

## 05. Prepare images carefully
**Time:** 00:02:54 to 00:03:37

Before training, each color image is resized to 224 by 224 pixels. The loader turns pixel values into tensors and normalizes the color channels for the models. Only training images receive random changes. The current code can flip an image, rotate it by up to 12 degrees, and make small brightness, contrast, and color changes. Validation and test images stay unchanged. The brief also suggests cropping and zooming, but the code does not use those yet. I describe the code that runs, not only the plan.

## 06. Compare four models
**Time:** 00:03:37 to 00:04:17

The project compares four models. A custom convolutional neural network, or CNN, is the baseline. It learns image patterns from project data. ResNet-50, EfficientNet-B0, and MobileNetV3-Small use transfer learning. They start with general image knowledge, then adapt their final layer to predict Bird or Drone. The smaller MobileNet model is useful when speed or limited hardware matters. All four use the same classes and splits. There is no measured winner until real evaluations are available.

## 07. Train with a fair process
**Time:** 00:04:17 to 00:04:59

Training uses three data splits for three roles. The training split teaches the model. Validation helps choose when to stop and which checkpoint to save. Test is held aside for the final check. Current defaults allow 20 epochs, use 32 images per batch, and use the AdamW optimizer. Class weights help with uneven class sizes. A learning rate scheduler slows learning when validation macro F one stops improving. Training also stops after five checks without improvement. These steps save time and help reduce overfitting.

## 08. What do Precision, Recall, and F1 mean?
**Time:** 00:04:59 to 00:05:43

Precision, Recall, and F one answer different questions. Precision asks: when the model predicts Drone, how often is it right? Recall asks: of all real drones, how many did the model find? F one balances Precision and Recall. We calculate each score for Bird and Drone, then calculate a macro average. Macro gives both classes equal weight. This matters when one class has more images. Accuracy is reported too, but it can hide weak results on the smaller class. A confusion matrix shows which classes were mixed up.

## 09. Choose the model without peeking
**Time:** 00:05:43 to 00:06:24

The notebook and comparison script bring the results together. They report per-class and macro Precision, Recall, and F one, accuracy, training time, inference time, and confusion matrices. A model candidate is chosen using validation macro F one, not the test score. The test split is saved for the final check. We should also ask if both classes perform well and if the model is fast enough for the app. There are no model reports yet because classifier data is missing. The ranking is pending, not guessed.

## 10. Optional: locate objects with YOLO
**Time:** 00:06:24 to 00:07:05

The optional YOLO feature shows where an object appears. It predicts a class and a rectangle, called a bounding box, around each object. Label files store the class ID and box position as normalized numbers. The project has a data configuration builder, an optional training script, and app support for drawing predicted boxes. But trained YOLO weights are not in this workspace. The 76 images without labels need review first. Detector scores must be reported separately from classifier scores because they measure different tasks.

## 11. AeroScope: the Streamlit website
**Time:** 00:07:05 to 00:07:47

The website is built with Streamlit and is called AeroScope. In Image desk, a person can upload an image and view its Bird or Drone prediction when a trained checkpoint is ready. YOLO boxes can appear when detector weights are available. Project overview scans the folder and shows data and evaluation status. Its Dataset Signals control switches between YOLO charts and Bird and Drone classifier charts. If classifier folders are missing, the charts say that counts come from the project document. Model scores appear only when real evaluation reports exist.

## 12. Run the project with one batch file
**Time:** 00:07:47 to 00:08:24

To run the classifier workflow, place Bird and Drone folders under train, validation, and test. Then run the batch file called run all dot bat. It trains the four classifiers, evaluates each on the test split, creates a comparison report, and starts Streamlit. If the data is missing, it skips training and still opens the app. Optional YOLO training uses an extra flag, after reviewing the unpaired images. The Jupyter notebook gives a step-by-step view of the analysis.

## 13. What is complete, and what is pending?
**Time:** 00:08:24 to 00:09:02

It is important to be clear about the current status. The model code, training workflow, evaluation, notebook, app, and data scan are prepared. But the classifier folders and trained checkpoints are not here. There are no measured classifier scores or final model to show. YOLO data is present, but 76 training images have no labels and detector weights are missing. These are next steps, not hidden results. Clear status makes the presentation trustworthy and shows the panel what evidence is available.

## 14. Next steps and closing
**Time:** 00:09:02 to 00:09:48

The next steps are simple. Add the classification data and verify its counts and labels. Train all four models on the same splits. Choose a candidate using validation macro F one, then report its test results and confusion matrix. Review the 76 unpaired YOLO images before detector training. Finally, refresh AeroScope to show real charts and predictions. The goal is to help people review images for wildlife, airport safety, and airspace security. AeroScope is a useful start. The next step is adding the data that lets us measure how well it works. Thank you.
