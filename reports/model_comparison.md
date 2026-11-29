# Model Comparison

**Classifier status: pending classification folders and model runs.** The workspace has a YOLO detection export, but it is not a substitute for the class-folder bird/drone dataset required by the classifier trainer. There are no trained classifier checkpoints or held-out test results to compare yet.

Add `datasets/classification_dataset/{train,valid,test}/{bird,drone}`, run the comparison notebook, and refresh Streamlit. The report generator will then produce measured test metrics and `model_comparison.csv`.
