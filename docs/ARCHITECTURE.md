# Architecture decisions

## Milestone 1 — close-up chapati classification
React/Vite handles the user experience. FastAPI validates uploads and exposes a versioned REST API. PyTorch/ResNet-18 performs four-class classification from a close-up chapati image. Model training is an offline task and produces a versioned checkpoint.

## Milestone 2 — mixed-thali support
Add a dedicated object detector (for example, YOLO) only after collecting and annotating diverse thali images with chapati bounding boxes. Evaluate detector precision/recall and mAP on a held-out set. Crop the detected chapati and pass it to the classifier. If no chapati is detected or multiple uncertain detections exist, return a clear user-facing error or ask the user to crop manually.

## Milestone 3 — reliability and explainability
Add capture-quality checks, out-of-distribution/low-confidence warnings, Grad-CAM visual explanations, model/version logging, monitoring and a human review workflow. Calibrate confidence on a separate calibration set before presenting it as calibrated probability.

## Why the API does not return a default guess
A missing or untrained checkpoint is a deployment error, not a prediction. The API returns HTTP 503 until a valid trained checkpoint exists. This avoids misleading users with random ResNet weights.
