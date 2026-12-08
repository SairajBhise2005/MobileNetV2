# 👁️ MobileNetV2 Sleep / Drowsiness Classifier

Early experiments for the vision module of the [Elderly Sleep Monitoring](https://github.com/SairajBhise2005/Sleep-Pattern-Detection-using-Deep-Learning) project. Each script adds a step: classifying the whole frame first, then using **YOLOv8n** to find the face, then adding **MediaPipe** eye landmarks to measure how open the eyes are (Eye Aspect Ratio, EAR). Each step makes the Awake / Sleeping decision more reliable.

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-111F68?style=flat-square&logo=ultralytics&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

## Scripts

| Script | What it does |
|---|---|
| `SleepClassifier.py` | Runs the MobileNetV2 classifier (224×224 input) on every frame of `sleep_test.mp4` |
| `SleepClassifierLive.py` | Same classifier on a live webcam feed (threshold 0.8) |
| `face-detection.py` | Live face detection with `yolov8n-face-lindevs.pt`, with an FPS counter |
| `SleepClassifierwithYOLOV8n.py` | YOLOv8n finds the face first, then the classifier runs on it. Checks only every 5th frame, averages the last 10 predictions, and changes state only after 5 consecutive agreeing results. Also tracks how long the person has been asleep. |
| `SleepClassifier_with_face_eye_detection.py` | Adds MediaPipe FaceMesh and Eye Aspect Ratio (EAR threshold 0.22) as a second check alongside the classifier |

The Keras model files are `sleep_mobilenetv2.keras`, `sleep_model_clean.keras`, and `sleep_model_fixed.keras`. The scripts use `sleep_model_clean.keras`.

## Quick start

```bash
pip install -r requirements.txt
python SleepClassifierLive.py                          # webcam
python SleepClassifier_with_face_eye_detection.py      # full face + eye pipeline
```

Press **Q** to quit any live window.

## Where this went next
These experiments became the final vision module: an adaptively fine-tuned MobileNetV2 exported to ONNX, with **98.38% test accuracy** on the MRL Eye Dataset, combined with an LSTM that reads pulse-oximeter data.
➡️ [Sleep-Pattern-Detection-using-Deep-Learning](https://github.com/SairajBhise2005/Sleep-Pattern-Detection-using-Deep-Learning)

---
Built by [Sairaj Bhise](https://github.com/SairajBhise2005) · [LinkedIn](https://www.linkedin.com/in/sairaj-bhise/)
