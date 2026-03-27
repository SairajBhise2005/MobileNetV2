import cv2
import numpy as np
import tensorflow as tf

# -----------------------------
# SETTINGS
# -----------------------------
MODEL_PATH = "sleep_model_clean.keras"
VIDEO_PATH = "sleep_test.mp4"
IMG_SIZE = 224

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully")

# -----------------------------
# OPEN VIDEO
# -----------------------------
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

frame_id = 0

# -----------------------------
# PROCESS VIDEO
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    # preprocess
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # prediction
    pred = model.predict(img, verbose=0)

    prob = float(pred[0][0])
    binary = 1 if prob > 0.8 else 0

    label = "Sleeping" if binary == 1 else "Awake"

    print(f"Frame {frame_id} | {label} | Prob={prob:.3f}")

    # display label
    cv2.putText(
        frame,
        label,
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Sleep Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Video processing finished.")