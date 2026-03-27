import cv2
import numpy as np
import tensorflow as tf

# -----------------------------
# SETTINGS
# -----------------------------
MODEL_PATH = "sleep_model_clean.keras"
IMG_SIZE = 224
THRESHOLD = 0.8

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model loaded successfully")

# -----------------------------
# OPEN WEBCAM
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

frame_id = 0

print("Starting live sleep detection...")
print("Press Q to quit")

# -----------------------------
# LIVE PROCESSING
# -----------------------------
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # preprocess frame
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # prediction
    pred = model.predict(img, verbose=0)

    prob = float(pred[0][0])
    binary = 1 if prob > THRESHOLD else 0

    label = "Sleeping" if binary == 1 else "Awake"

    # console output
    print(f"Frame {frame_id} | {label} | Prob={prob:.3f}")

    # draw label on frame
    cv2.putText(
        frame,
        label,
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # show video
    cv2.imshow("Live Sleep Detection", frame)

    # press q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print("Camera stopped.")