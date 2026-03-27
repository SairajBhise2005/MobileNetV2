import cv2
import time
from ultralytics import YOLO

# -----------------------------
# LOAD MODEL
# -----------------------------
print("Loading YOLOv8n-face model...")

model = YOLO("yolov8n-face-lindevs.pt")

print("Model loaded successfully")

# -----------------------------
# CAMERA SETUP
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

prev_time = 0

print("Press 'q' to exit")

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        break

    start_time = time.time()

    # -----------------------------
    # FACE DETECTION
    # -----------------------------
    results = model(frame, conf=0.4)

    face_count = 0

    for box in results[0].boxes:

        face_count += 1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0,255,0),
            2
        )

        label = f"Face {conf:.2f}"

        cv2.putText(
            frame,
            label,
            (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

    # -----------------------------
    # PERFORMANCE METRICS
    # -----------------------------
    end_time = time.time()

    latency = (end_time - start_time) * 1000

    fps = 1 / (end_time - prev_time) if prev_time != 0 else 0
    prev_time = end_time

    # display metrics
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Latency: {latency:.1f} ms",
        (20,60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (20,90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,0),
        2
    )

    # console logging
    print(f"Faces: {face_count} | FPS: {fps:.1f} | Latency: {latency:.1f} ms")

    # -----------------------------
    # DISPLAY WINDOW
    # -----------------------------
    cv2.imshow("YOLOv8n Face Benchmark", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# CLEANUP
# -----------------------------
cap.release()
cv2.destroyAllWindows()

print("Program closed")