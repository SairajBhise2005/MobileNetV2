import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO
from collections import deque
import time
from mediapipe.python.solutions import face_mesh 

# -----------------------------
# EAR FUNCTION
# -----------------------------
def compute_EAR(eye):

    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])

    return (A + B) / (2.0 * C)

# -----------------------------
# SETTINGS
# -----------------------------
MODEL_PATH = "sleep_model_clean.keras"
IMG_SIZE = 224
THRESHOLD = 0.8

FRAME_SKIP = 5
SMOOTHING_WINDOW = 10
STATE_CHANGE_COUNT = 5

EAR_THRESHOLD = 0.22

# -----------------------------
# LOAD MODELS
# -----------------------------
print("Loading sleep classifier...")
sleep_model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Loading YOLOv8n detector...")
detector = YOLO("yolov8n.pt")

print("Models ready")

# -----------------------------
# MEDIAPIPE FACEMESH
# -----------------------------
mp_face_mesh = face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

# -----------------------------
# CAMERA
# -----------------------------
cap = cv2.VideoCapture(0)

frame_id = 0

prob_buffer = deque(maxlen=SMOOTHING_WINDOW)

current_state = "Awake"
sleep_counter = 0
awake_counter = 0

sleep_start_time = None
sleep_duration = 0

print("Monitoring started. Press Q to exit.")

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    results = detector(frame, conf=0.4, verbose=False)

    for r in results:

        for box in r.boxes:

            cls = int(box.cls[0])

            if cls != 0:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            person = frame[y1:y2, x1:x2]

            if person.size == 0:
                continue

            # -----------------------------
            # EAR EYE DETECTION
            # -----------------------------
            eyes_closed = False
            ear = 0

            rgb = cv2.cvtColor(person, cv2.COLOR_BGR2RGB)
            mesh_results = face_mesh.process(rgb)

            if mesh_results.multi_face_landmarks:

                landmarks = mesh_results.multi_face_landmarks[0].landmark
                h, w, _ = person.shape

                left_eye = np.array([
                    [landmarks[i].x * w, landmarks[i].y * h]
                    for i in LEFT_EYE
                ])

                right_eye = np.array([
                    [landmarks[i].x * w, landmarks[i].y * h]
                    for i in RIGHT_EYE
                ])

                left_EAR = compute_EAR(left_eye)
                right_EAR = compute_EAR(right_eye)

                ear = (left_EAR + right_EAR) / 2

                if ear < EAR_THRESHOLD:
                    eyes_closed = True

            # -----------------------------
            # SLEEP CLASSIFIER
            # -----------------------------
            if frame_id % FRAME_SKIP == 0:

                img = cv2.resize(person, (IMG_SIZE, IMG_SIZE))
                img = img.astype("float32") / 255.0
                img = np.expand_dims(img, axis=0)

                pred = sleep_model.predict(img, verbose=0)

                prob = float(pred[0][0])
                prob_buffer.append(prob)

                avg_prob = np.mean(prob_buffer)

                prediction = "Sleeping" if avg_prob > THRESHOLD else "Awake"

                # Combine CNN + EAR
                if prediction == "Sleeping" and eyes_closed:
                    prediction = "Sleeping"
                else:
                    prediction = "Awake"

                # state stability
                if prediction == "Sleeping":
                    sleep_counter += 1
                    awake_counter = 0
                else:
                    awake_counter += 1
                    sleep_counter = 0

                if sleep_counter >= STATE_CHANGE_COUNT and current_state != "Sleeping":
                    current_state = "Sleeping"
                    sleep_start_time = time.time()
                    print("Sleep started")

                if awake_counter >= STATE_CHANGE_COUNT and current_state != "Awake":
                    current_state = "Awake"

                    if sleep_start_time is not None:
                        sleep_duration = time.time() - sleep_start_time
                        print(f"Slept for {sleep_duration:.2f} seconds")

                    sleep_start_time = None

                if current_state == "Sleeping" and sleep_start_time is not None:
                    sleep_duration = time.time() - sleep_start_time

                print(f"State: {current_state} | Avg Prob: {avg_prob:.3f} | EAR: {ear:.2f}")

            # -----------------------------
            # DRAW BOXES
            # -----------------------------
            cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

            eye_state = "Eyes Closed" if eyes_closed else "Eyes Open"

            cv2.putText(
                frame,
                eye_state,
                (x1, y2+30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,255,255),
                2
            )

    # -----------------------------
    # DISPLAY STATE
    # -----------------------------
    cv2.putText(frame,current_state,(40,60),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    if current_state == "Sleeping":
        cv2.putText(frame,
                    f"Sleep Time: {int(sleep_duration)} sec",
                    (40,110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2)

    cv2.imshow("Sleep Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()