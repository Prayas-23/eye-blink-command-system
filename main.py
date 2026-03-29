import cv2
import mediapipe as mp
import numpy as np
import time
import pyautogui

# ---------------- SETTINGS ----------------
EAR_THRESHOLD = 0.23
WINK_THRESHOLD = 0.20
CONSEC_FRAMES = 3
BLINK_COOLDOWN = 1

# Counters
left_counter = 0
right_counter = 0
both_counter = 0
last_blink_time = 0

# ---------------- MEDIAPIPE SETUP ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ---------------- EAR FUNCTION ----------------
def eye_aspect_ratio(eye_points, landmarks, w, h):
    coords = [(int(landmarks[p].x * w), int(landmarks[p].y * h)) for p in eye_points]

    A = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
    B = np.linalg.norm(np.array(coords[2]) - np.array(coords[4]))
    C = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))

    return (A + B) / (2.0 * C), coords

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark

            leftEAR, leftCoords = eye_aspect_ratio(LEFT_EYE, landmarks, w, h)
            rightEAR, rightCoords = eye_aspect_ratio(RIGHT_EYE, landmarks, w, h)

            # Draw eyes
            for (x, y) in leftCoords + rightCoords:
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Show EAR
            cv2.putText(frame, f"L:{leftEAR:.2f} R:{rightEAR:.2f}", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # ---------------- BLINK LOGIC ----------------
            current_time = time.time()

            # BOTH eyes blink
            if leftEAR < EAR_THRESHOLD and rightEAR < EAR_THRESHOLD:
                both_counter += 1

            # LEFT eye blink
            elif leftEAR < WINK_THRESHOLD and rightEAR > EAR_THRESHOLD:
                left_counter += 1

            # RIGHT eye blink
            elif rightEAR < WINK_THRESHOLD and leftEAR > EAR_THRESHOLD:
                right_counter += 1

            else:
                # BOTH eyes → normal click
                if both_counter >= CONSEC_FRAMES:
                    if current_time - last_blink_time > BLINK_COOLDOWN:
                        print("BOTH EYES → CLICK")
                        pyautogui.click()
                        last_blink_time = current_time

                # LEFT eye → left click
                if left_counter >= CONSEC_FRAMES:
                    if current_time - last_blink_time > BLINK_COOLDOWN:
                        print("LEFT EYE → LEFT CLICK")
                        pyautogui.click(button='left')
                        last_blink_time = current_time

                # RIGHT eye → right click
                if right_counter >= CONSEC_FRAMES:
                    if current_time - last_blink_time > BLINK_COOLDOWN:
                        print("RIGHT EYE → RIGHT CLICK")
                        pyautogui.click(button='right')
                        last_blink_time = current_time

                # Reset counters
                both_counter = 0
                left_counter = 0
                right_counter = 0

    cv2.imshow("Eye Blink System (MediaPipe)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()