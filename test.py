import cv2
import mediapipe as mp
import winsound
import time
import math
from collections import deque


EAR_THRESHOLD = 0.23
CONSEC_FRAMES = 15
ALERT_WAIT_TIME = 5
HEAD_THRESHOLD = 15
# ------------------------------

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)


window_name = "Drowsiness System"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(window_name,
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

is_fullscreen = True   # fullscreen state control
# ---------------------------------

drowsy_start_time = 0
alarm_on = False
frame_counter = 0

ear_buffer = deque(maxlen=5)

def euclidean(p1, p2):
    return math.sqrt((p1.x - p2.x)**2+ (p1.y - p2.y)**2)

def calculate_EAR(landmarks):
    p1 = landmarks[33]
    p2 = landmarks[160]
    p3 = landmarks[158]
    p4 = landmarks[133]
    p5 = landmarks[153]
    p6 = landmarks[144]

    A = euclidean(p2, p6)
    B = euclidean(p3, p5)
    C = euclidean(p1, p4)

    ear = (A + B) / (2.0 * C)
    return ear

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break

    image = cv2.flip(image, 1)
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    status = "Active"
    color = (0, 255, 0)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark


            ear = calculate_EAR(landmarks)
            ear_buffer.append(ear)
            smooth_ear = sum(ear_buffer) / len(ear_buffer)


            head_tilt = (landmarks[152].y - landmarks[4].y) * 100

            if smooth_ear < EAR_THRESHOLD or head_tilt < HEAD_THRESHOLD:
                frame_counter += 1

                if frame_counter >= CONSEC_FRAMES:
                    if drowsy_start_time == 0:
                        drowsy_start_time = time.time()

                    elapsed = time.time() - drowsy_start_time

                    if elapsed >= ALERT_WAIT_TIME:
                        status = "!!! WAKE UP !!!"
                        color = (0, 0, 255)

                        if not alarm_on:
                            winsound.PlaySound(
                                "ambu.wav",
                                winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
                            )
                            alarm_on = True
                    else:
                        status = f"Alert in {int(ALERT_WAIT_TIME - elapsed)}s"
                        color = (0, 165, 255)

            else:
                frame_counter = 0
                drowsy_start_time = 0

                if alarm_on:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                    alarm_on = False

            mp_drawing.draw_landmarks(
                image,
                face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS,
                mp_drawing.DrawingSpec(color=color, thickness=1, circle_radius=1),
                mp_drawing.DrawingSpec(color=color, thickness=1)
            )

    cv2.putText(image, status, (30, 60),
                cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)

    cv2.imshow(window_name, image)


    key = cv2.waitKey(5) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('f'):
        if is_fullscreen:
            cv2.setWindowProperty(window_name,
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 900, 700)
            is_fullscreen = False
        else:
            cv2.setWindowProperty(window_name,
                                  cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            is_fullscreen = True
        # --------------------------------

        cap.release()
        cv2.destroyAllWindows()