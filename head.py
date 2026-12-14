import cv2
import mediapipe as mp
import winsound
import time

# Mediapipe Settings
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Timer & Sensitivity Settings
drowsy_start_time = 0
is_drowsy = False
ALERT_WAIT_TIME = 5  # ၅ စက္ကန့် စောင့်ရန်
HEAD_SENSITIVITY = 11.5  # ခေါင်းငိုက်တာ ပိုသိသာစေရန်

while cap.isOpened():
    success, image = cap.read()
    if not success: break

    image = cv2.flip(image, 1)
    results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            eye_gap = (face_landmarks.landmark[145].y - face_landmarks.landmark[159].y) * 100
            head_tilt = (face_landmarks.landmark[152].y - face_landmarks.landmark[4].y) * 100

            # မျက်လုံးမှိတ်ခြင်း သို့မဟုတ် ခေါင်းငိုက်ခြင်း စစ်ဆေးခြင်း
            if eye_gap < 1.0 or head_tilt < HEAD_SENSITIVITY:
                if not is_drowsy:
                    is_drowsy = True
                    drowsy_start_time = time.time()

                elapsed_time = time.time() - drowsy_start_time
                if elapsed_time >= ALERT_WAIT_TIME:
                    status = "!!! WAKE UP !!!"
                    color = (0, 0, 255)
                    # အသံဖိုင်ကို တိုက်ရိုက်ခေါ်ခြင်း
                    winsound.PlaySound(r"D:\C1\alarm.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)
                else:
                    status = f"Alert in: {int(ALERT_WAIT_TIME - elapsed_time)}s"
                    color = (0, 165, 255)
            else:
                is_drowsy = False
                status = "Active"
                color = (0, 255, 0)
                winsound.PlaySound(None, winsound.SND_PURGE)

            cv2.putText(image, status, (30, 60), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
            # Drawing Spec Error ရှင်းပြီးသား
            mp_drawing.draw_landmarks(image, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                                      mp_drawing.DrawingSpec(color=color, thickness=1, circle_radius=1),
                                      mp_drawing.DrawingSpec(color=color, thickness=1))

    cv2.imshow('Drowsiness System', image)
    if cv2.waitKey(5) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()