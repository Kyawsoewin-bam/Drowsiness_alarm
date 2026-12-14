import cv2
import mediapipe as mp
import winsound
import time  # အချိန်တိုင်းရန်အတွက် ထည့်ပါ

# ၁။ Mediapipe စတင်ခြင်း
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# --- Timer အတွက် variable များ ---
drowsy_start_time = 0
is_drowsy = False
ALERT_WAIT_TIME = 5  # ၅ စက္ကန့် စောင့်ရန် သတ်မှတ်ချက်

while cap.isOpened():
    success, image = cap.read()
    if not success: break

    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # မျက်လုံးမှိတ်မှု စစ်ဆေးခြင်း
            eye_top = face_landmarks.landmark[159].y
            eye_bottom = face_landmarks.landmark[145].y
            eye_gap = (eye_bottom - eye_top) * 100

            # ခေါင်းငိုက်မှု စစ်ဆေးခြင်း
            head_tilt = (face_landmarks.landmark[152].y - face_landmarks.landmark[4].y) * 100

            # --- Timer Logic အသစ် ---
            # မျက်လုံးမှိတ်ထားရင် သို့မဟုတ် ခေါင်းငိုက်နေရင်
            if eye_gap < 1.0 or head_tilt < 7.5:
                if not is_drowsy:
                    is_drowsy = True
                    drowsy_start_time = time.time()  # စမှိတ်တဲ့ အချိန်ကို မှတ်သားသည်

                # မှိတ်ထားတဲ့ ကြာချိန်ကို တွက်သည်
                elapsed_time = time.time() - drowsy_start_time

                if elapsed_time >= ALERT_WAIT_TIME:
                    status = f"!!! WARNING: {int(elapsed_time)}s !!!"
                    color = (0, 0, 255)
                    winsound.Beep(1000, 200)
                else:
                    status = f"Closing: {int(elapsed_time)}s"
                    color = (0, 165, 255)  # လိမ္မော်ရောင် (သတိပေးစ)
            else:
                is_drowsy = False
                status = "Normal"
                color = (0, 255, 0)

            cv2.putText(image, status, (30, 60), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)
            mp_drawing.draw_landmarks(image, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                                      landmark_drawing_spec=None,
                                      connection_drawing_spec=mp_drawing.DrawingSpec(color=color, thickness=1))

    cv2.imshow('Drowsiness Timer System', image)
    if cv2.waitKey(5) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()