import cv2
import mediapipe as mp
import winsound  # Windows အတွက် အချက်ပေးသံ

# ၁။ Mediapipe စတင်ခြင်း
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success: break

    image = cv2.flip(image, 1)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # --- (က) ခေါင်းငိုက်မှုကို စစ်ဆေးခြင်း ---
            # နှာခေါင်း (4) နဲ့ မေးစေ့ (152) အကွာအဝေးကို ယူပါတယ်
            nose = face_landmarks.landmark[4]
            chin = face_landmarks.landmark[152]
            head_tilt = (chin.y - nose.y) * 100

            # --- (ခ) မျက်လုံးမှိတ်မှုကို စစ်ဆေးခြင်း ---
            # မျက်လုံးအပေါ်ခွံ (159) နဲ့ အောက်ခွံ (145) အကွာအဝေး
            eye_top = face_landmarks.landmark[159].y
            eye_bottom = face_landmarks.landmark[145].y
            eye_gap = (eye_bottom - eye_top) * 100

            # အခြေအနေ သတ်မှတ်ခြင်း
            status = "Normal"
            color = (0, 255, 0)  # အစိမ်းရောင်

            # --- (ဂ) အိပ်ငိုက်ခြင်း Logic ---
            # ခေါင်းငိုက်ကျလာရင် (head_tilt နည်းသွားရင်) သို့မဟုတ် မျက်လုံးမှိတ်ရင်
            if head_tilt < 6.0 or eye_gap < 2.0:
                status = "!!! DROWSY ALERT !!!"
                color = (0, 0, 255)  # အနီရောင်
                # အချက်ပေးသံမြည်ခြင်း (1000Hz, 200ms)
                winsound.Beep(1000, 200)

            # Screen ပေါ်မှာ စာသားပြခြင်း
            cv2.putText(image, status, (30, 60), cv2.FONT_HERSHEY_DUPLEX, 1.2, color, 2)

            # မျက်နှာပေါ်မှာ ဇကာကွက် ဆွဲသားခြင်း
            mp_drawing.draw_landmarks(image, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                                      landmark_drawing_spec=None,
                                      connection_drawing_spec=mp_drawing.DrawingSpec(color=color, thickness=1))

    cv2.imshow('Driver Drowsiness System', image)
    if cv2.waitKey(5) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()