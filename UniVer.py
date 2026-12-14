import cv2
import mediapipe as mp
import math
import winsound
from collections import deque

EAR_THRESHOLD = 0.23
MAR_THRESHOLD = 0.65
HEAD_THRESHOLD = 12
CONSEC_FRAMES = 15

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

alarm_on = False
eye_frames = 0
yawn_frames = 0
head_frames = 0

ear_buffer = deque(maxlen=5)

def euclidean(p1,p2):
    return math.sqrt((p1.x-p2.x)**2 + (p1.y-p2.y)**2)

def calculate_EAR(lm):
    p1,p2,p3,p4,p5,p6 = lm[33],lm[160],lm[158],lm[133],lm[153],lm[144]
    A=euclidean(p2,p6)
    B=euclidean(p3,p5)
    C=euclidean(p1,p4)
    return (A+B)/(2*C)

def calculate_MAR(lm):
    p1,p2,p3,p4 = lm[13],lm[14],lm[78],lm[308]
    A=euclidean(p1,p2)
    B=euclidean(p3,p4)
    return A/B

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status="ACTIVE"
    color=(0,255,0)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            lm = face_landmarks.landmark

            ear = calculate_EAR(lm)
            ear_buffer.append(ear)
            ear = sum(ear_buffer)/len(ear_buffer)

            mar = calculate_MAR(lm)
            head = (lm[152].y - lm[4].y)*100

            # -------- Eye detection --------
            if ear < EAR_THRESHOLD:
                eye_frames += 1
            else:
                eye_frames = 0

            # -------- Yawn detection --------
            if mar > MAR_THRESHOLD:
                yawn_frames += 1
            else:
                yawn_frames = 0

            # -------- Head tilt detection --------
            if head < HEAD_THRESHOLD:
                head_frames += 1
            else:
                head_frames = 0

            # -------- Decision --------
            if eye_frames > CONSEC_FRAMES or \
               yawn_frames > CONSEC_FRAMES or \
               head_frames > CONSEC_FRAMES:

                status="DROWSY ALERT!"
                color=(0,0,255)

                if not alarm_on:
                    winsound.PlaySound("alarm.wav",
                        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
                    alarm_on=True
            else:
                if alarm_on:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                    alarm_on=False

            mp_drawing.draw_landmarks(
                frame,face_landmarks,
                mp_face_mesh.FACEMESH_CONTOURS)

    cv2.putText(frame,status,(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1,color,2)

    cv2.imshow("Driver Drowsiness Detection",frame)

    if cv2.waitKey(5)&0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()