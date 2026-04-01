import cv2
import numpy as np
import pandas as pd
from datetime import datetime

# Initialize face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer.yml')

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Student names (ID mapped)
names = ['None', 'Siri', 'Student2', 'Student3']

# Start camera
cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

def mark_attendance(name):
    try:
        df = pd.read_csv('attendance.csv')
    except:
        df = pd.DataFrame(columns=['Name', 'Time'])

    if name not in df['Name'].values:
        now = datetime.now()
        time = now.strftime('%H:%M:%S')
        df.loc[len(df)] = [name, time]
        df.to_csv('attendance.csv', index=False)

print("\n[INFO] Starting Attendance System...")
print("[INFO] Press 'q' to exit\n")

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(100, 100),
    )

    for (x, y, w, h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 100:
            name = names[id]
            mark_attendance(name)
            confidence_text = "  {0}%".format(round(100 - confidence))
        else:
            name = "Unknown"
            confidence_text = "  {0}%".format(round(100 - confidence))

        cv2.rectangle(img, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(img, str(name), (x+5,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(img, str(confidence_text), (x+5,y+h-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 1)

    cv2.imshow('Attendance System', img)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
