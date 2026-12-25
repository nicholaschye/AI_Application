import cv2, os, csv
import numpy as np
from datetime import datetime

def log(name):
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    if os.path.exists("attendance.csv"):
        with open("attendance.csv") as f:
            if any(row[:2] == [name, today] for row in csv.reader(f)):
                return  # already logged today
    new = not os.path.exists("attendance.csv")
    with open("attendance.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["Student Name", "Date", "Time of Detection"])
        writer.writerow([name, today, now.strftime("%H:%M:%S")])
    print("Logged", name)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def find_faces(gray):
    return detector.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

# Train
faces, labels = [], []
names = sorted(os.listdir("photos/train"))
for label, name in enumerate(names):
    for file in os.listdir(f"photos/train/{name}"):
        gray = cv2.imread(f"photos/train/{name}/{file}", cv2.IMREAD_GRAYSCALE)
        for (x, y, w, h) in find_faces(gray)[:1]:
            faces.append(cv2.resize(gray[y:y+h, x:x+w], (200, 200)))
            labels.append(label)

print(f"Training on {len(faces)} faces: {names}")
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))

# Recognise live
cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for (x, y, w, h) in find_faces(gray):
        label, distance = model.predict(
            cv2.resize(gray[y:y+h, x:x+w], (200, 200)))
        name = names[label] if distance < 70 else "Unknown"
        if name != "Unknown":
            log(name)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} {distance:.0f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("LBPH - press q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()