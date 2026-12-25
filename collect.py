import cv2, os

name = input("Name: ").strip()
kind = input("train or test: ").strip()
folder = f"photos/{kind}/{name}"
os.makedirs(folder, exist_ok=True)

cam = cv2.VideoCapture(0)
count = len(os.listdir(folder))
while True:
    ok, frame = cam.read()
    if not ok:
        break
    view = frame.copy()
    cv2.putText(view, f"Saved: {count}  SPACE=save  q=quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Collect", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        cv2.imwrite(f"{folder}/{count}.jpg", frame)
        count += 1
    elif key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()