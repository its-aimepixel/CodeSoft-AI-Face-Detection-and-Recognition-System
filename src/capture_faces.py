import cv2
import os

name = input("Enter your name: ")

path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

camera = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = camera.read()

    if not ret:
        break

    cv2.imshow("Capture Face", frame)

    key = cv2.waitKey(1)

    if key == ord('c'):
        count += 1
        cv2.imwrite(f"{path}/{count}.jpg", frame)
        print(f"Captured {count}")

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()