import cv2
import os

name = input("Enter the person's name: ")
folder_path = f"dataset/{name}"
os.makedirs(folder_path, exist_ok=True)

cam = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        break

    cv2.imshow("Capturing", frame)
    cv2.imwrite(f"{folder_path}/{count}.jpg", frame)
    count += 1

    if count == 100:
        break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()


