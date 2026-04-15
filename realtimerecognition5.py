import cv2
import numpy as np
import tensorflow as tf
from attendances4 import mark_attendance

model = tf.keras.models.load_model("face_model.h5")
label_map = np.load("label_map.npy", allow_pickle=True).item()

video_capture = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        face = face / 255.0
        face = np.expand_dims(face, axis=0)

        predictions = model.predict(face)
        label = np.argmax(predictions)
        name = label_map[label]

        # ✅ Attendance mark karo
        mark_attendance(name)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()


