import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical


dataset_path = "dataset/"
image_size = (100, 100)

labels = []
images = []
label_map = {}

people = sorted(os.listdir(dataset_path))

for i in range(len(people)):
    label_map[i] = people[i]

for label, person_name in enumerate(people):
    person_path = os.path.join(dataset_path, person_name)

    if os.path.isdir(person_path):
        # label_map[label] = person_name

        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)

            image = cv2.imread(image_path)
            image = cv2.resize(image, image_size)

            images.append(image)
            labels.append(label)

images = np.array(images) / 255.0
labels = to_categorical(labels, num_classes=len(label_map))

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

np.save("label_map.npy", label_map)



# cnn model

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),

    Dense(len(label_map), activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

#  Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True 
)

datagen.fit(X_train)

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=20,
    validation_data=(X_test, y_test)
)

model.save("face_model.h5")

