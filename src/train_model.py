import os
import cv2
import pickle
import face_recognition

known_encodings = []
known_names = []

dataset_path = "dataset"

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        encodings = face_recognition.face_encodings(rgb)

        if len(encodings) > 0:
            known_encodings.append(encodings[0])
            known_names.append(person)

os.makedirs("encodings", exist_ok=True)

with open("encodings/face_encodings.pkl", "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print("Model Trained Successfully!")