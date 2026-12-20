"""Predict the plant disease for a single leaf image using the trained model.

Usage: python predict.py path/to/leaf.jpg
"""
import sys
import json

import cv2
import numpy as np
from tensorflow import keras

IMG_SIZE = 128


def predict(image_path, model_path="plant_disease_model.keras", classes_path="class_names.json"):
    model = keras.models.load_model(model_path)
    with open(classes_path) as f:
        class_names = json.load(f)

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype("float32")

    probs = model.predict(np.expand_dims(img, 0), verbose=0)[0]
    top3 = probs.argsort()[-3:][::-1]
    for i in top3:
        plant, disease = class_names[i].split("___")
        print(f"{plant:<20} {disease.replace('_', ' '):<35} {probs[i] * 100:6.2f}%")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/leaf.jpg")
        sys.exit(1)
    predict(sys.argv[1])
