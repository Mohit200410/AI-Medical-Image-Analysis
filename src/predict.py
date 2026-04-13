import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("models/medical_model.h5")

def predict_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)

    classes = ["NORMAL", "PNEUMONIA"]

    return classes[np.argmax(pred)]