import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import os

# =========================
# LOAD MODEL
# =========================
model = load_model("models/medical_model.h5")

# =========================
# LOAD CLASS LABELS (CRITICAL FIX)
# =========================
class_file = "models/classes.txt"

if os.path.exists(class_file):
    with open(class_file, "r") as f:
        class_names = [line.strip() for line in f.readlines()]
else:
    class_names = ["NORMAL", "PNEUMONIA"]  # fallback

# =========================
# UI SETUP
# =========================
st.set_page_config(page_title="AI Medical Image Analysis", layout="centered")

st.title("🏥 AI-Powered Medical Image Analysis System")
st.write("Upload Chest X-ray → Get Prediction")

# =========================
# UPLOAD IMAGE
# =========================
uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    # Load image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    # =========================
    # PREPROCESSING (MUST MATCH TRAINING)
    # =========================
    image = image.convert("RGB")
    img = np.array(image)
    img = cv2.resize(img, (224, 224))

    # IMPORTANT: same as training (Rescaling 1./255)
    img = img.astype("float32") / 255.0

    # Add batch dimension
    img_input = np.expand_dims(img, axis=0)

    # =========================
    # PREDICTION
    # =========================
    prediction = model.predict(img_input, verbose=0)[0]

    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    predicted_class = class_names[predicted_index]

    # =========================
    # OUTPUT
    # =========================
    st.markdown("## 🧠 Prediction Result")

    if predicted_class == "PNEUMONIA":
        st.error(f"🔴 {predicted_class}")
    else:
        st.success(f"🟢 {predicted_class}")

    st.write(f"Confidence: {confidence:.2f}%")

    # =========================
    # DEBUG SECTION (IMPORTANT)
    # =========================
    st.write("Raw Model Output:", prediction)
    st.write("Class Mapping:", class_names)
    st.write("Predicted Index:", predicted_index)
   