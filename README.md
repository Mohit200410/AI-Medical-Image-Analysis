# 🏥 AI-Powered Medical Image Analysis System

---

## 📌 Overview

This project is an AI-based system designed to analyze Chest X-ray images and detect Pneumonia using Deep Learning.

It simulates real-world healthcare AI systems used in hospitals and diagnostic centers to assist doctors in faster and more accurate diagnosis.

---

## 🚀 Key Features

* 🧠 Deep Learning model for medical image classification
* 📊 Detects Pneumonia from Chest X-rays
* 🤖 CNN model built using TensorFlow/Keras
* 🌐 Streamlit web app for real-time prediction
* ⚡ Fast and accurate predictions
* 📈 Confidence score output

---

## 🔄 System Workflow

```
Image Upload → Preprocessing → Model Prediction → Classification → Result Display
```

---

## 🧠 Tech Stack

| Category         | Tools Used        |
| ---------------- | ----------------- |
| Programming      | Python            |
| Deep Learning    | TensorFlow, Keras |
| Image Processing | OpenCV, PIL       |
| Data Handling    | NumPy             |
| UI Dashboard     | Streamlit         |
| Version Control  | Git & GitHub      |

---

## 🤖 Model Details

* Model: Convolutional Neural Network (CNN)
* Input: Chest X-ray Images
* Classes:

  * NORMAL
  * PNEUMONIA
* Image Size: 224 × 224
* Preprocessing:

  * Resize
  * Normalization
  * RGB conversion

---

## 📊 Output

* Predicted Class (NORMAL / PNEUMONIA)
* Confidence Score (%)
* Real-time result display

---

## 🖥️ Run the Project

```bash
python src/train.py
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

## 📁 Project Structure

```
AI-Medical-Image-Analysis/
│
├── data/
│   ├── NORMAL/
│   ├── PNEUMONIA/
│
├── models/
├── src/
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

---

## 📸 Results

### 🟢 NORMAL Prediction

![Normal](images/normal.png)

### 🔴 PNEUMONIA Prediction

![Pneumonia](images/pneumonia.png)

---

## 🎯 Conclusion

This project demonstrates how AI can assist in medical diagnosis by analyzing X-ray images and detecting diseases like Pneumonia.

It showcases:

* Deep Learning implementation
* Image processing pipeline
* Real-time AI deployment using Streamlit

---

## 👩‍💻 Author

**Yusra Sheikh**

---

⭐ If you like this project, give it a star!

