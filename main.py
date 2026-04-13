import os
from src.predict import predict_image

image_path = "test.jpg"

# 🔥 safety check
if not os.path.exists(image_path):
    print("❌ ERROR: test.jpg not found in project folder")
    print("👉 Please add an image named test.jpg")
else:
    result = predict_image(image_path)
    print("\n===================")
    print("PREDICTION:", result)
    print("===================\n")