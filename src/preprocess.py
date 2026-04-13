import cv2
import os
import numpy as np

IMG_SIZE = 224

def load_data(data_dir):
    X = []
    y = []

    categories = ["NORMAL", "PNEUMONIA"]

    for label, category in enumerate(categories):
        path = os.path.join(data_dir, category)

        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)

                img = cv2.imread(img_path)
                if img is None:
                    continue

                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

                # 🔥 FIX: convert to float32 (NOT float64)
                img = img.astype(np.float32) / 255.0

                X.append(img)
                y.append(label)

            except:
                pass

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print("Loaded images:", len(X))

    return X, y