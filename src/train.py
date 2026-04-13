import tensorflow as tf
from tensorflow.keras import layers, models
import os

DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# =========================
# LOAD DATASET (FIXED + CONTROLLED)
# =========================
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# =========================
# PRINT CLASS ORDER (VERY IMPORTANT)
# =========================
class_names = train_ds.class_names
print("🔥 CLASS ORDER USED IN TRAINING:", class_names)

# =========================
# NORMALIZATION
# =========================
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# =========================
# SIMPLE BUT STABLE MODEL
# =========================
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(2, activation='softmax')
])

# =========================
# COMPILE
# =========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8
)

# =========================
# SAVE MODEL + CLASS ORDER
# =========================
os.makedirs("models", exist_ok=True)
model.save("models/medical_model.h5")

# SAVE CLASS ORDER (VERY IMPORTANT FIX)
with open("models/classes.txt", "w") as f:
    for c in class_names:
        f.write(c + "\n")

print("✅ MODEL TRAINED CORRECTLY")