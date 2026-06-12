import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.image import load_img
from tensorflow.keras.preprocessing.image import img_to_array

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout

# ==========================
# CONFIGURATION
# ==========================

CSV_FILE = "cat_dog.csv"
IMAGE_FOLDER = "cat_dog"      # Change if your folder name is different
IMG_SIZE = 128

# ==========================
# LOAD CSV
# ==========================

df = pd.read_csv(CSV_FILE, header=None)

df.columns = ["filename", "label"]

print("Total rows in CSV:", len(df))

# ==========================
# LOAD IMAGES
# ==========================

images = []
labels = []

missing_count = 0

for index, row in df.iterrows():

    img_path = os.path.join(
        IMAGE_FOLDER,
        str(row["filename"])
    )

    if not os.path.exists(img_path):
        missing_count += 1
        continue

    try:

        img = load_img(
            img_path,
            target_size=(IMG_SIZE, IMG_SIZE)
        )

        img = img_to_array(img)

        img = img / 255.0

        images.append(img)

        labels.append(row["label"])

    except Exception as e:

        print("Error loading:", img_path)
        print(e)

print("\nMissing Images:", missing_count)
print("Loaded Images:", len(images))

# ==========================
# CHECK DATA
# ==========================

if len(images) == 0:

    print("\nNo images loaded!")
    print("Check IMAGE_FOLDER path.")
    exit()

X = np.array(images)

y = np.array(labels)

print("X Shape:", X.shape)
print("Y Shape:", y.shape)

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# CNN MODEL
# ==========================

model = Sequential([

    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(128,128,3)
    ),

    MaxPooling2D(),

    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(),

    Conv2D(
        128,
        (3,3),
        activation='relu'
    ),

    MaxPooling2D(),

    Flatten(),

    Dense(
        128,
        activation='relu'
    ),

    Dropout(0.5),

    Dense(
        1,
        activation='sigmoid'
    )

])

# ==========================
# COMPILE
# ==========================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# ==========================
# TRAIN
# ==========================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=32
)

# ==========================
# SAVE MODEL
# ==========================

model.save("cat_dog_model.h5")

print("\nModel Saved Successfully!")

# ==========================
# ACCURACY GRAPH
# ==========================

plt.figure(figsize=(8,5))

plt.plot(
    history.history['accuracy'],
    label='Train Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.title("Accuracy Graph")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.show()