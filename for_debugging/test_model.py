import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("cat_dog_model.keras")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    image_size=(128,128),
    batch_size=32,
    shuffle=False
)

loss, acc = model.evaluate(test_ds)

print("Dataset Accuracy:", acc)