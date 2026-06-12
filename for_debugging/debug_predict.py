import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("cat_dog_model.keras")

image_path = input("Enter image path: ")

img = Image.open(image_path)
img = img.convert("RGB")
img = img.resize((128,128))

img_array = np.array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array, verbose=0)

print("\nPrediction Array:", prediction)
print("Prediction Shape:", prediction.shape)
print("Raw Value:", prediction[0][0])