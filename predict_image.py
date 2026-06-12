import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("cat_dog_model.keras")

path = input("Enter image path: ")

img = tf.keras.utils.load_img(
    path,
    target_size=(128,128)
)

img_array = tf.keras.utils.img_to_array(img)

img_array = tf.expand_dims(img_array, 0)

prediction = model.predict(img_array, verbose=0)

score = float(prediction[0][0])

print("Raw Score:", score)

if score > 0.5:
    print("DOG")
else:
    print("CAT")