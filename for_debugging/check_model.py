import tensorflow as tf

model = tf.keras.models.load_model("cat_dog_model.keras")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    image_size=(128,128),
    batch_size=32,
    shuffle=False
)

for images, labels in test_ds.take(1):

    predictions = model.predict(images, verbose=0)

    for i in range(32):

        print(
            f"Actual={labels[i].numpy()}",
            f"Predicted={predictions[i][0]:.4f}"
        )
        

ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    image_size=(128,128),
    batch_size=32
)

print(ds.class_names)