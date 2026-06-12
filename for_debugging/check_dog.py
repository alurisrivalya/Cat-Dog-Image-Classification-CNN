import tensorflow as tf

model = tf.keras.models.load_model("cat_dog_model.keras")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    image_size=(128,128),
    batch_size=32,
    shuffle=False
)

found_dog = False

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    for i in range(len(labels)):

        if labels[i].numpy() == 1:   # dog

            print(
                "DOG IMAGE ->",
                "Actual:", labels[i].numpy(),
                "Predicted:", predictions[i][0]
            )

            found_dog = True
            break

    if found_dog:
        break