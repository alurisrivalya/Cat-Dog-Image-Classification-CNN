import os
import shutil

source = "cat_dog"

os.makedirs("dataset/cats", exist_ok=True)
os.makedirs("dataset/dogs", exist_ok=True)

for file in os.listdir(source):

    path = os.path.join(source, file)

    if file.startswith("cat"):
        shutil.copy(
            path,
            "dataset/cats"
        )

    elif file.startswith("dog"):
        shutil.copy(
            path,
            "dataset/dogs"
        )

print("Dataset Organized Successfully")