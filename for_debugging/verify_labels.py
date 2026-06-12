import os

print("Cats Folder Samples:")
for f in os.listdir("dataset/cats")[:10]:
    print(f)

print("\nDogs Folder Samples:")
for f in os.listdir("dataset/dogs")[:10]:
    print(f)