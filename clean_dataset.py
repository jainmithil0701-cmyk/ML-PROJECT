import os
from PIL import Image

def clean_folder(folder):
    removed = 0

    for root, dirs, files in os.walk(folder):
        for file in files:
            path = os.path.join(root, file)

            try:
                img = Image.open(path)
                img.verify()  # check if valid
            except:
                os.remove(path)
                removed += 1

    print(f"Removed {removed} invalid images")

# Clean both folders
clean_folder("dataset/train")
clean_folder("dataset/test")

print("Cleaning done ✅")