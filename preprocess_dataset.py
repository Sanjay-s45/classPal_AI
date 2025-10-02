import os
import cv2
import numpy as np

# Dataset path
DATASET_PATH = "dataset"

# Image size
IMG_SIZE = 48

# Output lists
data = []
labels = []

# Class mapping
class_map = {
    "confused": 0,
    "understood": 1
}

# Loop through main folders
for category in os.listdir(DATASET_PATH):
    category_path = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(category_path):
        continue

    label = class_map[category]

    # Loop through subfolders (emotions)
    for emotion in os.listdir(category_path):
        emotion_path = os.path.join(category_path, emotion)

        # Loop through image files
        for img_name in os.listdir(emotion_path):
            img_path = os.path.join(emotion_path, img_name)

            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                data.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error reading {img_path}: {e}")

# Convert to NumPy arrays
data = np.array(data) / 255.0  # Normalize pixel values
data = np.expand_dims(data, axis=-1)  # Add channel dimension
labels = np.array(labels)

# Save preprocessed data
np.save("data.npy", data)
np.save("labels.npy", labels)

print("✅ Preprocessing done!")
print(f"Total samples: {len(data)}")
