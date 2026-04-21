import os
import csv
from PIL import Image
from tqdm import tqdm

# ----------------------------
# CONFIG
# ----------------------------
CAPTION_FILE = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/raw/captions.txt"
IMAGE_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/raw/Images"


# ----------------------------
# LOAD CAPTIONS (CSV-style TXT)
# ----------------------------
def load_captions():
    image_to_captions = {}

    with open(CAPTION_FILE, "r") as f:
        reader = csv.DictReader(f)

        for row in reader:
            img_name = row["image"]
            caption = row["caption"].strip().lower()

            # Skip empty captions
            if not caption:
                continue

            if img_name not in image_to_captions:
                image_to_captions[img_name] = []

            image_to_captions[img_name].append(caption)

    return image_to_captions


# ----------------------------
# VALIDATE IMAGES
# ----------------------------
def validate_images(image_to_captions):
    valid_data = {}

    for img_name, captions in tqdm(image_to_captions.items(), desc="Validating images"):
        img_path = os.path.join(IMAGE_DIR, img_name)

        # Check existenceFlickr8k_Dataset
        if not os.path.exists(img_path):
            continue

        # Check corruption
        try:
            Image.open(img_path).convert("RGB")
        except:
            continue

        # Remove duplicate captions
        captions = list(set(captions))

        valid_data[img_name] = captions

    return valid_data


# ----------------------------
# MAIN
# ----------------------------
import pickle

OUTPUT_PATH = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/processed/cleaned_data.pkl"
os.makedirs("/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/processed", exist_ok=True)

def main():
    print("Loading captions...")
    data = load_captions()

    print("Validating images...")
    data = validate_images(data)

    print(f"✅ Valid images: {len(data)}")
    total_captions = sum(len(v) for v in data.values())
    print(f"✅ Total captions: {total_captions}")

    # ✅ SAVE
    with open(OUTPUT_PATH, "wb") as f:
        pickle.dump(data, f)

    print(f"💾 Saved preprocessed data → {OUTPUT_PATH}")

    return data


if __name__ == "__main__":
    dataset = main()