import os
import pickle
import numpy as np
import torch
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

# ----------------------------
# CONFIG
# ----------------------------
DATA_PATH = "data/processed/cleaned_data.pkl"
IMAGE_DIR = "data/raw/Images"
OUTPUT_DIR = "data/processed"

BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# LOAD CLIP
# ----------------------------
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()


# ----------------------------
# LOAD PREPROCESSED DATA
# ----------------------------
def load_data():
    with open(DATA_PATH, "rb") as f:
        data = pickle.load(f)
    return data


# ----------------------------
# IMAGE ENCODER
# ----------------------------
def encode_images(image_paths):
    embeddings = []

    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Encoding Images"):
        batch_paths = image_paths[i:i+BATCH_SIZE]
        images = []

        for path in batch_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))

        inputs = processor(images=images, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            feats = model.get_image_features(**inputs)

# 🔥 HANDLE BOTH CASES
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output

# Normalize
        feats = feats / feats.norm(dim=-1, keepdim=True)
        print(type(feats))
        embeddings.append(feats.cpu().numpy())

    return np.vstack(embeddings)


# ----------------------------
# TEXT ENCODER
# ----------------------------
def encode_captions(captions):
    embeddings = []

    for i in tqdm(range(0, len(captions), BATCH_SIZE), desc="Encoding Captions"):
        batch = captions[i:i+BATCH_SIZE]

        inputs = processor(
            text=batch,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(DEVICE)

        with torch.no_grad():
            feats = model.get_text_features(**inputs)

        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output

        feats = feats / feats.norm(dim=-1, keepdim=True)
        print(type(feats))
        embeddings.append(feats.cpu().numpy())

    return np.vstack(embeddings)


# ----------------------------
# MAIN PIPELINE
# ----------------------------
def main():
    print("Loading preprocessed dataset...")
    data = load_data()

    image_ids = []
    image_paths = []
    all_captions = []
    caption_to_image = []

    print("Preparing dataset...")

    for img_name, captions in data.items():
        img_path = os.path.join(IMAGE_DIR, img_name)

        image_ids.append(img_name)
        image_paths.append(img_path)

        for cap in captions:
            all_captions.append(cap)
            caption_to_image.append(img_name)

    print(f"Total images: {len(image_paths)}")
    print(f"Total captions: {len(all_captions)}")

    # ----------------------------
    # ENCODE
    # ----------------------------
    image_embeddings = encode_images(image_paths)
    caption_embeddings = encode_captions(all_captions)

    # ----------------------------
    # SAVE
    # ----------------------------
    print("Saving embeddings...")

    np.save(os.path.join(OUTPUT_DIR, "image_embeddings.npy"), image_embeddings)
    np.save(os.path.join(OUTPUT_DIR, "caption_embeddings.npy"), caption_embeddings)

    with open(os.path.join(OUTPUT_DIR, "image_ids.pkl"), "wb") as f:
        pickle.dump(image_ids, f)

    with open(os.path.join(OUTPUT_DIR, "caption_texts.pkl"), "wb") as f:
        pickle.dump(all_captions, f)

    with open(os.path.join(OUTPUT_DIR, "caption_to_image.pkl"), "wb") as f:
        pickle.dump(caption_to_image, f)

    print("✅ Embeddings generated successfully!")


if __name__ == "__main__":
    main()