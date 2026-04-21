import os
import faiss
import numpy as np
import pickle
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# ----------------------------
# CONFIG
# ----------------------------
INDEX_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/indexing"
IMAGE_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/raw/Images"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K = 5


# ----------------------------
# LOAD MODEL
# ----------------------------
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()


# ----------------------------
# LOAD INDEXES + METADATA
# ----------------------------
def load_resources():
    image_index = faiss.read_index(os.path.join(INDEX_DIR, "image_index.faiss"))
    caption_index = faiss.read_index(os.path.join(INDEX_DIR, "caption_index.faiss"))

    with open(os.path.join(INDEX_DIR, "image_ids.pkl"), "rb") as f:
        image_ids = pickle.load(f)

    with open(os.path.join(INDEX_DIR, "caption_to_image.pkl"), "rb") as f:
        caption_to_image = pickle.load(f)

    return image_index, caption_index, image_ids, caption_to_image


image_index, caption_index, image_ids, caption_to_image = load_resources()


# ----------------------------
# ENCODERS
# ----------------------------
def encode_text(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        feats = model.get_text_features(**inputs)

    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output

    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


def encode_image(image_path):
    with Image.open(image_path) as img:
        img = img.convert("RGB")

    inputs = processor(images=img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        feats = model.get_image_features(**inputs)

    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output

    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


# ----------------------------
# SEARCH FUNCTIONS
# ----------------------------
def search_by_text(query, top_k=TOP_K):
    query_vec = encode_text(query)

    distances, indices = caption_index.search(query_vec, top_k)

    results = []
    for idx in indices[0]:
        img_name = caption_to_image[idx]
        results.append(os.path.join(IMAGE_DIR, img_name))

    return results


def search_by_image(image_path, top_k=TOP_K):
    query_vec = encode_image(image_path)

    distances, indices = image_index.search(query_vec, top_k)

    results = []
    for idx in indices[0]:
        img_name = image_ids[idx]
        results.append(os.path.join(IMAGE_DIR, img_name))

    return results


def hybrid_search(query, top_k=5, alpha=0.6):
    query_vec = encode_text(query)

    # Search both indexes
    cap_scores, cap_indices = caption_index.search(query_vec, top_k)
    img_scores, img_indices = image_index.search(query_vec, top_k)

    score_dict = {}

    # Caption results
    for score, idx in zip(cap_scores[0], cap_indices[0]):
        img = caption_to_image[idx]
        score_dict[img] = score_dict.get(img, 0) + alpha * score

    # Image results
    for score, idx in zip(img_scores[0], img_indices[0]):
        img = image_ids[idx]
        score_dict[img] = score_dict.get(img, 0) + (1 - alpha) * score

    # Sort
    sorted_results = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)

    return [os.path.join(IMAGE_DIR, img) for img, _ in sorted_results[:top_k]]


# ----------------------------
# TEST
# ----------------------------
if __name__ == "__main__":
    print("\n🔍 TEXT SEARCH")
    results = search_by_text("a dog running")
    for r in results:
        print(r)

    print("\n🖼 IMAGE SEARCH")
    sample_image = results[0]
    results = search_by_image(sample_image)
    for r in results:
        print(r)