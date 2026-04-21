import os
import faiss
import pickle
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel


# CONFIG
INDEX_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/backend/indexing"
IMAGE_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/backend/data/raw/Images"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# LOAD MODEL
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()

# LOAD INDEXES
image_index = faiss.read_index(os.path.join(INDEX_DIR, "image_index.faiss"))
caption_index = faiss.read_index(os.path.join(INDEX_DIR, "caption_index.faiss"))

with open(os.path.join(INDEX_DIR, "image_ids.pkl"), "rb") as f:
    image_ids = pickle.load(f)

with open(os.path.join(INDEX_DIR, "caption_to_image.pkl"), "rb") as f:
    caption_to_image = pickle.load(f)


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


def encode_image(file):
    img = Image.open(file).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        feats = model.get_image_features(**inputs)

    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output

    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


# ----------------------------
# SEARCH METHODS
# ----------------------------
def text_search(query, top_k=5):
    vec = encode_text(query)
    _, indices = caption_index.search(vec, top_k)

    results = []
    for idx in indices[0]:
        img = caption_to_image[idx]
        results.append(os.path.join(IMAGE_DIR, img))

    return list(dict.fromkeys(results))[:top_k]


def image_search(file, top_k=5):
    vec = encode_image(file)
    _, indices = image_index.search(vec, top_k)

    return [os.path.join(IMAGE_DIR, image_ids[idx]) for idx in indices[0]]


def hybrid_search(query, top_k=5, alpha=0.6):
    vec = encode_text(query)

    cap_scores, cap_indices = caption_index.search(vec, top_k)
    img_scores, img_indices = image_index.search(vec, top_k)

    score_dict = {}

    for score, idx in zip(cap_scores[0], cap_indices[0]):
        img = caption_to_image[idx]
        score_dict[img] = score_dict.get(img, 0) + alpha * score

    for score, idx in zip(img_scores[0], img_indices[0]):
        img = image_ids[idx]
        score_dict[img] = score_dict.get(img, 0) + (1 - alpha) * score

    sorted_results = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)

    return [os.path.join(IMAGE_DIR, img) for img, _ in sorted_results[:top_k]]