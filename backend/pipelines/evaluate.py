import os
import pickle
import faiss
import torch
from transformers import CLIPProcessor, CLIPModel

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/processed"
INDEX_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/indexing"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TOP_K_VALUES = [1, 3, 5]
NUM_SAMPLES = 1000


# ----------------------------
# LOAD MODEL
# ----------------------------
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()


# ----------------------------
# LOAD DATA
# ----------------------------
def load_data():
    with open(os.path.join(DATA_DIR, "caption_texts.pkl"), "rb") as f:
        captions = pickle.load(f)

    with open(os.path.join(DATA_DIR, "caption_to_image.pkl"), "rb") as f:
        caption_to_image = pickle.load(f)

    with open(os.path.join(INDEX_DIR, "image_ids.pkl"), "rb") as f:
        image_ids = pickle.load(f)

    # Build image → captions mapping
    image_to_caption_indices = {}
    for idx, img in enumerate(caption_to_image):
        image_to_caption_indices.setdefault(img, []).append(idx)

    return captions, caption_to_image, image_ids, image_to_caption_indices


def load_indexes():
    image_index = faiss.read_index(os.path.join(INDEX_DIR, "image_index.faiss"))
    caption_index = faiss.read_index(os.path.join(INDEX_DIR, "caption_index.faiss"))
    return image_index, caption_index


# ----------------------------
# ENCODER
# ----------------------------
def encode_text(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        feats = model.get_text_features(**inputs)

    if not isinstance(feats, torch.Tensor):
        feats = feats.pooler_output

    feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.cpu().numpy()


# ----------------------------
# SEARCH FUNCTIONS
# ----------------------------
def search_caption_only(query_vec, caption_index, caption_to_image, k, exclude_indices):
    _, indices = caption_index.search(query_vec, k + len(exclude_indices))

    results = []
    for idx in indices[0]:
        if idx in exclude_indices:
            continue
        img = caption_to_image[idx]
        if img not in results:
            results.append(img)
        if len(results) == k:
            break

    return results


def search_image_only(query_vec, image_index, image_ids, k):
    _, indices = image_index.search(query_vec, k)
    return [image_ids[idx] for idx in indices[0]]


def search_hybrid(query_vec, image_index, caption_index, image_ids, caption_to_image, k, exclude_indices, alpha=0.6):
    cap_scores, cap_indices = caption_index.search(query_vec, k + len(exclude_indices))
    img_scores, img_indices = image_index.search(query_vec, k)

    score_dict = {}

    # Caption scores
    for score, idx in zip(cap_scores[0], cap_indices[0]):
        if idx in exclude_indices:
            continue
        img = caption_to_image[idx]
        score_dict[img] = score_dict.get(img, 0) + alpha * score

    # Image scores
    for score, idx in zip(img_scores[0], img_indices[0]):
        img = image_ids[idx]
        score_dict[img] = score_dict.get(img, 0) + (1 - alpha) * score

    sorted_results = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
    return [img for img, _ in sorted_results[:k]]


# ----------------------------
# EVALUATION
# ----------------------------
def evaluate():
    captions, caption_to_image, image_ids, image_to_caption_indices = load_data()
    image_index, caption_index = load_indexes()

    results = {
        "caption": {k: 0 for k in TOP_K_VALUES},
        "image": {k: 0 for k in TOP_K_VALUES},
        "hybrid": {k: 0 for k in TOP_K_VALUES},
    }

    image_list = list(image_to_caption_indices.keys())

    for i in range(min(NUM_SAMPLES, len(image_list))):
        img = image_list[i]
        caption_indices = image_to_caption_indices[img]

        # Pick one caption as query
        query_idx = caption_indices[0]
        query = captions[query_idx]

        # Exclude ALL captions of same image
        exclude_indices = {query_idx}

        query_vec = encode_text(query)

        for k in TOP_K_VALUES:
            cap_res = search_caption_only(query_vec, caption_index, caption_to_image, k, exclude_indices)
            img_res = search_image_only(query_vec, image_index, image_ids, k)
            hyb_res = search_hybrid(query_vec, image_index, caption_index, image_ids, caption_to_image, k, exclude_indices)

            if img in cap_res:
                results["caption"][k] += 1
            if img in img_res:
                results["image"][k] += 1
            if img in hyb_res:
                results["hybrid"][k] += 1

    # Normalize
    total = min(NUM_SAMPLES, len(image_list))
    for method in results:
        for k in TOP_K_VALUES:
            results[method][k] /= total

    return results


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":
    print("Evaluating (NO leakage)...\n")

    res = evaluate()

    for method in res:
        print(f"\n🔹 {method.upper()} SEARCH")
        for k, val in res[method].items():
            print(f"Precision@{k}: {val:.4f}")