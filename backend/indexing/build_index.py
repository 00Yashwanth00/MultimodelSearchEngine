import os
import faiss
import numpy as np
import pickle

# ----------------------------
# CONFIG
# ----------------------------
DATA_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/data/processed"
INDEX_DIR = "/home/yashwanth-r/SixthSem/AIR/MultimodelSearchEngine/indexing"

os.makedirs(INDEX_DIR, exist_ok=True)


# ----------------------------
# LOAD EMBEDDINGS
# ----------------------------
def load_embeddings():
    image_embeddings = np.load(os.path.join(DATA_DIR, "image_embeddings.npy"))
    caption_embeddings = np.load(os.path.join(DATA_DIR, "caption_embeddings.npy"))

    with open(os.path.join(DATA_DIR, "image_ids.pkl"), "rb") as f:
        image_ids = pickle.load(f)

    with open(os.path.join(DATA_DIR, "caption_to_image.pkl"), "rb") as f:
        caption_to_image = pickle.load(f)

    return image_embeddings, caption_embeddings, image_ids, caption_to_image


# ----------------------------
# BUILD FAISS INDEX
# ----------------------------
def build_index(embeddings, index_path):
    dim = embeddings.shape[1]

    # Inner Product (cosine similarity since normalized)
    index = faiss.IndexFlatIP(dim)

    index.add(embeddings)

    faiss.write_index(index, index_path)

    print(f"✅ Index saved → {index_path}")
    print(f"Total vectors: {index.ntotal}")


# ----------------------------
# MAIN
# ----------------------------
def main():
    print("Loading embeddings...")
    image_emb, caption_emb, image_ids, caption_to_image = load_embeddings()

    print("Building image index...")
    build_index(image_emb, os.path.join(INDEX_DIR, "image_index.faiss"))

    print("Building caption index...")
    build_index(caption_emb, os.path.join(INDEX_DIR, "caption_index.faiss"))

    # Save metadata
    with open(os.path.join(INDEX_DIR, "image_ids.pkl"), "wb") as f:
        pickle.dump(image_ids, f)

    with open(os.path.join(INDEX_DIR, "caption_to_image.pkl"), "wb") as f:
        pickle.dump(caption_to_image, f)

    print("✅ All indexes built successfully!")


if __name__ == "__main__":
    main()