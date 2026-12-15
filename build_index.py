import json
import os
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from chunking import load_documents, make_chunks


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def main():
    docs = load_documents()
    chunks = make_chunks(docs)
    print("chunks:", len(chunks))

    tokenized = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    emb = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    emb = np.array(emb).astype("float32")

    index = faiss.IndexFlatIP(emb.shape[1])
    faiss.normalize_L2(emb)
    index.add(emb)

    os.makedirs("data", exist_ok=True)
    faiss.write_index(index, "data/dense.faiss")

    with open("data/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    with open("data/bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open("data/meta.json", "w", encoding="utf-8") as f:
        json.dump({"chunks": len(chunks), "dim": int(emb.shape[1])}, f, indent=2)

    print("dense + bm25 indexes ready")


if __name__ == "__main__":
    main()
