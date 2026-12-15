import os
import pickle
import re

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from fusion import reciprocal_rank_fusion

load_dotenv()

TOP_N = 8
FINAL_K = 4
MODEL_NAME = "llama-3.3-70b-versatile"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_retrieve(question, bm25, n=TOP_N):
    scores = bm25.get_scores(tokenize(question))
    idxs = np.argsort(scores)[::-1][:n]
    return [int(i) for i in idxs if scores[i] > 0]


def dense_retrieve(question, model, index, n=TOP_N):
    q = model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)
    scores, idxs = index.search(q, n)
    out = []
    for score, i in zip(scores[0], idxs[0]):
        if i >= 0:
            out.append(int(i))
    return out


def hybrid_retrieve(question, model, index, bm25, chunks, final_k=FINAL_K):
    bm25_ids = bm25_retrieve(question, bm25)
    dense_ids = dense_retrieve(question, model, index)
    fused = reciprocal_rank_fusion([bm25_ids, dense_ids])
    results = []
    for doc_id, score in fused[:final_k]:
        item = chunks[doc_id].copy()
        item["rrf_score"] = float(score)
        item["id"] = doc_id
        results.append(item)
    return results, bm25_ids, dense_ids


def make_prompt(question, contexts):
    ctx = "\n\n".join(
        f"[{i+1}] ({c['source']}) {c['text']}" for i, c in enumerate(contexts)
    )
    return (
        "Answer using the given context only. "
        "If its not there say you are not sure.\n\n"
        f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    )


def ask(question):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("add GROQ_API_KEY in .env file")

    index = faiss.read_index("data/dense.faiss")
    with open("data/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    with open("data/bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    contexts, bm25_ids, dense_ids = hybrid_retrieve(question, model, index, bm25, chunks)

    print("BM25 top ids:", bm25_ids)
    print("Dense top ids:", dense_ids)
    print("\nFused chunks:")
    for i, c in enumerate(contexts, 1):
        print(f"{i}. id={c['id']} source={c['source']} rrf={c['rrf_score']:.4f}")
        print(c["text"][:160] + "...")
        print()

    client = Groq(api_key=key)
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": make_prompt(question, contexts)}],
        temperature=0.2,
    )
    answer = resp.choices[0].message.content
    print("Answer:")
    print(answer)
    return answer


if __name__ == "__main__":
    q = input("Question: ").strip()
    if not q:
        q = "What is BM25 and how is it used in retrieval?"
        print("default:", q)
    ask(q)
