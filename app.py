import os
import pickle
import re

import torch
import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

from fusion import reciprocal_rank_fusion

load_dotenv()

TOP_N = 8
FINAL_K = 4
MODEL_NAME = "openai/gpt-oss-20b"

st.set_page_config(page_title="Hybrid Fusion RAG", layout="wide")
st.title("Hybrid Fusion RAG Dashboard")
st.caption("BM25 + dense retrieval fused with RRF, answers from Groq")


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


@st.cache_resource
def load_stuff():
    index = faiss.read_index("data/dense.faiss")
    with open("data/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    with open("data/bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, chunks, bm25, model


with st.sidebar:
    st.header("Settings")
    final_k = st.slider("Chunks to use", 2, 8, FINAL_K)
    st.write("Model:", MODEL_NAME)
    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY missing in .env")
    else:
        st.success("API key loaded")

try:
    index, chunks, bm25, embed_model = load_stuff()
    st.sidebar.write("Indexed chunks:", len(chunks))
except Exception:
    st.error("Index not found. Run download_docs.py then build_index.py first.")
    st.stop()

question = st.text_input("Ask a question", placeholder="e.g. What is NeRF?")
ask_btn = st.button("Ask", type="primary")

if ask_btn and question.strip():
    with st.spinner("Retrieving and generating..."):
        contexts, bm25_ids, dense_ids = hybrid_retrieve(
            question.strip(), embed_model, index, bm25, chunks, final_k=final_k
        )
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": make_prompt(question.strip(), contexts)}],
            temperature=0.2,
        )
        answer = resp.choices[0].message.content

    c1, c2, c3 = st.columns(3)
    c1.metric("BM25 hits", len(bm25_ids))
    c2.metric("Dense hits", len(dense_ids))
    c3.metric("Fused used", len(contexts))

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Retrieval")
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("BM25 top ids")
        st.code(str(bm25_ids))
    with col_b:
        st.write("Dense top ids")
        st.code(str(dense_ids))

    st.subheader("Fused chunks")
    for i, c in enumerate(contexts, 1):
        with st.expander(f"{i}. {c['source']} | id={c['id']} | rrf={c['rrf_score']:.4f}"):
            st.write(c["text"])

elif ask_btn:
    st.warning("Type a question first")
