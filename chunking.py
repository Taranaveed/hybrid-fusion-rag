import os
import re


def load_documents(folder="data/raw"):
    docs = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".txt"):
            with open(os.path.join(folder, name), "r", encoding="utf-8") as f:
                text = f.read().strip()
            if len(text) > 50:
                docs.append({"source": name, "text": text})
    return docs


def split_text(text, size=450, overlap=70):
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    i = 0
    while i < len(text):
        part = text[i:i + size].strip()
        if part:
            chunks.append(part)
        if i + size >= len(text):
            break
        i = i + size - overlap
    return chunks


def make_chunks(docs, size=450, overlap=70):
    out = []
    for doc in docs:
        for idx, part in enumerate(split_text(doc["text"], size, overlap)):
            out.append({
                "source": doc["source"],
                "chunk_id": idx,
                "text": part
            })
    return out
