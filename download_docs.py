import os
import requests
from bs4 import BeautifulSoup

os.makedirs("data/raw", exist_ok=True)

pages = [
    ("https://en.wikipedia.org/wiki/Information_retrieval", "ir.txt"),
    ("https://en.wikipedia.org/wiki/Vector_space_model", "vsm.txt"),
    ("https://en.wikipedia.org/wiki/Okapi_BM25", "bm25.txt"),
    ("https://en.wikipedia.org/wiki/Semantic_search", "semantic.txt"),
    ("https://en.wikipedia.org/wiki/Retrieval-augmented_generation", "rag.txt"),
]

headers = {"User-Agent": "StudentHybridRAG/1.0"}

for url, filename in pages:
    print("getting", filename)
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    box = soup.find("div", {"id": "mw-content-text"})
    paras = box.find_all("p") if box else []
    text = "\n".join(p.get_text(" ", strip=True) for p in paras if p.get_text(strip=True))
    out = os.path.join("data", "raw", filename)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", out)

docs_dir = "documents"
if os.path.isdir(docs_dir):
    for name in os.listdir(docs_dir):
        if name.endswith(".txt"):
            src = os.path.join(docs_dir, name)
            dst = os.path.join("data", "raw", name)
            with open(src, "r", encoding="utf-8") as f:
                text = f.read()
            with open(dst, "w", encoding="utf-8") as f:
                f.write(text)
            print("copied local doc", name)

print("finished downloading")
