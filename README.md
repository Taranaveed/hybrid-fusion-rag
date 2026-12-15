# Hybrid Fusion RAG

Second RAG implementation for Assignment 2.

This one is different from naive RAG because it uses **two retrievers** and merges the rankings.

## Approach

1. Download wikipedia pages about IR, BM25, semantic search, RAG etc.
2. Chunk the text
3. Build:
   - BM25 lexical index (`rank_bm25`)
   - Dense vector index (FAISS + MiniLM embeddings)
4. For a question:
   - get top docs from BM25
   - get top docs from dense search
   - fuse ranks with Reciprocal Rank Fusion (RRF)
5. Pass fused context to Groq and generate the answer

So this is Hybrid Retrieval + RRF Fusion RAG.

## Why its different from naive RAG

Naive RAG only does dense vector search.
This project does keyword search + vector search together, then fuses them.

## Dependencies

Listed in `requirements.txt`

- groq
- python-dotenv
- sentence-transformers
- faiss-cpu
- numpy
- requests
- beautifulsoup4
- rank-bm25
- streamlit

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Make a `.env` file (copy from `.env.example`):

```
GROQ_API_KEY=paste_your_key
```

## How to run

```
python download_docs.py
python build_index.py
python query.py
```

Dashboard (browser UI):

```
streamlit run app.py
```

Example questions:
- What is BM25?
- Explain retrieval augmented generation
- What is NeRF?
- What is positional encoding in NeRF?

## Files

- `download_docs.py` - sample docs from internet + local documents/
- `documents/nerf.txt` - custom NeRF document
- `chunking.py` - split docs into chunks
- `fusion.py` - RRF score merging
- `build_index.py` - build bm25 + dense indexes
- `query.py` - hybrid retrieve + generate
- `app.py` - streamlit dashboard
