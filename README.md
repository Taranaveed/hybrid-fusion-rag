# Hybrid Fusion RAG

Assignment 2 second RAG approach.

Uses BM25 + dense retrieval and combines them with RRF (reciprocal rank fusion), then answers with Groq.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Groq key.

## Run

```
python download_docs.py
python build_index.py
python query.py
```
