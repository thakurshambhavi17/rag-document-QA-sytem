# RAG-Based Document Question Answering System

**Python • FAISS • Sentence-Transformers • Cross-Encoder • FLAN-T5**

A Retrieval-Augmented Generation (RAG) pipeline that answers questions over a document collection using dense retrieval, reranking, and a generation + deterministic fallback strategy to avoid hallucinations.

## Features
- Dense embeddings with `sentence-transformers` + FAISS index for fast vector search.
- Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) for improved passage quality.
- Generator with FLAN-T5 (local) for fluent answers.
- Generator validation layer: ensures generator cites retrieved passages.
- Deterministic extractor fallback for exact facts (dates, warranty, retention).
- Save/load FAISS index for fast repeated runs.
- CLI interface to query the system.

## Quickstart (local)
```bash
git clone <your-repo>
cd rag-project
python -m venv venv
source venv/bin/activate   # or venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt

# create sample docs (optional)
python create_sample_data.py

# first run builds index (downloads small models)
python run_demo_final.py "What is the company's data retention policy?"

# subsequent runs are fast (loads saved index)
python run_demo_final.py "What is the warranty period for Model X200?"

rag-project/
├─ data/docs/                # sample .txt docs
├─ saved/                    # saved FAISS index (ignored)
├─ src/
│  ├─ _00_utils.py
│  ├─ _01_preprocess.py
│  ├─ _02_embeddings.py
│  ├─ _03_retriever.py
│  ├─ _04_generator.py
│  ├─ _06_reranker.py
│  └─ _05_eval.py (optional)
├─ run_demo_final.py
├─ requirements.txt
└─ README.md
