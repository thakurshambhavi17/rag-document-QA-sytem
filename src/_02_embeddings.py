# src/_02_embeddings.py
# (only include/replace the FaissIndex class and build_index function if needed)

from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
import os
from typing import List, Dict

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class FaissIndex:
    def __init__(self, dim: int):
        # IndexFlatIP expects normalized vectors for cosine via inner-product
        self.index = faiss.IndexFlatIP(dim)
        self.id_map: List[Dict] = []  # metadata list aligned with index positions

    def add(self, vectors: np.ndarray, metadatas: List[Dict]):
        self.index.add(vectors)
        self.id_map.extend(metadatas)

    def save(self, prefix: str):
        """Save faiss index and metadata. prefix is path without extension, e.g. 'saved/index_v1'"""
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        faiss.write_index(self.index, prefix + ".index")
        with open(prefix + ".meta", "wb") as f:
            pickle.dump(self.id_map, f)

    @classmethod
    def load(cls, prefix: str):
        """Load index and metadata previously saved with save(prefix)."""
        with open(prefix + ".meta", "rb") as f:
            id_map = pickle.load(f)
        idx = faiss.read_index(prefix + ".index")
        # determine dim
        dim = idx.d if hasattr(idx, "d") else None
        inst = cls(dim=dim if dim is not None else 0)
        inst.index = idx
        inst.id_map = id_map
        return inst

def build_index(chunks: List[Dict], model_name=EMBED_MODEL):
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    emb = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    # normalize for cosine similarity when using inner-product index
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / (norms + 1e-10)
    dim = emb.shape[1]
    idx = FaissIndex(dim)
    idx.add(emb, chunks)
    return idx, model
