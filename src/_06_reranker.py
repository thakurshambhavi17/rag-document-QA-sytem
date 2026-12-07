# src/_06_reranker.py
from sentence_transformers import CrossEncoder
from typing import List, Dict
import numpy as np

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

class Reranker:
    def __init__(self, model_name: str = RERANKER_MODEL, device: str = None):
        # CrossEncoder will pick GPU if available automatically
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        """
        candidates: list of dicts with at least {'id':..., 'text':...}
        returns: top_k candidates sorted by cross-encoder score (desc), each dict extended with 'rerank_score'
        """
        if not candidates:
            return []

        pairs = [[query, c['text']] for c in candidates]
        scores = self.model.predict(pairs)  # numpy array
        # attach scores and sort
        for c, s in zip(candidates, scores):
            c['rerank_score'] = float(s)
        sorted_cands = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)
        return sorted_cands[:top_k]
