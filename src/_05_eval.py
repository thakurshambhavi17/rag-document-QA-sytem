# src/05_eval.py
from sklearn.metrics import precision_score
import numpy as np

def precision_at_k_from_test(test_examples, index, embed_model, k=5):
    scores = []
    for ex in test_examples:
        q = ex["question"]
        relevant = ex["relevant_ids"]   # list of chunk ids that are correct
        retrieved = retrieve(q, index, embed_model, k)
        retrieved_ids = [r["id"] for r in retrieved]
        p = sum(1 for i in retrieved_ids if i in relevant)/k
        scores.append(p)
    return np.mean(scores)
