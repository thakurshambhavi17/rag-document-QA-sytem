# src/03_retriever.py
import numpy as np

def retrieve(query: str, index, embed_model, k: int = 5):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = index.index.search(q_emb, k)
    scores = D[0].tolist()
    idxs = I[0].tolist()
    results = []
    for score, idx in zip(scores, idxs):
        if idx < 0:
            continue
        md = index.id_map[idx]
        results.append({"score": float(score), "id": md.get("id"), "text": md.get("text")})
    return results
# src/03_retriever.py
import numpy as np

def retrieve(query: str, index, embed_model, k: int = 5):
    q_emb = embed_model.encode([query], convert_to_numpy=True)
    q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-10)
    D, I = index.index.search(q_emb, k)
    scores = D[0].tolist()
    idxs = I[0].tolist()
    results = []
    for score, idx in zip(scores, idxs):
        if idx < 0:
            continue
        md = index.id_map[idx]
        results.append({"score": float(score), "id": md.get("id"), "text": md.get("text")})
    return results
