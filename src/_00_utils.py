# src/00_utils.py
import os, json
from typing import List
def read_text_files(folder: str) -> List[dict]:
    docs = []
    for fname in sorted(os.listdir(folder)):
        if fname.endswith(".txt"):
            path = os.path.join(folder, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            docs.append({"id": fname, "text": text})
    return docs
