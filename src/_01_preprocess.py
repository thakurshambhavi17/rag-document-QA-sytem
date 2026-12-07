# src/01_preprocess.py
from typing import List
import math

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50):
    tokens = text.split()   # simple tokenisation by whitespace; replace with better tokeniser later
    chunks = []
    i = 0
    while i < len(tokens):
        chunk = tokens[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks
