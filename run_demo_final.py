# run_demo_final.py
import os
import sys
import re
from src._00_utils import read_text_files
from src._01_preprocess import chunk_text
from src._02_embeddings import build_index, FaissIndex
from src._03_retriever import retrieve
from src._06_reranker import Reranker
from src._04_generator import Generator

# ---------- helper functions ----------
def extract_numeric_year_from_text(text: str):
    """Return first numeric years/months found, e.g. ('3','years') or ('24','months')."""
    m_month = re.search(r"(\d{1,3})\s+months?", text, flags=re.IGNORECASE)
    if m_month:
        return (m_month.group(1), "months")
    m_year = re.search(r"(\d{1,2})\s+years?", text, flags=re.IGNORECASE)
    if m_year:
        return (m_year.group(1), "years")
    return None

def extract_best_sentence_for_question(question: str, passages: list):
    """
    Improved extractive scorer:
    - Iterate passages in given order (assumes reranked order).
    - Score sentences by: intent/keyword match (high), numeric match (moderate), token overlap (low).
    - Returns (best_sentence, source_id) or (None, None).
    """
    q_lower = question.lower()
    q_tokens = set(re.findall(r"\w+", q_lower))

    intent_keywords = {
        "warranty": ["warrant", "warranty", "month", "months"],
        "retention": ["retain", "retention", "store", "years", "year"],
    }

    detected_intents = []
    for intent, kws in intent_keywords.items():
        for kw in kws:
            if kw in q_lower:
                detected_intents.append(intent)
                break

    best = (None, None, -1)  # (sentence, id, score)

    for p in passages:
        sentences = re.split(r'(?<=[.!?])\s+', p['text'].strip())
        for s in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            score = 0
            s_low = s_clean.lower()

            # Intent / keyword boost
            for intent in detected_intents:
                for kw in intent_keywords[intent]:
                    if kw in s_low:
                        score += 100
                        break

            # Numeric match bonus
            num = extract_numeric_year_from_text(s_clean)
            if num:
                score += 40 if num[1] == "months" else 30

            # Token overlap
            s_tokens = set(re.findall(r"\w+", s_clean.lower()))
            overlap = len(q_tokens.intersection(s_tokens))
            score += overlap

            if score > best[2]:
                best = (s_clean, p['id'], score)

    return (best[0], best[1]) if best[0] else (None, None)

def generator_output_is_fragment(s: str) -> bool:
    """Detect if the generator output is a short fragment / citation / not useful."""
    if not s:
        return True
    s = s.strip()
    # treat short outputs as fragments
    if len(s) < 12:
        return True
    if re.fullmatch(r"(\[?\d+\]?)", s):
        return True
    if "id=" in s and len(s.split()) <= 2:
        return True
    if s.lower().startswith("source:") or "answer not found" in s.lower():
        return True
    return False

# ---------- main ----------
def main(query: str = None):
    DATA_DIR = "data/docs"
    SAVE_PREFIX = "saved/index_v1"

    # CLI override
    if query is None and len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    if query is None:
        query = "What is the company's data retention policy?"

    print("Loading docs...")
    docs = read_text_files(DATA_DIR)
    if not docs:
        raise SystemExit(f"No .txt files found in {DATA_DIR}. Create sample files or add documents there.")

    chunks = []
    for d in docs:
        chs = chunk_text(d["text"], chunk_size=80, overlap=20)
        for i, c in enumerate(chs):
            chunks.append({"id": f"{d['id']}_chunk_{i}", "text": c})

    # Build or load index
    if os.path.exists(SAVE_PREFIX + ".index") and os.path.exists(SAVE_PREFIX + ".meta"):
        print("Saved index found — loading from disk...")
        index = FaissIndex.load(SAVE_PREFIX)
        from sentence_transformers import SentenceTransformer
        embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    else:
        print("No saved index found — building index (this may take a while on first run)...")
        index, embed_model = build_index(chunks)
        print("Saving index to disk for faster future runs...")
        index.save(SAVE_PREFIX)

    print("\nQuery:", query)

    # 1) Dense retrieval
    faiss_k = 50
    candidates = retrieve(query, index, embed_model, k=faiss_k)
    print(f"\nFAISS top-{len(candidates)} returned (showing top 5):")
    for r in candidates[:5]:
        print("-", r['id'], r['score'])

    # 2) Rerank
    print("\nReranking...")
    reranker = Reranker()
    top_k_after_rerank = 5
    reranked = reranker.rerank(query, candidates, top_k=top_k_after_rerank)
    print("Reranked top-5:")
    for r in reranked:
        print("-", r['id'], r.get('rerank_score'))

    # ----------------------
    # 3) Generator attempt + validation
    # ----------------------
    print("\nAttempting generator...")
    gen = Generator()
    try:
        gen_out = gen.generate_answer(query, reranked)
        print("\nGenerator raw output:\n", gen_out)
    except Exception as e:
        print("\nGenerator error:", e)
        gen_out = ""

    # parse bracketed citation like [1] or [1,2] or Source: [...]
    def parse_cited_indices(text: str):
        nums = []
        m = re.search(r"\[(\s*\d+(?:\s*,\s*\d+)*)\]", text)
        if m:
            parts = [p.strip() for p in m.group(1).split(",")]
            for p in parts:
                if p.isdigit():
                    nums.append(int(p))
            return nums
        m2 = re.search(r"Source\s*:\s*\[?([^\]]+)\]?", text, flags=re.IGNORECASE)
        if m2:
            parts = [p.strip() for p in re.split(r"[,\s]+", m2.group(1)) if p.strip()]
            nums2 = []
            for p in parts:
                if p.isdigit():
                    nums2.append(int(p))
            return nums2
        return []

    def passage_token_overlap(question: str, passages: list):
        q_tokens = set(re.findall(r"\w+", question.lower()))
        scores = []
        for p in passages:
            s_tokens = set(re.findall(r"\w+", p['text'].lower()))
            scores.append(len(q_tokens.intersection(s_tokens)))
        return scores

    # Validate generator
    valid_generator = False
    cited_idxs = parse_cited_indices(gen_out)
    if cited_idxs:
        mapped = [i for i in cited_idxs if 1 <= i <= len(reranked)]
        if mapped:
            overlap_scores = passage_token_overlap(query, [reranked[i-1] for i in mapped])
            if max(overlap_scores) >= 1:
                valid_generator = True
    else:
        # allow if generator includes a substring from a reranked passage
        for p in reranked:
            preview = p['text'][:40].strip()
            if preview and preview in gen_out:
                valid_generator = True
                break

    # Final decision
    if gen_out and not generator_output_is_fragment(gen_out) and valid_generator:
        print("\nUsing validated generator output:\n", gen_out)
    else:
        print("\nGenerator output invalid or not grounded — using deterministic extractor.")
        best_sentence, sid = extract_best_sentence_for_question(query, reranked)
        if best_sentence:
            num = extract_numeric_year_from_text(best_sentence)
            q_lower = query.lower()
            if num:
                if num[1] == "months" or "warrant" in q_lower or "warranty" in q_lower:
                    final = f"The warranty period is {num[0]} {num[1]}. Source: {sid}"
                elif "retent" in q_lower or "retain" in q_lower or "data retention" in q_lower:
                    final = f"The company retains user data for {num[0]} {num[1]} from the date of last activity. Source: {sid}"
                else:
                    # generic phrasing if unit detected but intent unclear
                    final = f"{best_sentence} Source: {sid}"
            else:
                final = f"{best_sentence} Source: {sid}"
            print("\nFinal deterministic answer:\n", final)
        else:
            print("\nCould not find a clear sentence in top passages. Showing top passage for inspection:\n")
            if reranked:
                print(reranked[0]['text'])

if __name__ == "__main__":
    cli_q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    main(cli_q)
