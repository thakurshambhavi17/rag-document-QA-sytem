# src/_04_generator.py
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Using a compact FLAN model for local runs; change if you have more resources
GEN_MODEL = "google/flan-t5-small"

class Generator:
    def __init__(self, model_name: str = GEN_MODEL, device: str = None):
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate_answer(self, query: str, retrieved: list, max_length: int = 128):
        """
        Safer, more constrained prompt:
        - No few-shot examples (they bias behavior).
        - Require model to use ONLY the passages and to list the passage ids used in 'Source: [ids]'.
        - If answer is not present, reply exactly: 'Answer not found in provided documents.'
        - Use deterministic beam search decoding.
        """
        top_k = min(len(retrieved), 4)
        context_parts = []
        for i, p in enumerate(retrieved[:top_k]):
            # include id and a short preview to help the model ground on text
            context_parts.append(f"[{i+1}] id={p['id']}\n{p['text']}")
        context = "\n\n".join(context_parts)

        prompt = (
            "You are a concise assistant. ANSWER THE QUESTION USING ONLY THE INFORMATION IN THE PASSAGES BELOW.\n"
            "Do not invent, do not use outside knowledge, and do not repeat unrelated content.\n"
            "If the answer is not fully contained in the passages, reply exactly: 'Answer not found in provided documents.'\n\n"
            f"Passages:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer (format must be exactly):\n"
            "1) One short sentence that answers the question.\n"
            "2) A line 'Source: [<comma-separated passage ids used>]' showing which passage ids you used.\n\n"
            "Answer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)

        gen_kwargs = {
            "max_new_tokens": max_length,
            "num_beams": 6,
            "early_stopping": True,
            "do_sample": False,
            "no_repeat_ngram_size": 3,
            "min_length": 12,  # allow short full sentences
        }

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return answer
