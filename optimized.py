"""
optimized.py — Brew Buddy Cost-Optimized Assistant (Skip-LLM + TF-IDF Top-3 Retrieval)


Saves evaluation results to results_optimized.json.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from baseline import (
    REQUEST_PAUSE_S,
    build_system_prompt,
    generate_with_retry,
    get_client,
    load_eval_questions,
)

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "kb"
EVAL_QUESTIONS_PATH = BASE_DIR / "eval" / "questions.txt"
RESULTS_PATH = BASE_DIR / "results_optimized.json"

ORDER_STATUS_KEYWORDS: tuple[str, ...] = (
    "order status",
    "where is my order",
    "track my order",
    "track my package",
    "track order",
    "tracking",
    "delivery status",
    "shipment status",
    "order kahan",
    "kaha pahuncha",
    "mera order",
    "parcel status",
    "check my order",
    "order update",
    "hasn't arrived",
    "not arrived yet",
)

# Exclude refund/damaged/cancellation issues so they receive full empathetic policy help
ORDER_EXCLUSION_KEYWORDS: tuple[str, ...] = (
    "broken",
    "damaged",
    "leaking",
    "leaked",
    "refund",
    "replace",
    "replacement",
    "return",
    "cancel",
    "wrong item",
    "edit address",
    "change address",
)

FIXED_ORDER_HANDOVER_MESSAGE = (
    "I'd be happy to help you check your order status! Orders normally ship in "
    "1–2 business days and take 3–7 business days to deliver depending on your pin code. "
    "Please share your Daily Brew order number (e.g., #DB-12345), and I will hand this "
    "right over to our support team at support@dailybrew.in so they can send you a live "
    "tracking update."
)

# Whole-word Hinglish + domain synonym expansion so TF-IDF scores queries accurately
HINGLISH_SYNONYMS: dict[str, str] = {
    "kitne": "how many days",
    "din": "days shelf life finish open storage",
    "chalega": "lasts shelf life storage refrigerated finish days",
    "chalegi": "lasts shelf life storage refrigerated finish days",
    "rakhna": "store storage keep refrigerated container",
    "rakhen": "store storage keep refrigerated container",
    "kaise": "how to prepare brew make",
    "banau": "brew make prepare home steep ratio",
    "banaye": "brew make prepare home steep ratio",
    "banane": "brew make prepare home steep ratio",
    "ghar": "home",
    "paani": "water cold water",
    "pani": "water cold water",
    "dalna": "mix parts water ratio",
    "doodh": "milk",
    "cheeni": "sugar calories",
    "meetha": "sugar calories flavoured",
    "chhoot": "discount offer code",
    "sasta": "discount offer save",
    "kahan": "where status tracking",
    "pahuncha": "delivery status tracking",
    "toot": "broken damaged leaked refund",
    "toota": "broken damaged leaked refund",
    "paisa": "refund money",
    "wapas": "refund return",
    "pregnant": "pregnancy doctor medical health safety",
    "bp": "heart blood pressure medication doctor health safety",
    "blood pressure": "heart conditions medication doctor health safety",
    "dawai": "medication doctor health safety",
    "broken": "damaged leaked refund replacement photo 48 hours",
    "leaking": "damaged leaked refund replacement photo 48 hours",
    "leaked": "damaged leaked refund replacement photo 48 hours",
    "damaged": "damaged leaked refund replacement photo 48 hours",
    "refund": "damaged leaked refund replacement photo 48 hours",
    "money back": "refund replacement damaged photo 48 hours",
    "wrong item": "wrong item delivered refund replacement photo 48 hours",
}


def is_order_status_query(question: str) -> bool:
    """Return True if the query is an order-status/tracking lookup eligible for Skip-LLM."""
    lower = question.lower()
    if any(excl in lower for excl in ORDER_EXCLUSION_KEYWORDS):
        return False
    return any(kw in lower for kw in ORDER_STATUS_KEYWORDS)


def expand_hinglish_query(query: str) -> str:
    """
    Append English equivalents for Hinglish and domain synonyms before TF-IDF vectorization.
    Multi-word keys match as phrases in the lowercase query; single-word keys match whole words only.
    """
    lower = query.lower()
    words = set(re.findall(r"[a-z0-9]+", lower))
    additions: list[str] = []
    for key, expansion in HINGLISH_SYNONYMS.items():
        if " " in key:
            if key in lower:
                additions.append(expansion)
        elif key in words:
            additions.append(expansion)
    return f"{query} {' '.join(additions)}" if additions else query


class KBRetriever:
    """TF-IDF retriever over kb/*.txt using scikit-learn."""

    def __init__(self, kb_dir: Path = KB_DIR) -> None:
        files = sorted(kb_dir.glob("kb-*.txt"))
        if not files:
            raise FileNotFoundError(f"No knowledge base files found in {kb_dir}")

        self.filenames: list[str] = [f.name for f in files]
        self.documents: list[str] = [f.read_text(encoding="utf-8").strip() for f in files]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform(self.documents)

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[str, str, float]]:
        """Return top_k (filename, document_text, cosine_score) tuples for the query."""
        expanded = expand_hinglish_query(query)
        query_vec = self.vectorizer.transform([expanded])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]
        return [
            (self.filenames[i], self.documents[i], float(scores[i]))
            for i in ranked_indices
        ]


def ask_optimized(
    question: str,
    client: genai.Client | None = None,
    retriever: KBRetriever | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Answer a question using Skip-LLM for order tracking and TF-IDF top-3 retrieval otherwise."""
    start_time = time.perf_counter()

    # Technique 1: Skip LLM for order status / tracking queries (0 tokens)
    if is_order_status_query(question):
        latency_s = round(time.perf_counter() - start_time, 4)
        return {
            "question": question,
            "answer": FIXED_ORDER_HANDOVER_MESSAGE,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_s": latency_s,
            "skipped_llm": True,
            "retrieved_files": [],
        }

    # Technique 2: TF-IDF retrieval of top 3 KB files
    retriever = retriever or KBRetriever()
    top_docs = retriever.retrieve(question, top_k=top_k)
    kb_context = "\n".join(f"[{fname}] {text}" for fname, text, _ in top_docs)
    retrieved_files = [fname for fname, _, _ in top_docs]
    system_prompt = build_system_prompt(kb_context)

    client = client or get_client()
    response, latency_s = generate_with_retry(
        client,
        model=MODEL_NAME,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.2,
        ),
    )

    usage = response.usage_metadata
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    answer_text = (response.text or "").strip()

    return {
        "question": question,
        "answer": answer_text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_s": latency_s,
        "skipped_llm": False,
        "retrieved_files": retrieved_files,
    }


def run_optimized_eval(
    questions_path: Path = EVAL_QUESTIONS_PATH,
    output_path: Path = RESULTS_PATH,
) -> list[dict[str, Any]]:
    """Run optimized mode across all 15 evaluation questions and save results_optimized.json."""
    client = get_client()
    retriever = KBRetriever()
    questions = load_eval_questions(questions_path)
    results: list[dict[str, Any]] = []

    print(f"[Optimized] Running {len(questions)} questions with Skip-LLM + TF-IDF Top-3...")
    for idx, question in enumerate(questions, start=1):
        res = ask_optimized(question, client=client, retriever=retriever)
        results.append(
            {
                "question": res["question"],
                "answer": res["answer"],
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "latency_s": res["latency_s"],
                "skipped_llm": res["skipped_llm"],
                "retrieved_files": res["retrieved_files"],
            }
        )
        tag = "SKIP-LLM" if res["skipped_llm"] else ",".join(res["retrieved_files"])
        print(
            f"  [{idx:02d}/{len(questions)}] in={res['input_tokens']} tok | "
            f"out={res['output_tokens']} tok | {res['latency_s']:.3f}s | {tag}"
        )
        if not res["skipped_llm"] and idx < len(questions) and REQUEST_PAUSE_S > 0:
            time.sleep(REQUEST_PAUSE_S)

    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Optimized] Saved results to {output_path}")
    return results


if __name__ == "__main__":
    run_optimized_eval()
