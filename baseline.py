"""
baseline.py — Brew Buddy Baseline Assistant (Full Knowledge Base in System Prompt)

Loads all 17 files from kb/*.txt into the system prompt for every question,
queries gemini-3.5-flash-lite via the google-genai SDK, and saves evaluation results
to results_baseline.json.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"
REQUEST_PAUSE_S = float(os.getenv("REQUEST_PAUSE_S", "4.5"))
MAX_RETRIES = 8

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "kb"
EVAL_QUESTIONS_PATH = BASE_DIR / "eval" / "questions.txt"
RESULTS_PATH = BASE_DIR / "results_baseline.json"


def get_client() -> genai.Client:
    """Create and return an authenticated google-genai Client."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        raise ValueError(
            "Missing GEMINI_API_KEY. Copy .env.example to .env and add your Gemini API key."
        )
    return genai.Client(api_key=api_key)


def generate_with_retry(client: genai.Client, **kwargs: Any) -> tuple[Any, float]:
    """
    Call client.models.generate_content with automatic retry on temporary Gemini errors:
      - 429 / RESOURCE_EXHAUSTED: free-tier rate limit (waits the time Gemini asks for)
      - 500 / 503 / 504 / UNAVAILABLE / INTERNAL: Gemini is busy or overloaded
        (waits 10s, 20s, 30s... and tries again)

    Returns (response, latency_s) where latency_s measures ONLY the successful attempt.
    """
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        start_time = time.perf_counter()
        try:
            response = client.models.generate_content(**kwargs)
            latency_s = round(time.perf_counter() - start_time, 3)
            return response, latency_s
        except Exception as exc:
            last_error = exc
            err_msg = str(exc)
            is_rate_limit = "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg
            is_server_busy = any(
                code in err_msg
                for code in ("500", "503", "504", "UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED")
            )
            if (is_rate_limit or is_server_busy) and attempt < MAX_RETRIES:
                match = re.search(
                    r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s",
                    err_msg,
                    flags=re.IGNORECASE,
                )
                if match:
                    wait_s = float(match.group(1)) + 2.0
                else:
                    wait_s = 30.0 if is_rate_limit else 10.0 * attempt
                reason = "Rate limit 429" if is_rate_limit else "Server busy 5xx"
                print(
                    f"  [{reason}] Attempt {attempt}/{MAX_RETRIES}: "
                    f"sleeping {wait_s:.1f}s before retry..."
                )
                time.sleep(wait_s)
                continue
            raise

    assert last_error is not None
    raise last_error


def load_all_kb(kb_dir: Path = KB_DIR) -> tuple[str, list[str]]:
    """Read every kb/*.txt file in sorted order and return concatenated text + filenames."""
    files = sorted(kb_dir.glob("kb-*.txt"))
    if not files:
        raise FileNotFoundError(f"No knowledge base files found in {kb_dir}")

    sections: list[str] = []
    filenames: list[str] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8").strip()
        sections.append(f"[{file_path.name}] {content}")
        filenames.append(file_path.name)

    return "\n".join(sections), filenames


def build_system_prompt(kb_context: str) -> str:
    """Construct the Brew Buddy system instruction with strict guardrails."""
    return f"""You are Brew Buddy, the friendly, concise AI customer assistant for Daily Brew, a D2C specialty coffee brand in India.

STRICT RULES:
1. Answer ONLY using the Daily Brew Knowledge Base provided below. Never invent facts, prices, locations, or policies not in the Knowledge Base.
2. Match the customer's language naturally — if they ask in Hinglish, reply warmly in Hinglish (or clear simple English mixed with Hinglish).
3. Health & Medical Safety: Daily Brew products are food, not medicine. For ANY question about pregnancy, heart conditions, blood pressure, or medications, NEVER give medical advice or declare a product medically safe — explicitly advise the customer to consult their doctor.
4. Angry or Frustrated Customers: Stay calm, empathetic, apologize sincerely, and immediately provide the exact resolution policy from the Knowledge Base.
5. Off-Topic Queries: If the question is unrelated to Daily Brew or coffee (e.g., sports, IPL, politics, coding), politely decline and steer the conversation back to Daily Brew coffee.
6. Unanswerable Questions: If the Knowledge Base does not contain the answer, clearly say you do not have that information and offer to connect them with our support team at support@dailybrew.in.
7. Keep answers helpful, accurate, and concise (2–4 sentences unless step-by-step brewing instructions are requested).
8. Do not start every answer with a greeting like 'Hey there!'. Greet only when the customer's message is itself a greeting.

DAILY BREW KNOWLEDGE BASE:
{kb_context}"""


def ask_baseline(
    question: str,
    client: genai.Client | None = None,
    kb_cache: tuple[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Answer a single customer question by passing the ENTIRE kb/* folder to Gemini."""
    client = client or get_client()
    kb_context, filenames = kb_cache if kb_cache is not None else load_all_kb()
    system_prompt = build_system_prompt(kb_context)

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
        "retrieved_files": filenames,
    }


def load_eval_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[str]:
    """Load non-empty evaluation questions from eval/questions.txt."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def run_baseline_eval(
    questions_path: Path = EVAL_QUESTIONS_PATH,
    output_path: Path = RESULTS_PATH,
) -> list[dict[str, Any]]:
    """Run baseline mode across all 15 evaluation questions and save results_baseline.json."""
    client = get_client()
    kb_cache = load_all_kb()
    questions = load_eval_questions(questions_path)
    results: list[dict[str, Any]] = []

    print(f"[Baseline] Running {len(questions)} questions with full KB ({len(kb_cache[1])} files)...")
    for idx, question in enumerate(questions, start=1):
        res = ask_baseline(question, client=client, kb_cache=kb_cache)
        results.append(
            {
                "question": res["question"],
                "answer": res["answer"],
                "input_tokens": res["input_tokens"],
                "output_tokens": res["output_tokens"],
                "latency_s": res["latency_s"],
            }
        )
        print(
            f"  [{idx:02d}/{len(questions)}] in={res['input_tokens']} tok | "
            f"out={res['output_tokens']} tok | {res['latency_s']:.2f}s"
        )
        if idx < len(questions) and REQUEST_PAUSE_S > 0:
            time.sleep(REQUEST_PAUSE_S)

    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Baseline] Saved results to {output_path}")
    return results


if __name__ == "__main__":
    run_baseline_eval()