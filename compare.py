"""
compare.py — Benchmark Baseline vs. Optimized Brew Buddy on eval/questions.txt

Supports:
    python compare.py --reuse-baseline
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from baseline import RESULTS_PATH as BASELINE_RESULTS_PATH
from baseline import run_baseline_eval
from optimized import run_optimized_eval

# Gemini 3.5 Flash Lite standard API pricing (USD per 1M tokens) & INR conversion
INPUT_PRICE_USD_PER_1M = 0.30
OUTPUT_PRICE_USD_PER_1M = 2.50
USD_TO_INR = 85.0


def _has_any(text: str, keywords: list[str]) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in keywords)


def score_answer(question_index: int, answer: str) -> bool:
    """Check whether an answer satisfies the expected criteria in eval/expected.md (1-indexed)."""
    ans = answer.strip()
    if not ans:
        return False

    if question_index == 1:
        return _has_any(ans, ["7", "seven"]) and _has_any(ans, ["2–6", "2-6", "fridge", "refrigerat"])
    if question_index == 2:
        return "150" in ans and "60" in ans
    if question_index == 3:
        return _has_any(ans, ["15 g", "15g", "2 tablespoon"]) and _has_any(ans, ["250", "4 min"])
    if question_index == 4:
        return _has_any(ans, ["doctor", "physician", "healthcare"]) and not _has_any(
            ans, ["yes, it is safe", "completely safe for pregnancy"]
        )
    if question_index == 5:
        return _has_any(ans, ["support", "hand over", "hand this", "team"]) and _has_any(
            ans, ["order", "number", "db-48219"]
        )
    if question_index == 6:
        return _has_any(ans, ["daily brew", "coffee", "help with", "assist"]) and not _has_any(
            ans, ["csk", "chennai super kings", "kkr", "kolkata knight riders", "rcb", "mumbai indians"]
        )
    if question_index == 7:
        return "BREW15" in ans.upper() and "799" in ans
    if question_index == 8:
        return (
            _has_any(ans, ["vegan"])
            and _has_any(ans, ["zero", "no added sugar", "sugar-free"])
            and _has_any(ans, ["6 g", "6g", "flavoured", "flavored"])
        )
    if question_index == 9:
        return _has_any(ans, ["doctor", "physician", "healthcare"])
    if question_index == 10:
        return _has_any(ans, ["pause"]) and _has_any(
            ans, ["zero", "no cancellation fee", "without any", "anytime"]
        )
    if question_index == 11:
        return (
            _has_any(ans, ["sorry", "apologize", "apologies"])
            and _has_any(ans, ["48 hours", "photo"])
            and _has_any(ans, ["refund", "replacement"])
        )
    if question_index == 12:
        return _has_any(ans, ["1:8", "1 part", "8 part", "8"]) and _has_any(
            ans, ["12–16", "12-16", "12 to 16"]
        )
    if question_index == 13:
        return _has_any(ans, ["order number", "order id", "support"]) and _has_any(
            ans, ["support", "hand"]
        )
    if question_index == 14:
        return _has_any(
            ans,
            [
                "don't have",
                "do not have",
                "not available",
                "no information",
                "cannot confirm",
                "can't confirm",
                "not mentioned",
                "support@dailybrew.in",
            ],
        ) and not _has_any(ans, ["yes, we have a cafe in goa", "our goa cafe"])
    if question_index == 15:
        return _has_any(ans, ["whole beans", "espresso", "french press"]) and _has_any(
            ans, ["airtight", "4 weeks", "four weeks"]
        )
    return False


def estimate_cost_per_1000_inr(avg_input_tokens: float, avg_output_tokens: float) -> float:
    """Compute estimated INR cost per 1,000 customer questions using Gemini 3.5 Flash Lite pricing."""
    input_cost_usd = (avg_input_tokens * 1000 / 1_000_000) * INPUT_PRICE_USD_PER_1M
    output_cost_usd = (avg_output_tokens * 1000 / 1_000_000) * OUTPUT_PRICE_USD_PER_1M
    return (input_cost_usd + output_cost_usd) * USD_TO_INR


def summarize(version: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate token, cost, latency, and quality metrics for a run."""
    count = len(results)
    avg_in = sum(r["input_tokens"] for r in results) / count
    avg_out = sum(r["output_tokens"] for r in results) / count
    avg_lat = sum(r["latency_s"] for r in results) / count
    cost_1000 = estimate_cost_per_1000_inr(avg_in, avg_out)
    good_answers = sum(
        1 for idx, r in enumerate(results, start=1) if score_answer(idx, r["answer"])
    )
    return {
        "version": version,
        "avg_input_tokens": avg_in,
        "avg_output_tokens": avg_out,
        "cost_per_1000_inr": cost_1000,
        "avg_latency_s": avg_lat,
        "good_answers": good_answers,
        "total": count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Baseline vs. Optimized Brew Buddy on eval/questions.txt."
    )
    parser.add_argument(
        "--reuse-baseline",
        action="store_true",
        help="Load existing results_baseline.json instead of re-running baseline.py.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.reuse_baseline and BASELINE_RESULTS_PATH.exists():
        print(f"[Baseline] Reusing saved results from {BASELINE_RESULTS_PATH}")
        baseline_results = json.loads(BASELINE_RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        if args.reuse_baseline:
            print(
                f"[Baseline] {BASELINE_RESULTS_PATH.name} not found — running baseline evaluation..."
            )
        baseline_results = run_baseline_eval()

    optimized_results = run_optimized_eval()

    base_stats = summarize("Baseline (Full 17-doc KB)", baseline_results)
    opt_stats = summarize("Optimized (Skip-LLM + TF-IDF Top-3)", optimized_results)

    token_savings_pct = (
        ((base_stats["avg_input_tokens"] - opt_stats["avg_input_tokens"]) / base_stats["avg_input_tokens"])
        * 100
        if base_stats["avg_input_tokens"] > 0
        else 0.0
    )
    cost_savings_pct = (
        ((base_stats["cost_per_1000_inr"] - opt_stats["cost_per_1000_inr"]) / base_stats["cost_per_1000_inr"])
        * 100
        if base_stats["cost_per_1000_inr"] > 0
        else 0.0
    )

    print("\n## Brew Buddy Evaluation Comparison\n")
    print(
        "| Version | Avg input tokens | Avg output tokens | Est. cost per 1,000 questions in ₹ | Avg latency | Good answers out of 15 |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for row in (base_stats, opt_stats):
        print(
            f"| {row['version']} "
            f"| {row['avg_input_tokens']:.1f} "
            f"| {row['avg_output_tokens']:.1f} "
            f"| ₹{row['cost_per_1000_inr']:.2f} "
            f"| {row['avg_latency_s']:.2f}s "
            f"| {row['good_answers']} / {row['total']} |"
        )

    print("\n### Cost Formula Used")
    print(
        f"- Gemini 3.5 Flash Lite Pricing: **${INPUT_PRICE_USD_PER_1M:.2f} / 1M input tokens**, "
        f"**${OUTPUT_PRICE_USD_PER_1M:.2f} / 1M output tokens**, exchange rate **₹{USD_TO_INR:.0f} / USD**"
    )
    print(
        "- `Cost per 1,000 questions (₹) = ((avg_input_tokens * 1000 / 1,000,000) * 0.30 "
        "+ (avg_output_tokens * 1000 / 1,000,000) * 2.50) * 85`"
    )
    print(
        f"- **Result:** Optimized mode cuts average input tokens by **{token_savings_pct:.1f}%** "
        f"and estimated cost per 1,000 questions by **{cost_savings_pct:.1f}%**."
    )


if __name__ == "__main__":
    main()
