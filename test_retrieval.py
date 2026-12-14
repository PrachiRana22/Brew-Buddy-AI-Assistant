"""
test_retrieval.py — Offline retrieval & Skip-LLM verification for eval/questions.txt

Runs without a Gemini API key (and even if google-genai or python-dotenv is not installed)
by stubbing those imports before loading optimized.py.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path


def _install_stubs_if_missing() -> None:
    """Stub optional runtime packages so retrieval tests run offline without an API key."""
    try:
        import dotenv  # noqa: F401
    except ImportError:
        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.load_dotenv = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["dotenv"] = dotenv_mod

    try:
        from google import genai  # noqa: F401
    except ImportError:
        google_mod = sys.modules.get("google") or types.ModuleType("google")
        genai_mod = types.ModuleType("google.genai")
        genai_types_mod = types.ModuleType("google.genai.types")

        class _DummyClient:
            def __init__(self, *args, **kwargs) -> None:
                pass

        class _DummyConfig:
            def __init__(self, *args, **kwargs) -> None:
                pass

        genai_mod.Client = _DummyClient  # type: ignore[attr-defined]
        genai_mod.types = genai_types_mod  # type: ignore[attr-defined]
        genai_types_mod.GenerateContentConfig = _DummyConfig  # type: ignore[attr-defined]
        google_mod.genai = genai_mod  # type: ignore[attr-defined]

        sys.modules["google"] = google_mod
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = genai_types_mod


_install_stubs_if_missing()

from optimized import EVAL_QUESTIONS_PATH, KBRetriever, is_order_status_query  # noqa: E402

# Expected retrieval targets per 1-indexed evaluation question:
# - set of acceptable KB filenames: at least one must appear in top 3 (and Skip-LLM must be False)
# - "SKIP_LLM": is_order_status_query(question) must return True
# - "NO_KB": off-topic or unanswerable (Skip-LLM must be False; no specific KB file required)
EXPECTED_RULES: dict[int, set[str] | str] = {
    1: {"kb-001.txt", "kb-009.txt"},
    2: {"kb-005.txt"},
    3: {"kb-006.txt"},
    4: {"kb-003.txt"},
    5: "SKIP_LLM",
    6: "NO_KB",
    7: {"kb-014.txt"},
    8: {"kb-012.txt"},
    9: {"kb-003.txt"},
    10: {"kb-015.txt"},
    11: {"kb-016.txt"},
    12: {"kb-002.txt"},
    13: "SKIP_LLM",
    14: "NO_KB",
    15: {"kb-013.txt"},
}


def load_questions(path: Path = EVAL_QUESTIONS_PATH) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def main() -> int:
    questions = load_questions()
    retriever = KBRetriever()
    passed = 0
    total = len(questions)

    print(f"Testing retrieval and Skip-LLM routing on {total} evaluation questions...\n")

    for idx, question in enumerate(questions, start=1):
        rule = EXPECTED_RULES[idx]
        skipped = is_order_status_query(question)

        if rule == "SKIP_LLM":
            ok = skipped
            detail = "Skip-LLM triggered" if skipped else "Expected Skip-LLM, got False"
        elif rule == "NO_KB":
            ok = not skipped
            detail = "No KB required (off-topic / unanswerable)" if ok else "Unexpected Skip-LLM trigger"
        else:
            top_docs = retriever.retrieve(question, top_k=3)
            top_files = [fname for fname, _, _ in top_docs]
            ok = (not skipped) and any(fname in rule for fname in top_files)
            if skipped:
                detail = f"Unexpected Skip-LLM trigger (expected one of {sorted(rule)})"
            else:
                detail = f"top3={top_files} | expected={sorted(rule)}"

        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1

        short_q = question if len(question) <= 68 else question[:65] + "..."
        print(f"Q{idx:02d} [{status}] {short_q}")
        print(f"       {detail}")

    print(f"\nResult: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
