# Brew Buddy — Daily Brew AI Customer Assistant

## Links

- **Live app:** [PASTE_STREAMLIT_LINK_HERE]
- **Demo video:** [PASTE_LOOM_OR_YOUTUBE_LINK_HERE]
- **GitHub repo:** [PASTE_REPO_LINK_HERE]

> The live app uses a free Gemini API key. If many people use it at once, the free-tier limit (15 requests/minute) may be reached and you may see an error. Please wait a minute and try again.

## What Brew Buddy is

Brew Buddy is a customer support chatbot for **Daily Brew**, a D2C coffee brand. It answers customer questions about cold brew storage, brewing ratios, caffeine levels, products, offers, and order policies in English and Hinglish, using a 17-file text knowledge base (`kb/`) and Google's `gemini-3.5-flash-lite` model.

The project compares two ways of running the assistant:
1. **Baseline (`baseline.py`)**: sends all 17 knowledge base files in the system prompt on every question.
2. **Optimized (`optimized.py`)**: skips the LLM completely for simple order-tracking queries and uses TF-IDF retrieval (`scikit-learn`) to send only the top 3 relevant knowledge base files for all other questions.

This project was built with the help of AI (Google AI Studio / Gemini and Claude). See [`AI_NOTES.md`](AI_NOTES.md) for what AI helped with and what I did myself.

## Screenshots

**Laptop view**

![Laptop view](screenshots/laptop.png)

**Phone view**

![Phone view](screenshots/phone.png)

**Benchmark result (Baseline vs. Optimized)**

![Benchmark result](screenshots/benchmark.png)

## Baseline vs. Optimized

| Feature | Baseline (`baseline.py`) | Optimized (`optimized.py`) |
| --- | --- | --- |
| Knowledge base sent per call | All 17 files (`kb-001.txt`–`kb-017.txt`) | Top 3 files ranked by TF-IDF cosine similarity |
| Order status / tracking queries | Calls Gemini API | Skips LLM and returns a fixed support handover (0 tokens) |
| Hinglish & synonym handling | Relies on LLM reading full KB | Whole-word synonym expansion before TF-IDF lookup |
| Model used | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` |
| Saved eval output | `results_baseline.json` | `results_optimized.json` |

## Folder structure

```text
brew-buddy/
├── kb/
│   └── kb-001.txt ... kb-017.txt
├── eval/
│   ├── questions.txt
│   └── expected.md
├── screenshots/
│   ├── laptop.png
│   ├── phone.png
│   └── benchmark.png
├── baseline.py
├── optimized.py
├── compare.py
├── app.py
├── test_retrieval.py
├── results_baseline.json
├── results_optimized.json
├── README.md
├── AI_NOTES.md
├── requirements.txt
├── .env.example
└── .gitignore
```

## How to run

1. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   # macOS / Linux:
   source .venv/bin/activate
   # Windows:
   .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and paste your Gemini API key:
   ```bash
   # macOS / Linux:
   cp .env.example .env
   # Windows:
   copy .env.example .env
   ```

4. Run the offline retrieval check (no API key required):
   ```bash
   python test_retrieval.py
   ```

5. Run the 15-question Baseline vs. Optimized benchmark:
   ```bash
   python compare.py
   ```

6. Launch the Streamlit chat interface:
   ```bash
   streamlit run app.py
   ```

## Free-tier rate limit (429), server busy (503) and `--reuse-baseline`

The Gemini free tier enforces a **15 requests/minute** limit (`429 RESOURCE_EXHAUSTED`), and Gemini sometimes returns a temporary `503 UNAVAILABLE` when the model is busy. To handle both during evaluation:
- `baseline.py` and `optimized.py` pause `REQUEST_PAUSE_S` seconds (default `4.5s`, configurable via `.env`) between requests that actually call the LLM. Skip-LLM queries do not pause.
- If a `429` error happens, `generate_with_retry()` reads the `retry in XXs` value from the error message, waits `XX + 2` seconds (or `30s` by default) and tries again.
- If a `500`, `503` or `504` error happens, it waits 10s, 20s, 30s... and tries again.
- It retries up to 8 times. Other errors, such as a wrong API key, stop immediately. Recorded latency measures only the successful attempt.
- Once `results_baseline.json` has been generated, you can re-run only the optimized pipeline and still print the full comparison table with:
  ```bash
  python compare.py --reuse-baseline
  ```

## Cost formula

Costs are estimated in Indian Rupees (Rs) per 1,000 questions using:
- Input price: `$0.30` per 1,000,000 input tokens
- Output price: `$2.50` per 1,000,000 output tokens
- Exchange rate: `₹85` per USD

```text
Est. cost per 1,000 questions in Rs =
  ((avg_input_tokens * 1000 / 1,000,000) * 0.30 +
   (avg_output_tokens * 1000 / 1,000,000) * 2.50) * 85
```

## Results

Measured by running `python compare.py` on the 15 evaluation questions:

| Version | Avg input tokens | Avg output tokens | Est. cost per 1,000 questions in Rs | Avg latency | Good answers of 15 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (Full 17-doc KB) | 1542.9 | 48.3 | ₹49.61 | 1.16s | 14 / 15 |
| Optimized (Skip-LLM + TF-IDF Top-3) | 482.0 | 44.1 | ₹21.66 | 0.78s | 15 / 15 |

Optimized mode cuts average input tokens by 68.8% and estimated cost per 1,000 questions by 56.4%.

Note: scoring is keyword-based (a rough check), results are from a single run, and latency depends on network and Gemini load (a few calls hit temporary 503 errors and were retried automatically).

## Design notes and limits

- **Safety rules**: The system prompt treats Daily Brew coffee strictly as food, not medicine. Questions involving pregnancy, heart conditions, blood pressure, or medications are instructed to refer the customer to a doctor and never give medical advice. Off-topic questions (such as IPL results) are politely declined, and unknown topics (such as a Goa cafe) are escalated to `support@dailybrew.in`.
- **Q11 retrieval bug and fix**: Question 11 (*"Two of my cold brew bottles arrived broken and leaking... give me my money back"*) originally missed `kb-016.txt` because TF-IDF matched `"cold brew"` and `"bottles"` to storage/product files instead of the damage/refund policy, and substring matching allowed short Hinglish keys like `"din"` to match inside unrelated English words like `"finding"`. Switching `expand_hinglish_query()` to whole-word matching (`re.findall(r"[a-z0-9]+", ...)`) and adding damage/refund synonyms (`broken`, `leaking`, `leaked`, `damaged`, `refund`, `money back`, `wrong item`) fixed retrieval so `kb-016.txt` ranks in the top 3.
- **TF-IDF matches words, not meaning**: TF-IDF relies on exact word and bigram overlap plus a small manual synonym dictionary. Unusual phrasing or new Hinglish slang that is not in the synonym list can still miss the right KB file.
- **Rough automated scoring**: `score_answer()` in `compare.py` checks for expected keywords and disallowed phrases. It is fast and free, but only a rough check—reading the saved JSON answers manually is still important.
- **Order tracking is handover only**: Brew Buddy is not connected to a real order database or courier API. Skip-LLM detects order-status queries and hands the customer over to `support@dailybrew.in` after asking for their order number.
- **Responsive design**: The chat screen is styled for laptop, tablet and phone widths (see Screenshots).