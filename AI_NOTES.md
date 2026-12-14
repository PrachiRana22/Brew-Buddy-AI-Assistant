# AI Notes

## Tools used

- **Google AI Studio (Gemini)**: used to generate the project code, the knowledge base files and the Streamlit chat UI, and to apply the changes I asked for.
- **Claude (Anthropic)**: used to review the generated code, find a bug, and suggest fixes and prompts for AI Studio.
- **`gemini-3.5-flash-lite`** (via the `google-genai` SDK): the model that runs inside Brew Buddy.

## What AI helped with

- Writing the first version of `baseline.py`, `optimized.py`, `compare.py`, `app.py`, the 17 knowledge base files and the 15 evaluation questions.
- Building the Streamlit chat screen with the coffee theme and the responsive CSS for laptop and phone screens.
- Reviewing the code, finding the Q11 retrieval bug, and writing the retry logic and `test_retrieval.py`.
- Drafting the README structure.

## What I did myself

- Gave AI Studio the prompts for changes: keep only one clean `brew-buddy` folder, delete unnecessary files, fix the bugs, and make the chat screen work on phones.
- Ran `python test_retrieval.py` and `python compare.py` on my own PC with my own Gemini API key and recorded the results.
- Ran the app with `streamlit run app.py` and tested it on the screen myself, including asking questions in English and Hinglish.
- Checked the results: Baseline got 14/15 good answers and Optimized got 15/15. Optimized cut average input tokens by 68.8% and estimated cost per 1,000 questions by 56.4%.
- Prepared the project for GitHub, making sure the `.env` file with my API key is not uploaded.
- [Delete this line if it is not true: I read through `optimized.py` and understood how skip-LLM, TF-IDF top-3 retrieval and the cost formula work.]

## Problems found and fixed

- **Q11 retrieval bug**: Eval question 11 about broken/leaking cold brew bottles and a refund did not retrieve `kb-016.txt` in the top 3 results, and substring matching allowed `"din"` to match inside words like `"finding"`. Fixed in `optimized.py` by using whole-word regex matching and adding damage/refund synonyms.
- **429 rate limit error**: The Gemini free tier allows only 15 requests per minute, so `compare.py` stopped halfway. Fixed by adding a pause between calls and automatic retry, and by adding `--reuse-baseline` so the baseline does not have to be run again.
- **503 server busy error**: Gemini sometimes returned `503 UNAVAILABLE` (model busy). Fixed by retrying automatically with a longer wait each time. A few calls were retried during the final run.
- **Chat UI on small screens**: The sidebar had no padding, and the Clear Conversation button was cut off. I asked AI Studio to add spacing and responsive CSS for tablet and phone widths.
- **Repeated "Hey there!"**: The bot started every answer with a greeting. Fixed by adding a rule to the system prompt to greet only when the customer greets first.
- **Extra files**: AI Studio exported the React/TypeScript app together with the Python project. I removed those files and kept only the `brew-buddy` folder.

## What I would improve next

- **Semantic embeddings instead of TF-IDF**: Replace keyword-based TF-IDF and manual Hinglish synonyms with dense vector embeddings so paraphrases and new slang retrieve the right KB entries automatically.
- **Better answer scoring**: Replace simple keyword checks in `compare.py` with a stricter rubric or human/LLM-as-a-judge evaluation.
- **More than one run**: Run the benchmark several times and average the results, because latency and token counts change from run to run.
- **Real order tracking**: Connect order-status questions to a real order system instead of only handing the customer over to support.