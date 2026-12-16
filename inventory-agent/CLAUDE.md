# Instructions for AI coding tools

- Project: LLM agent for inventory reorder decisions. Python, Streamlit, OpenAI-compatible API.
- Keep exactly 4 tools in `tools.py`. Every tool is deterministic, returns a JSON-able dict, and on error returns `{"error": "..."}` instead of raising.
- All calculations (SS, ROP, EOQ, averages, costs) happen in tools, never in the model or the prompt.
- Reorder rule: on_hand + on_order <= ROP; quantity = EOQ rounded up. Items with < 30 days of history are flagged reliable=false.
- `draft_purchase_request` writes only after the user clicks Approve in the UI.
- Never put API keys in code or commits. Keys come from `.env` / Streamlit Secrets via `config.py`.
- Model ids live only in `config.py`.
- UI text is Hebrew, right-to-left. Never show a traceback to the user.
- Work on a feature branch and open a PR; never commit to main.
