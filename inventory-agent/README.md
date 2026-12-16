# Inventory Reorder Agent

An LLM agent for a warehouse / purchasing manager: "What should we order today, and how much?"
It computes safety stock, reorder point (ROP) and EOQ per item with tools, lists the items where
on_hand + on_order <= ROP with a quantity and a reason, flags items with too little history,
and creates draft purchase requests only after the user confirms.

Course project (Vibe Coding), idea #6 from appendix A.

## Structure
| File | What it does |
|---|---|
| `data/generate.py` | Synthetic data, fixed seed: 40 items, 180 days of demand. Injected: seasonal jump (SKU-038), new item with 10 days (SKU-039), no demand (SKU-040) |
| `tools.py` | 4 tools: `get_stock`, `get_demand_stats`, `inventory_policy`, `draft_purchase_request` |
| `agent.py` | Agent loop (plan → act → observe), OpenAI-compatible API |
| `config.py` | Providers and models (switching model is a config change) |
| `app.py` | Streamlit UI (Hebrew, RTL) |
| `eval/` | Test questions, `is_correct`, Wilson intervals, results per run |

## Formulas (in `inventory_policy`)
SS = z·σd·√L, ROP = d̄·L + SS, EOQ = √(2DS/H), with D = 365·d̄ and H = unit_cost·holding_rate.
z = 1.28 / 1.65 / 2.33 for 90% / 95% / 99%. Quantities are rounded up to whole units.
`inventory_policy` without a sku returns all items at once, so "what to order today" needs one tool call instead of 40.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your own API keys in .env
python data/generate.py
python agent.py "What should we order today?"   # quick terminal test
streamlit run app.py
```

## Environment variables
`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GOOGLE_API_KEY` (only the providers you use).
On Streamlit Community Cloud, put them in the app's **Secrets**, never in the repo.

## Evaluation
```bash
python eval/run_eval.py
```
Prints c/R, the Wilson 95% interval per model and results per question type, and saves full results in `eval/results/`.

## Out of scope
Demand forecasting and quantity discounts.

## Note
On the free tier the live app falls asleep when unused; the first load can take tens of seconds.
