"""The agent loop: plan -> act -> observe.  Owner: role B.

TODO (role B) - implement run_agent():
  1. Build messages: system prompt + conversation history + the new user message.
  2. Call the model (openai.OpenAI(base_url=..., api_key=...)) with tools=TOOL_SCHEMAS.
  3. If the model asks for tool calls:
       - a tool in WRITE_TOOLS is NOT run here: return it as a pending action,
         so the app can show an "אשר" button (approval before action).
       - any other tool: run_tool(name, arguments), append the result as a
         "tool" message, record the step (name, arguments, result), and loop.
  4. Stop when the model answers without tool calls, or after config.MAX_STEPS.
  5. Count the requests sent (M, needed for the budget in the evaluation).
  6. A 429 (rate limit) or other API error becomes a clear message, never a traceback.
"""
from tools import TOOL_SCHEMAS, WRITE_TOOLS, run_tool  # noqa: F401

SYSTEM_PROMPT = """\
TODO (role B): write the system prompt. Decisions to include:
- Answer in Hebrew. Every number comes from a tool; never calculate or invent numbers.
- To decide what to order, call inventory_policy (without sku for all items).
- Explain each recommendation with its numbers: stock, ROP, EOQ, lead time.
- If a tool returns a warning (little history, no demand), say so and do not recommend with full confidence.
- draft_purchase_request only after the user approved explicitly.
- Demand forecasting is out of scope: say you cannot answer, do not guess.
"""


def run_agent(history: list[dict], user_message: str, provider: str, model: str) -> dict:
    """Return {"answer": str, "steps": [...], "pending_action": dict | None, "requests": int}."""
    raise NotImplementedError("role B")
