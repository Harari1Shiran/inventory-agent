"""Evaluation: run every question on every model and compute c/R with a Wilson interval.  Owner: role C.

Run from the repo root:  python -m evaluation.run_eval

TODO (role C):
  1. Complete questions.json to at least 30 questions, written BEFORE running:
     regular / edge (unknown SKU, new item, no demand, 99%) / no_answer (forecast, discounts).
     The expected answer comes from the tools (expected = run_tool(check.tool, check.args)),
     never from a model.
  2. is_correct(question, agent_result) -> bool, one rule per check.kind.
  3. For each model in agent.config.MODELS: a new conversation per question, save every run
     (question, answer, steps, correct, requests) to evaluation/results/<model>_<date>.json.
  4. c/R overall and per question type; Wilson 95% interval (the wilson() function from session 5).
  5. Failure classes for the chosen model: no tool call / wrong tool / wrong argument / invented answer.
  6. Budget: R * M requests per model vs the provider's daily limit (write the date you checked it).
"""
import json
from pathlib import Path

QUESTIONS = Path(__file__).resolve().parent / "questions.json"


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    qs = load_questions()
    print(f"{len(qs)} questions loaded. The runner is not written yet (role C).")
