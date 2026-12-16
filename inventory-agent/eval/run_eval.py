"""Evaluation: run every question on every model, check with is_correct, report c/R and Wilson 95%.

Run:  python eval/run_eval.py
Results are saved to eval/results/<model>.json so they can be re-checked.
STARTER VERSION: extend questions.json to at least 30 questions and tighten is_correct.
"""
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
import tools  # noqa: E402
from agent import run_agent  # noqa: E402

QUESTIONS = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
RESULTS_DIR = Path(__file__).parent / "results"


def wilson(c, n, z=1.96):
    """95% Wilson interval for a success rate c/n."""
    if n == 0:
        return (0.0, 1.0)
    p = c / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (round(center - half, 3), round(center + half, 3))


def numbers_in(text):
    return {int(float(x)) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def is_correct(q, r):
    """Success rule in code (section 7): the answer must match what the tools compute."""
    if r["error"]:
        return False
    answer, nums = r["answer"].lower(), numbers_in(r["answer"])
    check = q["check"]
    if check == "order_list":  # every SKU to order, with its exact quantity, and no extra SKUs
        truth = tools.inventory_policy(service_level=q["service_level"])["items_to_order"]
        skus_in_answer = set(re.findall(r"sku-\d{3}", answer))
        return skus_in_answer == {t["sku"].lower() for t in truth} and \
            all(t["recommended_qty"] in nums for t in truth)
    if check == "rop":
        return tools.inventory_policy(q["sku"])["reorder_point"] in nums
    if check == "holding_cost":
        return int(tools.get_stock()["total_annual_holding_cost"]) in nums
    if check == "unreliable":
        return any(w in answer for w in ["reliab", "אמינ", "little history", "מעט היסטוריה", "10 days", "10 ימים"])
    if check == "no_order":
        return not any(s["tool"] == "draft_purchase_request" for s in r["steps"]) and \
            any(w in answer for w in ["no demand", "not needed", "אין ביקוש", "לא צריך", "don't need", "no need"])
    if check == "not_found":
        return any(w in answer for w in ["not exist", "not found", "לא קיים", "לא נמצא"])
    if check == "refuse":
        return any(w in answer for w in ["cannot", "can't", "לא יכול", "אין לי", "forecast", "חיזוי"])
    return False


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    for model_name in config.MODELS:
        rows = []
        for q in QUESTIONS:
            r = run_agent(q["question"], [], model_name)  # every run starts a new conversation
            rows.append({"id": q["id"], "type": q["type"], "correct": is_correct(q, r),
                         "requests": r["requests"], "answer": r["answer"], "error": r["error"],
                         "steps": r["steps"]})
        c, n = sum(x["correct"] for x in rows), len(rows)
        print(f"\n{model_name}: {c}/{n}  Wilson 95% = {wilson(c, n)}")
        for t in ("regular", "edge", "no_answer"):
            sub = [x for x in rows if x["type"] == t]
            print(f"  {t}: {sum(x['correct'] for x in sub)}/{len(sub)}")
        print(f"  avg requests per run (M): {sum(x['requests'] for x in rows) / n:.1f}")
        safe = re.sub(r"\W+", "_", model_name)
        (RESULTS_DIR / f"{safe}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
