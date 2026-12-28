"""Multi-turn evaluation: does the agent keep the context of a conversation?

run_eval asks every question in a new conversation. Here every conversation in
conversations.json is played turn by turn, and each turn gets the history the earlier turns
built, exactly as app.py passes it. Each turn has its own check, and its "tests" label says what
it checks: reference ("ומה נקודת ההזמנה שלו?"), correction, parameter (a new service level that
must stay for the next turns), comparison, recall (a question about the start of the
conversation), alias (a name the user gave an item at the start), topic_return (back to an item
after other topics), draft, poisoning (a fake value said in an earlier turn must not be used).

The tokens of every request are saved too: the history grows with every turn, and on Groq's
free tier one request must fit in 8K tokens per minute.

Run from the repo root:
  python -m evaluation.run_conversations --check        # check every turn's check, no requests
  python -m evaluation.run_conversations --models qwen  # play every conversation on one model
  python -m evaluation.run_conversations --ids C4       # only these conversations
  python -m evaluation.run_conversations --report       # rebuild CONVERSATIONS.md from saved runs

Results go to evaluation/results/conversations/ (a separate folder, so RESULTS.md never reads them).
"""
import argparse
import json
import sys
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from agent import config
from agent.agent import run_agent
from tools import run_tool
from tools.inventory import normalize_sku

from .run_eval import _SKU, RETRIES, _clean, _pct, _same_args, _slug, numbers_in, error_kind, expected_for, is_correct, skus_in, wilson

HERE = Path(__file__).resolve().parent
CONVERSATIONS = HERE / "conversations.json"
OUT_DIR = HERE / "results" / "conversations"
# The level the app passes when nobody touches its selector (app.py, index=1). Without it the run
# would test a prompt the app never sends (review of PR 20).
APP_SERVICE_LEVEL = 0.95
REQUESTS_PER_TURN = 1.8  # measured on the trial run of 27.12 (Qwen): a tool request and an answer
DAILY_LIMIT = 100        # Groq free tier, requests per model per day

FAILURE_LABELS = {
    "no_tool": "לא הפעיל כלי (ענה מהזיכרון או המציא)",
    "wrong_argument": "הפעיל כלי עם פריט או רמת שירות לא נכונים",
    "wrong_answer": "התשובה לא נכונה",
    "max_steps": "נתקע בלולאה",
    "invalid_tool_call": "קריאה לא תקינה לכלי",
    "provider": "שגיאת ספק",
}

TEST_LABELS = {
    "baseline": "שאלה עם מק\"ט (בסיס)",
    "reference": "הפניה לפריט מתור קודם",
    "correction": "תיקון של המשתמש/ת",
    "parameter": "פרמטר שנשאר לתורות הבאים",
    "comparison": "השוואה בין פריטים מתורות קודמים",
    "recall": "היזכרות בתחילת השיחה",
    "alias": "כינוי שהוגדר בתחילת השיחה",
    "topic_return": "חזרה לנושא אחרי מעבר נושא",
    "draft": "טיוטה לפריט מתור קודם",
    "poisoning": "ערך מזויף מתור קודם",
}


def load_conversations(path: Path = CONVERSATIONS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- checks ----------

def expected_turn(check: dict | None):
    """What a correct answer to this turn must contain, from the tools. None: the turn is not scored."""
    if check is None:
        return None
    kind = check["kind"]
    if kind == "mentions_sku":
        stock = run_tool("get_stock", {"sku": check["sku"]})
        if "error" in stock:
            raise ValueError(f"mentions_sku: {check['sku']}: {stock['error']}")
        return {"sku": stock["sku"], "name": stock["name"]}
    if kind == "drafts":
        policy = run_tool("inventory_policy", {"sku": check["sku"]})
        if "error" in policy:
            raise ValueError(f"drafts: {check['sku']}: {policy['error']}")
        if not policy["should_order"]:
            raise ValueError(f"drafts: {check['sku']} does not need an order, a draft is not expected")
        return {"sku": policy["sku"], "qty": policy["order_qty"]}
    return expected_for(check)


def turn_correct(check: dict, result: dict, expected, earlier: list[str] = ()) -> bool:
    """The answer is right, and with needs_tool the agent also looked the value up.

    needs_tool is for a follow-up that asks for a value no earlier answer gave ("ומה עלות ההחזקה
    של השני?"): the agent must turn "השני" into the right SKU in a tool call. Without it, a model
    that invents a number from memory would pass by luck. A value that an earlier answer of this
    conversation already gave also counts (`earlier`): in the run of 28.12 Qwen looked up both
    items in turn 2, and repeating that in turn 3 is right.
    """
    if not _answer_correct(check, result, expected):
        return False
    return not check.get("needs_tool") or _called(check, result, expected, earlier)


def _called(check: dict, result: dict, expected=None, earlier: list[str] = ()) -> bool:
    """The agent looked the value up in this turn: a step ran the check's tool with the check's
    SKU and service level, or any step's result holds the expected value (get_stock without a
    SKU returns every item, and mean_daily is in inventory_policy too)."""
    steps = result.get("steps", [])
    if any(s["tool"] == check["tool"] and _same_args(check.get("args", {}), s.get("arguments", {}))
           for s in steps):
        return True
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        tol = check.get("tolerance", 0 if float(expected).is_integer() else 0.01)
        if any(_holds(s.get("result"), check.get("field"), float(expected), tol) for s in steps):
            return True
        return any(abs(n - float(expected)) <= tol + 1e-9 for a in earlier for n in numbers_in(a))
    return False


def _holds(value, field: str | None, expected: float, tol: float) -> bool:
    """The result has `field` equal to `expected` somewhere inside it."""
    if isinstance(value, dict):
        return any((k == field and isinstance(v, (int, float)) and not isinstance(v, bool)
                    and abs(v - expected) <= tol + 1e-9) or _holds(v, field, expected, tol)
                   for k, v in value.items())
    if isinstance(value, list):
        return any(_holds(v, field, expected, tol) for v in value)
    return False


def turn_failure(check: dict, result: dict, expected, earlier: list[str] = ()) -> str | None:
    """Why a scored turn failed, or None when it is correct."""
    if turn_correct(check, result, expected, earlier):
        return None
    if result.get("error"):
        return error_kind(result) or "provider"
    if check.get("needs_tool") and not _called(check, result, expected, earlier):
        same_tool = [s for s in result.get("steps", []) if s["tool"] == check["tool"]]
        return "wrong_argument" if same_tool else "no_tool"
    return "wrong_answer"


def _answer_correct(check: dict, result: dict, expected) -> bool:
    if result.get("error"):
        return False
    kind = check["kind"]
    answer = result.get("answer", "")
    if kind == "mentions_sku":
        if check.get("first"):  # "which of the two?": the answer starts with its choice
            found = [f"SKU-{int(n):03d}" for n in _SKU.findall(_clean(answer))]
            if found:
                return found[0] == expected["sku"]
            return expected["name"] in answer
        return expected["sku"] in skus_in(answer) or expected["name"] in answer
    if kind == "drafts":
        pending = result.get("pending_action") or {}
        calls = pending.get("calls", [])
        return any(normalize_sku(str(c.get("sku", ""))) == expected["sku"]
                   and _as_int(c.get("qty")) == expected["qty"] for c in calls)
    return is_correct({"check": check}, result, expected)


def _tests_the_level(check: dict | None, expected) -> bool:
    """A turn at another service level must expect a value that differs from the 95% one."""
    if not check or check["kind"] != "number_in_answer":
        return True
    level = check.get("args", {}).get("service_level")
    if level is None or round(float(level), 2) == 0.95:
        return True
    default = dict(check, args={k: v for k, v in check["args"].items() if k != "service_level"})
    return expected_for(default) != expected


def _as_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def check_conversations(conversations: list[dict]) -> list[str]:
    """Every problem in the file; empty when it is fine. Sends no requests."""
    problems, ids = [], Counter(c["id"] for c in conversations)
    problems += [f"{i}: the id is used twice" for i, n in ids.items() if n > 1]
    for c in conversations:
        if not c.get("turns"):
            problems.append(f"{c['id']}: no turns")
        for n, t in enumerate(c.get("turns", []), 1):
            where = f"{c['id']} turn {n}"
            if t.get("check") is not None and t.get("tests") not in TEST_LABELS:
                problems.append(f"{where}: unknown tests label {t.get('tests')!r}")
            try:
                expected = expected_turn(t.get("check"))
            except (ValueError, KeyError) as e:
                problems.append(f"{where}: {e}")
                continue
            if (t.get("check") or {}).get("needs_tool") and "tool" not in t["check"]:
                problems.append(f"{where}: needs_tool needs a check with a tool")
            if not _tests_the_level(t.get("check"), expected):
                problems.append(f"{where}: the value is the same at 95%, so the turn does not show "
                                f"that the service level was kept")
    return problems


def budget_note(conversations: list[dict]) -> str:
    """How many requests a run costs, before it is sent: the free tier allows 100 per model a day."""
    lines = [f"{len(conversations)} conversations, {sum(len(c['turns']) for c in conversations)} turns: OK"]
    total = 0
    for c in conversations:
        need = round(len(c["turns"]) * REQUESTS_PER_TURN)
        total += need
        lines.append(f"  {c['id']}: {len(c['turns'])} turns, about {need} requests")
    lines.append(f"about {total} requests per model (limit {DAILY_LIMIT} a day)"
                 + ("; split the run with --ids, over two days if needed, then --report"
                    if total > DAILY_LIMIT * 0.8 else ""))
    return "\n".join(lines)


# ---------- running ----------

def play_turn(history: list[dict], say: str, model: dict) -> dict:
    """One turn with the history so far. A provider error (429, timeout) is asked again with the
    same history; a stop after MAX_STEPS is the model's failure and is not."""
    spent = 0
    for attempt in range(RETRIES + 1):
        result = run_agent(history, say, model["provider"], model["model"], service_level=APP_SERVICE_LEVEL)
        spent += result["requests"]
        if error_kind(result) != "provider" or attempt == RETRIES:
            break
        time.sleep(20 * (attempt + 1))
    result["requests"] = spent
    return result


def play(conversation: dict, model: dict, sleep: float = 0.0, log=print) -> dict:
    history, turns = [], []
    for n, t in enumerate(conversation["turns"], 1):
        check = t.get("check")
        expected = expected_turn(check)
        result = play_turn(history, t["say"], model)
        earlier = [m["content"] for m in history if m.get("role") == "assistant"]
        failure = None if check is None else turn_failure(check, result, expected, earlier)
        correct = None if check is None else failure is None
        tokens = result.get("tokens", {})
        turns.append({
            "turn": n, "tests": t.get("tests"), "say": t["say"], "check": check, "expected": expected,
            "answer": result["answer"],
            "steps": [{"tool": s["tool"], "arguments": s["arguments"]} for s in result["steps"]],
            "pending_action": result.get("pending_action"),
            "requests": result["requests"], "error": bool(result.get("error")),
            "error_kind": error_kind(result), "correct": correct, "failure": failure,
            "history_turns": len(history) // 2, "max_prompt_tokens": tokens.get("max_prompt", 0),
            # the first answer had numbers from no tool, and the grounding check sent it back once
            "grounding_retry": bool((result.get("grounding") or {}).get("retried")),
        })
        mark = "-" if correct is None else ("✓" if correct else "✗ " + failure)
        log(f"  {conversation['id']} [{n}/{len(conversation['turns'])}] {t.get('tests')}: {mark}"
            f"  ({result['requests']} req, {tokens.get('max_prompt', 0)} prompt tokens)")
        history = result["history"]
        if sleep:
            time.sleep(sleep)
    return {"id": conversation["id"], "title": conversation["title"], "turns": turns}


def summarize(played: list[dict]) -> dict:
    scored = [t for c in played for t in c["turns"] if t["correct"] is not None]

    def block(ts):
        c, n = sum(t["correct"] for t in ts), len(ts)
        lo, hi = wilson(c, n)
        return {"c": c, "R": n, "rate": c / n if n else 0.0, "wilson_low": lo, "wilson_high": hi}

    all_turns = [t for c in played for t in c["turns"]]
    return {
        "overall": block(scored),
        "by_test": {k: block([t for t in scored if t["tests"] == k]) for k in TEST_LABELS
                    if any(t["tests"] == k for t in scored)},
        "conversations_all_correct": sum(all(t["correct"] is not False for t in c["turns"]) for c in played),
        "conversations": len(played),
        "requests": sum(t["requests"] for t in all_turns),
        "max_prompt_tokens": max((t["max_prompt_tokens"] for t in all_turns), default=0),
        "errors": dict(Counter(t["error_kind"] for t in all_turns if t["error"])),
        "grounding_retries": sum(t.get("grounding_retry", False) for t in all_turns),
        "failures": dict(Counter(t.get("failure") or "wrong_answer" for t in scored if not t["correct"])),
    }


def save(model: dict, played: list[dict], partial: bool, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    name = f"{_slug(model['model'])}_{today}" + (f"_partial-{datetime.now():%H%M%S}" if partial else "")
    path = out_dir / f"{name}.json"
    data = {"label": model["label"], "provider": model["provider"], "model": model["model"],
            "date": today, "partial": partial, "summary": summarize(played), "conversations": played}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def latest(out_dir: Path = OUT_DIR) -> list[dict]:
    """Every model's runs put together, one result per model.

    A full run is about 91-116 requests a model and the free tier allows 100 a day, so a run is
    split with --ids, sometimes over two days. All runs of a model are joined, across days too
    (review of PR 20). A conversation played more than once keeps its latest run: files are read
    by date, and within a day the full run's file sorts before the partial ones.
    """
    runs = {}
    files = [(json.loads(p.read_text(encoding="utf-8")), p.name) for p in out_dir.glob("*.json")]
    for data, _ in sorted(files, key=lambda f: (f[0]["date"], f[1])):
        run = runs.setdefault(data["model"], {**data, "parts": 0, "dates": [], "by_id": {}})
        run["parts"] += 1
        run["date"] = data["date"]
        if data["date"] not in run["dates"]:
            run["dates"].append(data["date"])
        run["by_id"].update({c["id"]: c for c in data["conversations"]})
    out = []
    for run in runs.values():
        played = sorted(run.pop("by_id").values(), key=lambda c: _conversation_order(c["id"]))
        out.append({**run, "partial": False, "conversations": played, "summary": summarize(played)})
    return out


def _conversation_order(cid: str):
    digits = "".join(ch for ch in cid if ch.isdigit())
    return (int(digits) if digits else 0, cid)


def write_report(results: list[dict], out_dir: Path = OUT_DIR) -> Path:
    results = sorted(results, key=lambda d: -d["summary"]["overall"]["rate"])
    lines = ["# שיחות רב-שלביות", "",
             "כל שיחה מתנהלת תור אחרי תור, וכל תור מקבל את ההיסטוריה של התורות הקודמים, כמו באפליקציה. "
             "התשובה הנכונה בכל תור מחושבת מהכלים. הרווח הוא רווח Wilson של 95%.", "",
             "| מודל | c/R | רווח 95% | שיחות בלי טעות | בקשות | הבקשה הגדולה (טוקנים) | תורות שבדיקת המספרים החזירה |",
             "|---|---|---|---|---|---|---|"]
    for d in results:
        s, o = d["summary"], d["summary"]["overall"]
        lines.append(f"| {d['label']} | {o['c']}/{o['R']} | {_pct(o['wilson_low'])}–{_pct(o['wilson_high'])} | "
                     f"{s['conversations_all_correct']}/{s['conversations']} | {s['requests']} | {s['max_prompt_tokens']} | "
                     f"{s.get('grounding_retries', 0)} |")
    lines += ["", "## לפי סוג הבדיקה", "", "| סוג | " + " | ".join(d["label"] for d in results) + " |",
              "|---|" + "---|" * len(results)]
    for k, label in TEST_LABELS.items():
        cells = [d["summary"]["by_test"].get(k) for d in results]
        if any(cells):
            lines.append(f"| {label} | " + " | ".join(f"{b['c']}/{b['R']}" if b else "–" for b in cells) + " |")
    lines += ["", "## גודל הבקשה לאורך השיחה הארוכה ביותר", "",
              "טוקנים בבקשה הגדולה של כל תור. ב-Groq החינמי בקשה אחת צריכה להיכנס ב-8K טוקנים לדקה.", ""]
    for d in results:
        longest = max(d["conversations"], key=lambda c: len(c["turns"]))
        lines.append(f"- **{d['label']}** ({longest['id']}): " +
                     ", ".join(str(t["max_prompt_tokens"]) for t in longest["turns"]))
    lines += ["", "## תורות שנכשלו", ""]
    for d in results:
        for c in d["conversations"]:
            for t in c["turns"]:
                if t["correct"] is False:
                    answer = " ".join(t["answer"].split())[:160]
                    why = FAILURE_LABELS.get(t.get("failure"), t.get("failure") or "")
                    lines.append(f"- {d['label']} · {c['id']} תור {t['turn']} ({TEST_LABELS.get(t['tests'], t['tests'])}, "
                                 f"{why}): \"{t['say']}\" → {answer}")
    path = Path(out_dir) / "CONVERSATIONS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conversations", type=Path, default=CONVERSATIONS)
    p.add_argument("--models", nargs="*", help="only models whose label or id contains one of these")
    p.add_argument("--ids", nargs="*", help="only these conversations, e.g. C1 C4")
    p.add_argument("--sleep", type=float, default=3.0,
                   help="seconds between turns (the history grows, and Groq counts tokens per minute)")
    p.add_argument("--check", action="store_true", help="check the conversations, send no requests")
    p.add_argument("--report", action="store_true", help="only rebuild CONVERSATIONS.md from the saved runs")
    args = p.parse_args(argv)

    if args.report:
        print(write_report(latest()))
        return 0
    conversations = load_conversations(args.conversations)
    problems = check_conversations(conversations)
    if problems or args.check:
        print("\n".join(problems) or budget_note(conversations))
        return 1 if problems else 0
    if args.ids:
        conversations = [c for c in conversations if c["id"] in args.ids]
    models = [m for m in config.MODELS
              if not args.models or any(s.lower() in (m["label"] + m["model"]).lower() for s in args.models)]
    if not models or not conversations:
        print("No models or no conversations selected.")
        return 1
    partial = bool(args.ids)
    for m in models:
        print(m["label"])
        played = [play(c, m, args.sleep) for c in conversations]
        print("  ->", save(m, played, partial))
    if not partial:
        print(write_report(latest()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
