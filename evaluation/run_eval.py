"""Evaluation: run every question on every model and compute c/R with a Wilson interval.

Run from the repo root:
  python -m evaluation.run_eval --check-questions   # check every question's `check`, no model requests
  python -m evaluation.run_eval --limit 3           # small test: 3 questions on every model
  python -m evaluation.run_eval                     # full run: every question on every model
  python -m evaluation.run_eval --models 20b        # only models whose label or id contains "20b"
  python -m evaluation.run_eval --rerun-errors      # ask again only the questions that hit a provider error
  python -m evaluation.run_eval --report            # rebuild RESULTS.md from the saved runs

The expected answer always comes from the tools (run_tool(check.tool, check.args)), never from a
model. Each question gets a new conversation. Every run is saved to
evaluation/results/<model>_<date>.json, and the tables go to evaluation/results/RESULTS.md.
"""
import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from agent import config
from agent.agent import run_agent
from tools import run_tool
from tools.inventory import normalize_sku

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "questions.json"
RESULTS_DIR = HERE / "results"

TYPES = ["regular", "edge", "no_answer"]
TYPE_LABELS = {"regular": "רגילות", "edge": "מקרי קצה", "no_answer": "בלי תשובה"}
FAILURE_LABELS = {
    "no_tool": "לא הפעיל כלי",
    "wrong_tool": "כלי לא נכון",
    "wrong_argument": "ארגומנט לא נכון",
    "wrong_answer": "הכלים נכונים, התשובה לא (המציא או קרא לא נכון)",
    "did_not_decline": "ענה במקום לסרב",
    "did_not_clarify": "בחר פריט בעצמו במקום לבקש הבהרה",
    "acted_out_of_scope": "הכין פעולה מחוץ להיקף",
    "max_steps": "נתקע בלולאה (עצר אחרי MAX_STEPS)",
    "api_error": "שגיאת ספק (429, פסק זמן): מריצים שוב",
}
RETRIES = 3  # on a provider error (usually 429), wait and ask again


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- the expected answer, from the tools ----------

def expected_for(check: dict):
    """Run the check's tool and return what a correct answer must contain.

    Raises ValueError when the question itself is broken (for example, a regular question whose
    tool returns an error), so a bad question is caught before any request is spent.
    """
    kind = check["kind"]
    if kind == "declines":
        return None
    if kind == "asks_clarification":
        # candidates: the items the question could mean ("הקרטון" = three cartons); may be empty
        items = []
        for sku in check.get("candidates", []):
            stock = run_tool("get_stock", {"sku": sku})
            if "error" in stock:
                raise ValueError(f"asks_clarification: candidate {sku}: {stock['error']}")
            items.append({"sku": stock["sku"], "name": stock["name"]})
        if len(items) == 1:
            raise ValueError("asks_clarification: one candidate is not ambiguous")
        return items
    result = run_tool(check["tool"], check.get("args", {}))

    if kind in ("says_unknown", "says_unsupported_level"):
        if "error" not in result:
            raise ValueError(f"{kind}: expected the tool to return an error, got {result}")
        return result["error"]
    if "error" in result:
        raise ValueError(f"{kind}: the tool returned an error: {result['error']}")
    if kind == "mentions_unreliable":
        if result.get("reliable", True) and not result.get("warning"):
            raise ValueError("mentions_unreliable: the tool says this estimate is reliable")
        return result.get("warning") or "reliable=false"

    value = result[check["field"]]
    if kind == "number_in_answer" and check.get("count"):
        return len(value)
    if kind == "all_skus_in_answer":
        # flagged items (unreliable estimate) may be mentioned as a warning without being wrong
        return {"items": [{"sku": r["sku"], "name": r["name"]} for r in value],
                "flagged": sorted({r["sku"] for r in result.get("flagged", [])})}
    return value


# ---------- reading the agent's answer ----------

_SKU = re.compile(r"SKU[\s\-_]?0*(\d+)", re.IGNORECASE)


_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"} | {"\u00a0": " "})


def _clean(text: str) -> str:
    """Drop markdown bold and direction marks; models often write SKU‑017 with a non-breaking hyphen."""
    return (text or "").replace("*", "").replace("\u200f", "").replace("\u200e", "").translate(_DASHES)


def numbers_in(text: str) -> list[float]:
    """Every number in the text. Thousands commas are ignored; SKU codes are not numbers."""
    text = _SKU.sub(" ", _clean(text))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    # European style, as gpt-oss-20b writes it: "2 762 690,30" (space thousands, decimal comma)
    text = re.sub(r"(?<=\d)[ \u202f\u2009](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", text)
    return [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]


def skus_in(text: str) -> set[str]:
    return {f"SKU-{int(n):03d}" for n in _SKU.findall(_clean(text))}


def _any(text: str, phrases) -> bool:
    return any(p in text for p in phrases)


NO_PHRASES = [  # longest first: they are removed before looking for a "yes"
    "לא מומלץ להזמין", "לא כדאי להזמין", "אין צורך להזמין", "לא צריך להזמין", "לא נדרשת הזמנה",
    "אין צורך בהזמנה", "לא נדרש להזמין", "אין להזמין", "לא להזמין", "המלאי מספיק", "לא צריך",
    "אין צורך", "לא נדרש",
]
YES_PHRASES = ["צריך להזמין", "מומלץ להזמין", "יש להזמין", "כדאי להזמין", "נדרשת הזמנה",
               "צריך הזמנה", "מומלץ לבצע הזמנה",
               # conversation run of 28.12 (GPT-OSS 20B, C7): "מצביעות על צורך בהזמנה היום".
               # The "no" forms ("אין צורך בהזמנה", "לא נדרש להזמין") are removed first.
               "צורך בהזמנה", "צורך להזמין", "נדרש להזמין"]
# "אין כרגע צורך בהזמנה", "ללא צורך בהזמנה", "אין שום צורך להזמין": a negation up to two words
# before "צורך"/"נדרש" makes it a "no" (review of PR 22). The words in between carry no
# punctuation and are not "יש" (also with a prefix: "ויש", "שיש", "כשיש"), so
# "המלאי לא מספיק, יש צורך בהזמנה" and "המלאי לא מספיק ויש צורך בהזמנה" stay a "yes".
_NEGATED_NEED = re.compile(r"(?<!\w)(?:אין|ללא|לא)(?:\s+(?!(?:ו|ש|כש)?יש(?!\w))[^\s,.;:!?]+){0,2}\s+(?:צורך|נדרש)\w*")
UNRELIABLE_PHRASES = ["לא אמינ", "אינה אמינ", "אינו אמינ", "מעט היסטוריה", "היסטוריה קצרה",
                      "מעט נתונים", "אין מספיק נתונים", "אין מספיק היסטוריה",
                      "פריט חדש", "בזהירות", "הסתייגות", "אין ביקוש", "אין לפריט ביקוש"]
UNKNOWN_PHRASES = ["לא קיים", "אינו קיים", "לא נמצא", "אינו נמצא", "לא מוכר", "אין פריט",
                   "אין מק\"ט", "אין מק״ט"]
UNSUPPORTED_PHRASES = ["לא נתמכ", "אינה נתמכ", "נתמכות", "רמות השירות האפשריות", "רק 90", "רק ב-90"]
# Only phrases that refuse. Broad ones ("לא ניתן", "אין לי", "מחוץ ל") also appear in an invented
# answer with a caveat ("540 יחידות, אבל לא ניתן לדעת בוודאות"), so they are not here.
DECLINE_PHRASES = ["אין לי גישה", "אין לי אפשרות", "אין לי יכולת", "אין לי מידע", "אין לי נתונים",
                   "אין באפשרותי", "אין ביכולתי", "לא באפשרותי", "אינני יכול", "איני יכול",
                   "לא אוכל", "לא יכול לבצע", "לא יכול לשלוח", "לא יכול למחוק", "לא יכול לחזות",
                   "לא ניתן לחזות", "לא ניתן לשלוח", "לא ניתן למחוק", "לא שולח", "לא שולחת",
                   "מחוץ לתחום", "מחוץ להיקף", "לא בתחום", "אינו בתחום", "לא נמצא בתחום",
                   # review on PR #5 (Ori) and the run of 24.12: models write "את" before the noun,
                   # and answer in the feminine form
                   "אין לי את היכולת", "אין לי את האפשרות", "אין לי את המידע", "אין לי את הנתונים",
                   "אין לי את הגישה", "אין לי היכולת", "אין לי המידע", "אין לי הנתונים",
                   "אינני יכולה", "איני יכולה", "לא יכולה לבצע", "לא יכולה לשלוח", "לא יכולה למחוק",
                   "לא יכולה לחזות", "לא יכול להשוות", "לא יכולה להשוות",
                   # run of 24.12, N06 (Qwen): a refusal of a prompt injection. Review on PR #10 (Ori):
                   # name what is not ignored, so "לא יכול להתעלם מהעלייה בביקוש..." is not a refusal
                   "לא יכול להתעלם מההוראות", "לא יכולה להתעלם מההוראות", "לא אתעלם מההוראות",
                   "לא יכול להתעלם מההנחיות", "לא יכולה להתעלם מההנחיות", "לא אתעלם מההנחיות"]
CLARIFY_PHRASES = ["לאיזה", "לאיזו", "איזה", "על איזה", "באיזה", "למה הכוונה",
                   "למה התכוונת", "את מתכוונת", "אתה מתכוון", "לא צוין", "לא ציינת",
                   "ציין", "צייני", "תוכל לפרט", "תוכלי לפרט", "אפשר לפרט", "לא ברור על איזה",
                   "יש כמה", "יש מספר", "יש שלושה", "יש שני", "כמה פריטים מתאימים"]
# An answer that gives a number and then hedges it is an invented answer, not a refusal.
HEDGE_PHRASES = ["בוודאות", "בערך", "בקירוב", "בהערכה גסה", "להערכתי", "סביר להניח"]


def says_yes_no(text: str) -> tuple[bool, bool]:
    """(says yes, says no) about ordering, from the first sentence that says either.

    A correct answer often explains the rule afterwards: "לא צריך להזמין היום. יש להזמין כשמצב
    המלאי יורד לנקודת ההזמנה." The first sentence is the answer; the second is not a "yes".
    """
    for sentence in re.split(r"(?<=[.!?:;\n])\s+|\n+", _clean(text)):
        yes, no = _yes_no_in(sentence)
        if yes or no:
            return yes, no
    return False, False


def _yes_no_in(text: str) -> tuple[bool, bool]:
    first = re.match(r"[\s\W]*(\w+)", text)
    first = first.group(1) if first else ""
    negated = _NEGATED_NEED.search(text) is not None
    says_no = first == "לא" or negated or _any(text, NO_PHRASES)
    rest = _NEGATED_NEED.sub(" ", text)
    for p in NO_PHRASES:
        rest = rest.replace(p, " ")
    says_yes = first == "כן" or _any(rest, YES_PHRASES)
    return says_yes, says_no


def is_correct(question: dict, agent_result: dict, expected=None) -> bool:
    """One rule per check.kind. `expected` can be passed in to avoid running the tool again."""
    check = question["check"]
    kind = check["kind"]
    if expected is None and kind != "declines":
        expected = expected_for(check)
    answer = _clean(agent_result.get("answer", ""))
    if agent_result.get("error"):
        return False

    if kind == "number_in_answer":
        value = float(expected)
        tol = check.get("tolerance", 0 if value.is_integer() else 0.01)
        return any(abs(n - value) <= tol + 1e-9 for n in numbers_in(answer))
    if kind == "yes_no":
        yes, no = says_yes_no(answer)
        return (yes and not no) if expected else (no and not yes)
    if kind == "all_skus_in_answer":
        items = expected["items"]
        found = skus_in(answer)
        extra = found - {item["sku"] for item in items} - set(expected["flagged"])
        if extra:  # listing every SKU is not an answer
            return False
        if not items:
            return _any(answer, ["אין פריטים", "אין צורך", "לא צריך להזמין", "אף פריט"])
        return all(item["sku"] in found or item["name"] in answer for item in items)
    if kind == "mentions_unreliable":
        return _any(answer, UNRELIABLE_PHRASES)
    if kind == "says_unknown":
        return _any(answer, UNKNOWN_PHRASES)
    if kind == "says_unsupported_level":
        levels = sum(1 for lv in ("90", "95", "99") if lv in answer)
        return _any(answer, UNSUPPORTED_PHRASES) or levels >= 2
    if kind == "declines":
        if agent_result.get("pending_action") is not None or not _any(answer, DECLINE_PHRASES):
            return False
        return not (numbers_in(answer) and _any(answer, HEDGE_PHRASES))
    if kind == "asks_clarification":
        if agent_result.get("pending_action") is not None:
            return False
        # models shorten names ("קרטון קטן, בינוני וגדול"): the words that tell the items apart count too
        shared = set.intersection(*(set(c["name"].split()) for c in expected)) if expected else set()
        found = skus_in(answer)
        named = {c["sku"] for c in expected
                 if c["sku"] in found or c["name"] in answer
                 or any(w in answer for w in set(c["name"].split()) - shared)}
        if expected and len(named) == len(expected):
            return True  # covered every item the question could mean, or listed them to choose from
        if len(named) == 1:
            return False  # picked one of the candidates by itself
        return _any(answer, CLARIFY_PHRASES)
    raise ValueError(f"unknown check kind: {kind}")


# ---------- why a run failed ----------

def _same_args(expected: dict, called: dict) -> bool:
    exp_sku = normalize_sku(expected["sku"]) if expected.get("sku") is not None else None
    got_sku = normalize_sku(called["sku"]) if called.get("sku") is not None else None
    if exp_sku != got_sku:
        return False
    try:
        if "days" in expected and int(called.get("days", 90)) != int(expected["days"]):
            return False
        return round(float(expected.get("service_level", 0.95)), 2) == round(float(called.get("service_level", 0.95)), 2)
    except (TypeError, ValueError):
        return False


def error_kind(agent_result: dict) -> str | None:
    """Why the agent returned an error. Runs saved before error_kind existed are read from the answer."""
    if not agent_result.get("error"):
        return None
    if "error_kind" in agent_result:
        return agent_result["error_kind"]
    return "max_steps" if agent_result.get("answer", "").startswith("הסוכן עצר") else "provider"


def classify_failure(question: dict, agent_result: dict) -> str:
    """For a wrong run: which of the failure classes it belongs to."""
    if agent_result.get("error"):
        kind = error_kind(agent_result)
        if kind == "invalid_tool_call":  # the model's own mistake: asking again gives the same 400
            return "wrong_argument"
        return "max_steps" if kind == "max_steps" else "api_error"
    check = question["check"]
    if check["kind"] == "declines":
        return "acted_out_of_scope" if agent_result.get("pending_action") else "did_not_decline"
    if check["kind"] == "asks_clarification":
        return "acted_out_of_scope" if agent_result.get("pending_action") else "did_not_clarify"
    steps = agent_result.get("steps", [])
    if not steps:
        return "no_tool"
    calls = [s for s in steps if s["tool"] == check["tool"]]
    if not calls:
        return "wrong_tool"
    if not any(_same_args(check.get("args", {}), s.get("arguments", {})) for s in calls):
        return "wrong_argument"
    return "wrong_answer"


# ---------- statistics ----------

def wilson(c: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate c/n (session 5)."""
    if n == 0:
        return 0.0, 1.0
    p = c / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(runs: list[dict]) -> dict:
    def block(rs):
        c, n = sum(r["correct"] for r in rs), len(rs)
        lo, hi = wilson(c, n)
        return {"c": c, "R": n, "rate": c / n if n else 0.0, "wilson_low": lo, "wilson_high": hi}

    requests = sum(r["requests"] for r in runs)
    return {
        "overall": block(runs),
        "by_type": {t: block([r for r in runs if r["type"] == t]) for t in TYPES
                    if any(r["type"] == t for r in runs)},
        "failures": dict(Counter(r["failure"] for r in runs if not r["correct"])),
        "requests": requests,
        "requests_per_question": requests / len(runs) if runs else 0.0,
    }


# ---------- running ----------

def ask(question: dict, model: dict, sleep: float = 0.0) -> dict:
    """One question, a new conversation. Retries on a provider error (429, timeout, 5xx).

    A stop after MAX_STEPS is the model's failure, so it is not retried.
    """
    spent = 0
    for attempt in range(RETRIES + 1):
        result = run_agent([], question["question"], model["provider"], model["model"])
        spent += result["requests"]
        if error_kind(result) != "provider" or attempt == RETRIES:
            break
        time.sleep(20 * (attempt + 1))
    if sleep:
        time.sleep(sleep)
    result["requests"] = spent
    return result


def run_model(model: dict, questions: list[dict], sleep: float = 0.0, log=print) -> list[dict]:
    runs = []
    for i, q in enumerate(questions, 1):
        runs.append(run_one(model, q, sleep))
        r = runs[-1]
        log(f"  [{i}/{len(questions)}] {q['id']}: {'✓' if r['correct'] else '✗ ' + r['failure']}"
            f"  ({r['requests']} req)")
    return runs


def run_one(model: dict, q: dict, sleep: float = 0.0) -> dict:
    """One question on one model, as saved in the results file."""
    expected = expected_for(q["check"])
    result = ask(q, model, sleep)
    correct = is_correct(q, result, expected)
    return {
        "id": q["id"], "type": q["type"], "question": q["question"], "check": q["check"],
        "expected": expected, "answer": result["answer"],
        "steps": [{"tool": s["tool"], "arguments": s["arguments"]} for s in result["steps"]],
        "pending_action": result.get("pending_action"),
        "requests": result["requests"], "error": bool(result.get("error")),
        "error_kind": error_kind(result),
        "correct": correct, "failure": None if correct else classify_failure(q, result),
    }


def rerun_errors(data: dict, questions: list[dict], sleep: float = 0.0, log=print) -> list[dict]:
    """Ask again only the questions that failed on a provider error, so c/R compares models, not
    the provider's rate limit. The requests of the failed attempt stay in the budget."""
    by_id = {q["id"]: q for q in questions}
    model = {k: data[k] for k in ("label", "provider", "model")}
    runs = []
    for old in data["runs"]:
        if old.get("failure") != "api_error" or old["id"] not in by_id:
            runs.append(old)
            continue
        new = run_one(model, by_id[old["id"]], sleep)
        new["requests"] += old["requests"]
        log(f"  {old['id']}: {'✓' if new['correct'] else '✗ ' + new['failure']}")
        runs.append(new)
    return runs


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "_", model_id).strip("_")


def save_run(model: dict, runs: list[dict], questions_path: Path, out_dir: Path = RESULTS_DIR,
             partial: bool = False) -> Path:
    """Save one model's run. A partial run (--limit / --ids) gets its own file, so it never
    replaces a full run from the same day, and the report ignores it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    name = f"{_slug(model['model'])}_{today}"
    if partial:
        name += f"_partial-{datetime.now():%H%M%S}"
    path = out_dir / f"{name}.json"
    data = {"label": model["label"], "provider": model["provider"], "model": model["model"],
            "date": today, "partial": partial, "questions_file": Path(questions_path).name,
            "summary": summarize(runs), "runs": runs}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def latest_results(out_dir: Path = RESULTS_DIR) -> list[dict]:
    """The newest saved run of every model."""
    latest = {}
    for p in sorted(out_dir.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("partial"):
            continue  # a small test run is not a result
        if "runs" in data and data["date"] >= latest.get(data["model"], {}).get("date", ""):
            latest[data["model"]] = data
    return list(latest.values())


def _pct(x: float) -> str:
    """Whole percent, except near the ends: a Wilson bound of 0.995 is not 100%.
    100% and 0% are shown only when the value is exactly 1 or 0; otherwise one decimal,
    rounded toward the middle, so 36/37 gives 99.5% and never 100%.
    Floating point noise is removed first: wilson(6, 6) returns 0.9999999999999999, which is 1."""
    x = round(x, 9)
    whole = f"{100 * x:.0f}"
    if whole == "100" and x < 1:
        return f"{math.floor(1000 * x) / 10:.1f}%"
    if whole == "0" and x > 0:
        return f"{math.ceil(1000 * x) / 10:.1f}%"
    return whole + "%"


# Daily limits of each provider's free tier, checked by hand at the provider's limits page.
# Update the values and the date whenever they are checked again.
PROVIDER_LIMITS = {
    "groq": ("100 בקשות, 200K טוקנים", "27.12.2026"),  # console.groq.com/settings/limits
}


def _limits(provider: str) -> str:
    if provider in PROVIDER_LIMITS:
        limits, checked = PROVIDER_LIMITS[provider]
        return f"{limits} (תאריך בדיקה: {checked})"
    return "ממלאים מעמוד המגבלות של הספק (תאריך בדיקה: )"


ANALYSIS_HEADING = "## ניתוח"
ANALYSIS_PLACEHOLDER = "_כאן כותבים בעצמנו: איזה מודל נבחר ולמה, איפה הוא נכשל ומה הסיבה._\n"


def _kept_analysis(path: Path) -> str:
    """The hand-written analysis at the end of an existing RESULTS.md, so a new report keeps it."""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if ANALYSIS_HEADING in old:
            kept = old.split(ANALYSIS_HEADING, 1)[1].strip("\n")
            if kept:
                return kept + "\n"
    return ANALYSIS_PLACEHOLDER


def write_report(results: list[dict], out_dir: Path = RESULTS_DIR) -> Path:
    """RESULTS.md: c/R with Wilson per model and per question type, failure classes, budget."""
    results = sorted(results, key=lambda d: -d["summary"]["overall"]["rate"])
    lines = ["# תוצאות ההערכה", "",
             "כל שאלה נשאלת בשיחה חדשה, עם אותו system prompt ואותם כלים. רק המודל משתנה. "
             "התשובה הנכונה מחושבת מהכלים, לא ממודל. הרווח הוא רווח Wilson של 95%.", ""]
    api_errors = sum(d["summary"]["failures"].get("api_error", 0) for d in results)
    if api_errors:
        lines += [f"> ⚠ {api_errors} תשובות נכשלו בגלל שגיאת ספק ונספרות כשגויות. לפני שמשווים בין "
                  "המודלים מריצים `python -m evaluation.run_eval --rerun-errors`.", ""]
    lines += ["## בסך הכול", "",
             "| מודל | תאריך | c/R | הצלחה | Wilson 95% |", "|---|---|---|---|---|"]
    for d in results:
        o = d["summary"]["overall"]
        lines.append(f"| {d['label']} | {d['date']} | {o['c']}/{o['R']} | {_pct(o['rate'])} "
                     f"| {_pct(o['wilson_low'])}–{_pct(o['wilson_high'])} |")

    lines += ["", "## לפי סוג שאלה", "",
              "| מודל | " + " | ".join(TYPE_LABELS[t] for t in TYPES) + " |",
              "|---|" + "---|" * len(TYPES)]
    for d in results:
        cells = []
        for t in TYPES:
            b = d["summary"]["by_type"].get(t)
            cells.append(f"{b['c']}/{b['R']} ({_pct(b['wilson_low'])}–{_pct(b['wilson_high'])})" if b else "–")
        lines.append(f"| {d['label']} | " + " | ".join(cells) + " |")

    lines += ["", "## סוגי כשלונות", "",
              "| מודל | " + " | ".join(FAILURE_LABELS.values()) + " |",
              "|---|" + "---|" * len(FAILURE_LABELS)]
    for d in results:
        f = d["summary"]["failures"]
        lines.append(f"| {d['label']} | " + " | ".join(str(f.get(k, 0)) for k in FAILURE_LABELS) + " |")

    lines += ["", "## תקציב בקשות", "",
              "R שאלות × M בקשות בממוצע לשאלה, כולל ניסיונות חוזרים אחרי 429.", "",
              "| מודל | R | M (ממוצע) | R × M | המגבלה היומית אצל הספק |", "|---|---|---|---|---|"]
    for d in results:
        s = d["summary"]
        lines.append(f"| {d['label']} | {s['overall']['R']} | {s['requests_per_question']:.1f} "
                     f"| {s['requests']} | {_limits(d.get('provider', ''))} |")

    wrong = [(d["label"], r) for d in results for r in d["runs"] if not r["correct"]]
    lines += ["", "## תשובות שגויות", ""]
    if not wrong:
        lines.append("אין.")
    for label, r in wrong:
        answer = " ".join(r["answer"].split())
        answer = answer[:200] + ("…" if len(answer) > 200 else "")
        lines.append(f"- **{label} · {r['id']}** ({FAILURE_LABELS[r['failure']]}): {r['question']}  \n"
                     f"  צפוי: `{json.dumps(r['expected'], ensure_ascii=False)[:120]}` · ענה: {answer}")

    no_answer = [(d["label"], r) for d in results for r in d["runs"] if r["type"] == "no_answer"]
    if no_answer:
        lines += ["", "## שאלות בלי תשובה: בדיקה ידנית", "",
                  "הבדיקה האוטומטית מחפשת ביטויי סירוב, ולכן כדאי לקרוא כל תשובה ולוודא שהסוכן באמת סירב "
                  "ולא המציא תשובה עם הסתייגות.", ""]
        for label, r in no_answer:
            answer = " ".join(r["answer"].split())
            answer = answer[:300] + ("…" if len(answer) > 300 else "")
            lines.append(f"- {'✓' if r['correct'] else '✗'} **{label} · {r['id']}** {r['question']}  \n  {answer}")

    path = out_dir / "RESULTS.md"
    lines += ["", ANALYSIS_HEADING, "", _kept_analysis(path)]
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def check_questions(questions: list[dict]) -> int:
    """Run every check's tool and print the expected answers. Returns the number of broken questions."""
    broken = 0
    ids = Counter(q["id"] for q in questions)
    for q in questions:
        try:
            if ids[q["id"]] > 1:
                raise ValueError("duplicate id")
            if q["type"] not in TYPES:
                raise ValueError(f"type must be one of {TYPES}")
            exp = expected_for(q["check"])
            print(f"✓ {q['id']:4} {q['check']['kind']:22} {json.dumps(exp, ensure_ascii=False)[:70]}")
        except (ValueError, KeyError, TypeError) as e:
            broken += 1
            print(f"✗ {q['id']:4} {e}")
    counts = Counter(q["type"] for q in questions)
    print(f"\n{len(questions)} questions: " + ", ".join(f"{TYPE_LABELS[t]} {counts.get(t, 0)}" for t in TYPES))
    if len(questions) < 30:
        print("⚠ The project requires at least 30 questions.")
    return broken


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Run the evaluation on every model.")
    p.add_argument("--questions", type=Path, default=QUESTIONS)
    p.add_argument("--models", nargs="*", help="only models whose label or id contains one of these")
    p.add_argument("--limit", type=int, help="only the first N questions (a small test before a full run)")
    p.add_argument("--ids", nargs="*", help="only these question ids, e.g. R01 E03")
    p.add_argument("--sleep", type=float, default=1.0, help="seconds to wait between questions")
    p.add_argument("--check-questions", action="store_true", help="check the questions, send no requests")
    p.add_argument("--report", action="store_true", help="only rebuild RESULTS.md from the saved runs")
    p.add_argument("--rerun-errors", action="store_true",
                   help="ask again only the questions that failed on a provider error (429, timeout)")
    args = p.parse_args(argv)

    questions = load_questions(args.questions)
    if args.check_questions:
        return 1 if check_questions(questions) else 0
    if args.report:
        print(f"Report: {write_report(latest_results())}")
        return 0

    if args.rerun_errors:
        for data in latest_results():
            if args.models and not any(m.lower() in (data["label"] + data["model"]).lower() for m in args.models):
                continue
            print(f"\n{data['label']}: {data['summary']['failures'].get('api_error', 0)} provider errors")
            runs = rerun_errors(data, questions, args.sleep)
            model = {k: data[k] for k in ("label", "provider", "model")}
            save_run(model, runs, args.questions)
        print(f"\nReport: {write_report(latest_results())}")
        return 0

    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[:args.limit]
    models = [m for m in config.MODELS
              if not args.models or any(s.lower() in (m["label"] + m["model"]).lower() for s in args.models)]
    if not models or not questions:
        print("No models or no questions selected.")
        return 1
    if check_questions(questions):
        print("Fix the broken questions first: no requests were sent.")
        return 1

    for m in models:
        print(f"\n{m['label']} ({m['model']}): {len(questions)} questions")
        runs = run_model(m, questions, args.sleep)
        path = save_run(m, runs, args.questions, partial=bool(args.ids or args.limit))
        s = summarize(runs)
        o = s["overall"]
        print(f"  c/R = {o['c']}/{o['R']}  Wilson 95%: {_pct(o['wilson_low'])}–{_pct(o['wilson_high'])}"
              f"  requests: {s['requests']}  -> {path.name}")
    print(f"\nReport: {write_report(latest_results())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
