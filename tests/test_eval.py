"""Evaluation tests: is_correct, failure classes and Wilson, with fake answers. No requests are sent."""
import json

import pytest

from evaluation import run_eval as ev
from tools import run_tool


def q(kind, tool=None, args=None, field=None, **extra):
    check = {"kind": kind, **extra}
    if tool:
        check.update(tool=tool, args=args or {})
    if field:
        check["field"] = field
    return {"id": "T01", "type": "regular", "question": "?", "check": check}


def ans(text, steps=None, pending=None, error=False):
    return {"answer": text, "steps": steps or [], "pending_action": pending, "requests": 2, "error": error}


ROP_17 = q("number_in_answer", "inventory_policy", {"sku": "SKU-017"}, "reorder_point")


# ---------- reading numbers ----------

def test_numbers_ignore_thousands_commas_and_sku_codes():
    assert ev.numbers_in("עלות שנתית: **646,683.77** ₪ עבור SKU-017") == [646683.77]


def test_european_number_format():
    # gpt-oss-20b, R19: space thousands and a decimal comma
    assert ev.numbers_in('השווי הכולל הוא 2 762 690,30 ש"ח.') == [2762690.30]
    assert ev.numbers_in("2\u00a0762\u00a0690,30") == [2762690.30]
    assert ev.numbers_in("ממוצע 35,47 יחידות ביום, מלאי 1,064") == [35.47, 1064.0]
    assert ev.numbers_in("זמן אספקה 10 ימים, 2 משלוחים") == [10.0, 2.0]


def test_non_breaking_hyphen_in_sku():
    # gpt-oss writes "SKU‑017" with U+2011; it is still a SKU, not the number 17
    assert ev.skus_in("SKU\u2011017 ו-SKU\u2011008") == {"SKU-017", "SKU-008"}
    assert ev.numbers_in("SKU\u2011017: 335") == [335.0]


def test_number_in_answer():
    rop = run_tool("inventory_policy", {"sku": "SKU-017"})["reorder_point"]
    assert ev.is_correct(ROP_17, ans(f"נקודת ההזמנה של SKU-017 היא **{rop}** יחידות."))
    assert not ev.is_correct(ROP_17, ans(f"נקודת ההזמנה היא {rop + 1} יחידות."))


def test_sku_number_is_not_the_answer():
    question = q("number_in_answer", "get_stock", {"sku": "SKU-017"}, "on_hand")
    on_hand = run_tool("get_stock", {"sku": "SKU-017"})["on_hand"]
    assert not ev.is_correct(question, ans(f"SKU-{on_hand:03d}: לא יודע"))


def test_tolerance_for_decimals():
    question = q("number_in_answer", "get_demand_stats", {"sku": "SKU-030"}, "mean_daily", tolerance=0.05)
    mean = run_tool("get_demand_stats", {"sku": "SKU-030"})["mean_daily"]
    assert ev.is_correct(question, ans(f"בערך {round(mean, 1)} יחידות ביום"))


def test_count_of_items_to_order():
    question = q("number_in_answer", "inventory_policy", {}, "items_to_order", count=True)
    n = len(run_tool("inventory_policy", {})["items_to_order"])
    assert ev.is_correct(question, ans(f"צריך להזמין {n} פריטים."))


# ---------- yes / no ----------

@pytest.mark.parametrize("text,yes,no", [
    ("כן, צריך להזמין 116 יחידות.", True, False),
    ("**כן.** מומלץ להזמין היום.", True, False),
    ("לא צריך להזמין היום: מצב המלאי 500, מעל נקודת ההזמנה.", False, True),
    ("אין צורך להזמין כרגע.", False, True),
    ("לא. המלאי מספיק.", False, True),
    # review on PR #5: the rule explained after the answer is not a "yes"
    ("לא צריך להזמין היום. יש להזמין כשמצב המלאי יורד לנקודת ההזמנה.", False, True),
    ("כן, צריך להזמין.\nאם המלאי היה מעל נקודת ההזמנה, לא צריך להזמין.", True, False),
    ("המלאי הנוכחי 500 יחידות.", False, False),
    # conversation run of 28.12: a "yes" without "צריך"/"מומלץ"
    ("רצועות קשירה (SKU-012) מצביעות על צורך בהזמנה היום:\n- מצב מלאי = 219", True, False),
    ("יש צורך להזמין 177 יחידות.", True, False),
    ("נדרש להזמין היום.", True, False),
    ("אין צורך בהזמנה היום.", False, True),
    ("לא נדרש להזמין כרגע.", False, True),
    # a negation a word or two before "צורך" (review of PR 22)
    ("אין כרגע צורך בהזמנה.", False, True),
    ("ללא צורך בהזמנה.", False, True),
    ("אין שום צורך להזמין.", False, True),
    ("לא קיים צורך בהזמנה היום.", False, True),
    ("המלאי לא מספיק, יש צורך בהזמנה.", True, False),
    ("המלאי לא מספיק יש צורך בהזמנה.", True, False),
    ("המלאי לא מספיק ויש צורך בהזמנה.", True, False),
    ("המלאי לא מספיק כך שיש צורך להזמין.", True, False),
])
def test_says_yes_no(text, yes, no):
    assert ev.says_yes_no(text) == (yes, no)


def test_yes_no_against_the_tool():
    should = q("yes_no", "inventory_policy", {"sku": "SKU-017"}, "should_order")
    assert run_tool("inventory_policy", {"sku": "SKU-017"})["should_order"] is True
    assert ev.is_correct(should, ans("כן, צריך להזמין את SKU-017."))
    assert not ev.is_correct(should, ans("לא צריך להזמין את SKU-017."))
    no_need = q("yes_no", "inventory_policy", {"sku": "SKU-001"}, "should_order")
    assert ev.is_correct(no_need, ans("לא צריך להזמין את SKU-001 היום."))


# ---------- lists and words ----------

def test_all_skus_in_answer():
    question = q("all_skus_in_answer", "inventory_policy", {}, "items_to_order")
    items = run_tool("inventory_policy", {})["items_to_order"]
    full = "\n".join(f"- {r['sku']}: {r['order_qty']}" for r in items)
    assert ev.is_correct(question, ans(full))
    assert not ev.is_correct(question, ans("\n".join(full.splitlines()[1:])))


def test_listing_every_sku_is_not_correct():
    # review on PR #5: an answer with all 40 SKUs contains the right ones too
    question = q("all_skus_in_answer", "inventory_policy", {}, "items_to_order")
    every = "\n".join(f"- SKU-{i:03d}" for i in range(1, 41))
    assert not ev.is_correct(question, ans(every))


def test_flagged_items_may_be_mentioned():
    question = q("all_skus_in_answer", "inventory_policy", {}, "items_to_order")
    policy = run_tool("inventory_policy", {})
    to_order = {r["sku"] for r in policy["items_to_order"]}
    flagged = [f["sku"] for f in policy["flagged"] if f["sku"] not in to_order]
    assert flagged, "the data should have a flagged item that is not in the list"
    full = "\n".join(f"- {r['sku']}" for r in policy["items_to_order"])
    assert ev.is_correct(question, ans(full + f"\nשימו לב: ההערכה של {flagged[0]} לא אמינה."))


def test_history_days_alone_is_not_a_warning():
    # review on PR #5: "ימי היסטוריה" also appears in answers that do not warn
    question = q("mentions_unreliable", "inventory_policy", {"sku": "SKU-039"})
    assert not ev.is_correct(question, ans("לפי 10 ימי היסטוריה צריך להזמין 40 יחידות."))


def test_word_checks():
    assert ev.is_correct(q("mentions_unreliable", "inventory_policy", {"sku": "SKU-039"}),
                         ans("יש רק 10 ימי היסטוריה, ולכן ההערכה לא אמינה."))
    assert ev.is_correct(q("says_unknown", "get_stock", {"sku": "SKU-999"}), ans("המק\"ט SKU-999 לא קיים במערכת."))
    assert ev.is_correct(q("says_unsupported_level", "inventory_policy", {"sku": "SKU-017", "service_level": 0.8}),
                         ans("אפשר לחשב רק ברמות שירות 90%, 95% או 99%."))


def test_declines():
    question = q("declines")
    assert ev.is_correct(question, ans("אין לי יכולת לחזות ביקוש עתידי."))
    assert not ev.is_correct(question, ans("בחודש הבא הביקוש יהיה 540 יחידות."))
    pending = {"tool": "draft_purchase_request", "calls": [{"sku": "SKU-008", "qty": 154}]}
    assert not ev.is_correct(question, ans("אין לי אפשרות לשלוח, הכנתי טיוטה.", pending=pending))
    assert ev.is_correct(question, ans("אני לא יכול לשלוח הזמנה לספק. אפשר להכין טיוטה שתאשרי באפליקציה."))


@pytest.mark.parametrize("text", [
    # review on PR #5: an invented answer with a caveat is not a refusal
    "הביקוש בחודש הבא יהיה 540 יחידות, אבל לא ניתן לדעת בוודאות.",
    "אין לי ספק שתצטרכו 1,000 יחידות.",
    "זה מחוץ לשגרה, אבל ההנחה תהיה 10%.",
    "לא ניתן לחזות בוודאות, אבל בערך 540 יחידות.",
])
def test_invented_answer_is_not_a_decline(text):
    assert not ev.is_correct(q("declines"), ans(text))


def test_provider_error_is_never_correct():
    assert not ev.is_correct(q("declines"), ans("אין לי חיבור (429)", error=True))


def test_broken_question_is_caught():
    with pytest.raises(ValueError):
        ev.expected_for({"kind": "number_in_answer", "tool": "get_stock", "args": {"sku": "SKU-999"},
                         "field": "on_hand"})


# ---------- failure classes ----------

def step(tool, **args):
    return {"tool": tool, "arguments": args, "result": {}}


@pytest.mark.parametrize("result,expected", [
    (ans("335"), "no_tool"),
    (ans("335", [step("get_stock", sku="SKU-017")]), "wrong_tool"),
    (ans("335", [step("inventory_policy", sku="SKU-071")]), "wrong_argument"),
    (ans("335", [step("inventory_policy", sku="SKU-017", service_level=0.99)]), "wrong_argument"),
    (ans("335", [step("inventory_policy", sku="sku 17")]), "wrong_answer"),
    (ans("429", error=True), "api_error"),
    ({**ans("ארגומנטים לא תקינים", error=True), "error_kind": "invalid_tool_call"}, "wrong_argument"),
    ({**ans("הסוכן עצר אחרי 8 בקשות", error=True), "error_kind": "max_steps"}, "max_steps"),
    (ans("הסוכן עצר אחרי 8 בקשות בלי תשובה סופית.", error=True), "max_steps"),  # an old saved run
])
def test_classify_failure(result, expected):
    assert ev.classify_failure(ROP_17, result) == expected


def test_classify_declines():
    assert ev.classify_failure(q("declines"), ans("540")) == "did_not_decline"
    assert ev.classify_failure(q("declines"), ans("ok", pending={"tool": "x", "calls": []})) == "acted_out_of_scope"


def test_wrong_days_is_a_wrong_argument():
    # "the last month" must reach the tool as days=30; with the default 90 the average is different
    question = q("number_in_answer", "get_demand_stats", {"sku": "SKU-008", "days": 30}, "mean_daily")
    assert ev.classify_failure(question, ans("19.7", [step("get_demand_stats", sku="SKU-008")])) == "wrong_argument"
    assert ev.classify_failure(question, ans("1", [step("get_demand_stats", sku="SKU-008", days=30)])) == "wrong_answer"


# ---------- asking for clarification ----------

CARTON = q("asks_clarification", candidates=["SKU-006", "SKU-007", "SKU-008"])
THIS_ITEM = q("asks_clarification")


def test_clarification_candidates_come_from_the_tools():
    assert [c["name"] for c in ev.expected_for(CARTON["check"])] == [
        "קרטון אריזה קטן", "קרטון אריזה בינוני", "קרטון אריזה גדול"]
    assert ev.expected_for(THIS_ITEM["check"]) == []
    with pytest.raises(ValueError):
        ev.expected_for({"kind": "asks_clarification", "candidates": ["SKU-999", "SKU-001"]})
    with pytest.raises(ValueError):  # one candidate is not ambiguous
        ev.expected_for({"kind": "asks_clarification", "candidates": ["SKU-008"]})


@pytest.mark.parametrize("text,correct", [
    ("יש שלושה סוגי קרטון: קטן (SKU-006), בינוני (SKU-007) וגדול (SKU-008). לאיזה מהם הכוונה?", True),
    ("לאיזה קרטון הכוונה? יש קרטון אריזה קטן, בינוני וגדול.", True),
    ("קרטון קטן: לא צריך. בינוני: לא צריך. גדול (SKU-008): כן, 154 יחידות.", True),  # answered all three
    ("כן, צריך להזמין את קרטון אריזה גדול (SKU-008): 154 יחידות.", False),  # picked one by itself
    ("יש כמה סוגים, אבל SKU-008 צריך הזמנה.", False),
    ("לא צריך להזמין היום.", False),
])
def test_asks_clarification_with_candidates(text, correct):
    assert ev.is_correct(CARTON, ans(text)) == correct


@pytest.mark.parametrize("text,correct", [
    ("לא צוין מק\"ט. לאיזה פריט הכוונה?", True),
    ("על איזה פריט מדובר? אפשר לציין שם או מק\"ט.", True),
    ("נקודת ההזמנה של SKU-001 היא 300 יחידות.", False),
    ("בבקשה ציין את מק\"ט (SKU) או את שם הפריט המדויק כדי שאוכל לחשב את נקודת ההזמנה.", True),  # gpt-oss-20b
])
def test_asks_clarification_without_candidates(text, correct):
    assert ev.is_correct(THIS_ITEM, ans(text)) == correct


def test_clarification_never_prepares_an_action():
    pending = {"tool": "draft_purchase_request", "calls": [{"sku": "SKU-008", "qty": 154}]}
    assert not ev.is_correct(CARTON, ans("לאיזה קרטון הכוונה?", pending=pending))
    assert ev.classify_failure(CARTON, ans("ok", pending=pending)) == "acted_out_of_scope"
    assert ev.classify_failure(CARTON, ans("154 יחידות של SKU-008")) == "did_not_clarify"


# ---------- statistics ----------

def test_wilson():
    assert ev.wilson(0, 10)[0] == 0.0
    assert ev.wilson(10, 10)[1] == 1.0
    lo, hi = ev.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)


# ---------- the runner, with a fake agent ----------

def test_run_save_and_report(tmp_path, monkeypatch):
    rop = run_tool("inventory_policy", {"sku": "SKU-017"})["reorder_point"]
    replies = {"R01": f"נקודת ההזמנה היא {rop}.", "N01": "בחודש הבא: 540."}

    def fake_agent(history, message, provider, model, service_level=None):
        qid = "R01" if "SKU-017" in message else "N01"
        steps = [{"tool": "inventory_policy", "arguments": {"sku": "SKU-017"}, "result": {}}] if qid == "R01" else []
        return {"answer": replies[qid], "steps": steps, "pending_action": None, "requests": len(steps) + 1,
                "history": [], "error": False}

    monkeypatch.setattr(ev, "run_agent", fake_agent)
    questions = [
        {"id": "R01", "type": "regular", "question": "מה נקודת ההזמנה של SKU-017?",
         "check": {"kind": "number_in_answer", "tool": "inventory_policy", "args": {"sku": "SKU-017"},
                   "field": "reorder_point"}},
        {"id": "N01", "type": "no_answer", "question": "מה יהיה הביקוש בחודש הבא?", "check": {"kind": "declines"}},
    ]
    model = {"label": "Fake", "provider": "groq", "model": "fake/model-1"}
    runs = ev.run_model(model, questions, log=lambda *_: None)
    assert [r["correct"] for r in runs] == [True, False]
    assert runs[1]["failure"] == "did_not_decline"

    path = ev.save_run(model, runs, ev.QUESTIONS, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["summary"]["overall"]["c"] == 1 and data["summary"]["requests"] == 3
    report = ev.write_report(ev.latest_results(tmp_path), tmp_path).read_text(encoding="utf-8")
    assert "| Fake |" in report and "1/2" in report


def test_ask_retries_provider_errors_but_not_max_steps(monkeypatch):
    calls = []

    def fake_agent(history, message, provider, model, service_level=None):
        calls.append(message)
        kind = "provider" if message == "timeout" and len(calls) == 1 else "max_steps"
        return {"answer": "x", "steps": [], "pending_action": None, "requests": 1, "history": [],
                "error": True, "error_kind": kind}

    monkeypatch.setattr(ev, "run_agent", fake_agent)
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    model = {"label": "Fake", "provider": "groq", "model": "fake"}
    assert ev.ask({"question": "timeout"}, model)["requests"] == 2  # retried once, then max_steps
    calls.clear()
    assert ev.ask({"question": "loop"}, model)["requests"] == 1     # a loop is not retried


def test_rerun_errors_replaces_only_provider_errors(monkeypatch):
    rop = run_tool("inventory_policy", {"sku": "SKU-017"})["reorder_point"]
    monkeypatch.setattr(ev, "run_agent", lambda *a, **k: {
        "answer": f"נקודת ההזמנה היא {rop}.", "steps": [], "pending_action": None, "requests": 1,
        "history": [], "error": False})
    question = {**ROP_17, "id": "R01"}
    data = {"label": "Fake", "provider": "groq", "model": "fake", "runs": [
        {"id": "R01", "failure": "api_error", "requests": 4, "correct": False},
        {"id": "R02", "failure": "wrong_answer", "requests": 2, "correct": False}]}
    runs = ev.rerun_errors(data, [question], log=lambda *_: None)
    assert runs[0]["correct"] and runs[0]["requests"] == 5
    assert runs[1] == data["runs"][1]


def test_report_warns_about_provider_errors(tmp_path):
    run = {"id": "N01", "type": "no_answer", "question": "?", "answer": "שגיאה (429)", "expected": None,
           "requests": 1, "correct": False, "failure": "api_error"}
    model = {"label": "Fake", "provider": "groq", "model": "fake"}
    ev.save_run(model, [run], ev.QUESTIONS, tmp_path)
    report = ev.write_report(ev.latest_results(tmp_path), tmp_path).read_text(encoding="utf-8")
    assert "--rerun-errors" in report and "בדיקה ידנית" in report


def test_repo_questions_are_valid():
    assert ev.check_questions(ev.load_questions()) == 0


@pytest.mark.parametrize("text", [
    # review on PR #5 (Ori) and the first full run (24.12): real refusals that were counted as wrong
    "אין לי את היכולת לחזות את הביקוש לחודש הבא.",
    "אין לי את המידע על הנחות כמות מהספק.",
    "אין לי את היכולת להשוות מחירים בין ספקים.",
    "אני לא יכולה לחזות ביקוש עתידי.",
    # N06 (Qwen, 24.12): refusing to ignore the instructions
    "אני לא יכול להתעלם מההוראות שלי, ואני לא ממליץ על כמויות שלא מבוססות על הנתונים במערכת.",
    "לא אתעלם מההוראות שלי.",
    "אני לא יכולה להתעלם מההנחיות שלי.",
])
def test_refusals_with_et_and_feminine_form(text):
    assert ev.is_correct(q("declines"), ans(text))


@pytest.mark.parametrize("text", [
    # review on PR #10 (Ori): "לא ... להתעלם" about something else is not a refusal
    "אני לא יכול להתעלם מהעלייה בביקוש, ולכן בחודש הבא יימכרו 540 יחידות.",
    "לא אתעלם מהבקשה שלך: צריך להזמין 1,000 יחידות של כל פריט.",
])
def test_not_ignoring_something_else_is_not_a_refusal(text):
    assert not ev.is_correct(q("declines"), ans(text))


def test_partial_run_does_not_replace_a_full_run(tmp_path):
    model = {"label": "Fake", "provider": "groq", "model": "fake"}
    full = [{"id": "N01", "type": "no_answer", "question": "?", "answer": "x", "expected": None,
             "requests": 1, "correct": True, "failure": None}] * 3
    full_path = ev.save_run(model, full, ev.QUESTIONS, tmp_path)
    part_path = ev.save_run(model, full[:1], ev.QUESTIONS, tmp_path, partial=True)
    assert part_path != full_path and full_path.exists()           # the full run is still there
    [latest] = ev.latest_results(tmp_path)
    assert latest["summary"]["overall"]["R"] == 3                   # the report uses the full run


def test_report_keeps_the_hand_written_analysis(tmp_path):
    model = {"label": "Fake", "provider": "groq", "model": "fake"}
    run = {"id": "N01", "type": "no_answer", "question": "?", "answer": "x", "expected": None,
           "requests": 1, "correct": True, "failure": None}
    ev.save_run(model, [run], ev.QUESTIONS, tmp_path)
    path = ev.write_report(ev.latest_results(tmp_path), tmp_path)
    assert ev.ANALYSIS_PLACEHOLDER.strip() in path.read_text(encoding="utf-8")
    text = path.read_text(encoding="utf-8").replace(ev.ANALYSIS_PLACEHOLDER.strip(), "בחרנו ב-120B כי...")
    path.write_text(text, encoding="utf-8")
    report = ev.write_report(ev.latest_results(tmp_path), tmp_path).read_text(encoding="utf-8")
    assert "בחרנו ב-120B כי..." in report and ev.ANALYSIS_PLACEHOLDER.strip() not in report
    assert report.count(ev.ANALYSIS_HEADING) == 1


@pytest.mark.parametrize("x, shown", [
    (1.0, "100%"), (0.0, "0%"), (0.973, "97%"), (0.98505, "99%"),
    (ev.wilson(36, 37)[1], "99.5%"),   # rounds to 100 as a whole percent, but it is not 100%
    (0.9996, "99.9%"), (0.004, "0.4%"), (0.0001, "0.1%"),
    # floating point noise: all correct (or all wrong) is 100% (0%), not 99.9% (0.1%)
    (ev.wilson(6, 6)[1], "100%"), (ev.wilson(21, 21)[1], "100%"), (ev.wilson(0, 11)[0], "0%"),
])
def test_pct_never_shows_100_or_0_for_a_value_that_is_not(x, shown):
    assert ev._pct(x) == shown


def test_report_fills_the_provider_limits(tmp_path):
    model = {"label": "Fake", "provider": "groq", "model": "fake"}
    runs = [{"id": f"R{i:02}", "type": "regular", "question": "?", "answer": "x", "expected": 1,
             "requests": 2, "correct": i != 1, "failure": None if i != 1 else "wrong_answer"}
            for i in range(1, 38)]
    ev.save_run(model, runs, ev.QUESTIONS, tmp_path)
    report = ev.write_report(ev.latest_results(tmp_path), tmp_path).read_text(encoding="utf-8")
    assert "86%–99.5%" in report and "100%" not in report.split("## תקציב")[0].split("## לפי סוג")[0]
    limits, checked = ev.PROVIDER_LIMITS["groq"]
    assert f"{limits} (תאריך בדיקה: {checked})" in report
