"""Tests for the multi-turn evaluation (evaluation/run_conversations.py). No model requests."""
import json

import pytest

from evaluation import run_conversations as rc
from tools import run_tool

MODEL = {"label": "fake", "provider": "groq", "model": "fake/model"}


def ans(text="", pending=None, error=False, kind=None):
    r = {"answer": text, "steps": [], "pending_action": pending, "requests": 1, "error": error}
    if kind:
        r["error_kind"] = kind
    return r


def test_repo_conversations_are_valid():
    assert rc.check_conversations(rc.load_conversations()) == []


def test_unknown_label_and_broken_check_are_caught():
    bad = [{"id": "X", "title": "", "turns": [
        {"tests": "nonsense", "say": "?", "check": {"kind": "mentions_sku", "sku": "SKU-017"}},
        {"tests": "baseline", "say": "?", "check": {"kind": "mentions_sku", "sku": "SKU-999"}},
    ]}]
    problems = rc.check_conversations(bad)
    assert any("unknown tests label" in p for p in problems)
    assert any("turn 2" in p for p in problems)


def test_mentions_sku_by_code_or_name():
    check = {"kind": "mentions_sku", "sku": "SKU-017"}
    exp = rc.expected_turn(check)
    assert rc.turn_correct(check, ans("שאלת על SKU‑017."), exp)
    assert rc.turn_correct(check, ans(f"שאלת על {exp['name']}."), exp)
    assert not rc.turn_correct(check, ans("שאלת על SKU-012."), exp)


def test_mentions_sku_first_is_the_choice():
    check = {"kind": "mentions_sku", "sku": "SKU-030", "first": True}
    exp = rc.expected_turn(check)
    assert rc.turn_correct(check, ans("SKU-030 (299, לעומת 70 של SKU-005)"), exp)
    assert not rc.turn_correct(check, ans("SKU-005"), exp)


def test_drafts_needs_the_right_item_and_quantity():
    check = {"kind": "drafts", "sku": "SKU-008"}
    exp = rc.expected_turn(check)
    qty = run_tool("inventory_policy", {"sku": "SKU-008"})["order_qty"]
    assert exp == {"sku": "SKU-008", "qty": qty}
    good = {"tool": "draft_purchase_request", "calls": [{"sku": "8", "qty": qty}]}
    assert rc.turn_correct(check, ans(pending=good), exp)
    assert not rc.turn_correct(check, ans(pending={"calls": [{"sku": "SKU-008", "qty": qty + 1}]}), exp)
    assert not rc.turn_correct(check, ans("הכנתי טיוטה"), exp)


def test_draft_for_an_item_that_needs_no_order_is_a_broken_check():
    with pytest.raises(ValueError):
        rc.expected_turn({"kind": "drafts", "sku": "SKU-030"})


def test_existing_kinds_are_checked_by_run_eval():
    check = {"kind": "number_in_answer", "tool": "inventory_policy", "args": {"sku": "SKU-017"},
             "field": "reorder_point"}
    exp = rc.expected_turn(check)
    assert rc.turn_correct(check, ans(f"נקודת ההזמנה היא {exp}."), exp)
    assert not rc.turn_correct(check, ans("נקודת ההזמנה היא 5."), exp)
    assert not rc.turn_correct(check, ans(f"{exp}", error=True, kind="provider"), exp)


def test_play_passes_the_growing_history(monkeypatch):
    seen = []

    def fake_agent(history, message, provider, model, service_level=None):
        seen.append(len(history))
        return {"answer": "SKU-017", "steps": [], "pending_action": None, "requests": 1, "error": False,
                "history": history + [{"role": "user", "content": message},
                                      {"role": "assistant", "content": "SKU-017"}],
                "tokens": {"prompt": 100 * (len(history) + 1), "completion": 5,
                           "max_prompt": 100 * (len(history) + 1)}}

    monkeypatch.setattr(rc, "run_agent", fake_agent)
    conv = {"id": "T", "title": "", "turns": [
        {"tests": "setup", "say": "שלום", "check": None},
        {"tests": "recall", "say": "על מה שאלתי?", "check": {"kind": "mentions_sku", "sku": "SKU-017"}},
        {"tests": "recall", "say": "ושוב?", "check": {"kind": "mentions_sku", "sku": "SKU-012"}},
    ]}
    played = rc.play(conv, MODEL, log=lambda *_: None)
    assert seen == [0, 2, 4]
    assert [t["correct"] for t in played["turns"]] == [None, True, False]
    assert [t["max_prompt_tokens"] for t in played["turns"]] == [100, 300, 500]
    s = rc.summarize([played])
    assert (s["overall"]["c"], s["overall"]["R"]) == (1, 2)  # the setup turn is not scored
    assert s["conversations_all_correct"] == 0
    assert s["max_prompt_tokens"] == 500
    assert s["grounding_retries"] == 0


def test_provider_error_is_asked_again_with_the_same_history(monkeypatch):
    calls = []

    def fake_agent(history, message, provider, model, service_level=None):
        calls.append(list(history))
        if len(calls) == 1:
            return {**ans("429", error=True, kind="provider"), "history": history + [{"role": "user", "content": message}]}
        return {**ans("ok"), "history": history + [{"role": "user", "content": message},
                                                  {"role": "assistant", "content": "ok"}]}

    monkeypatch.setattr(rc, "run_agent", fake_agent)
    monkeypatch.setattr(rc.time, "sleep", lambda s: None)
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    r = rc.play_turn(history, "c", MODEL)
    assert calls == [history, history]
    assert r["requests"] == 2 and r["answer"] == "ok"


def test_save_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "run_agent", lambda h, m, p, mo, service_level=None: {
        **ans("SKU-017"), "history": h + [{"role": "user", "content": m}, {"role": "assistant", "content": "SKU-017"}],
        "tokens": {"prompt": 10, "completion": 1, "max_prompt": 10}})
    conv = {"id": "T", "title": "t", "turns": [
        {"tests": "recall", "say": "?", "check": {"kind": "mentions_sku", "sku": "SKU-012"}}]}
    path = rc.save(MODEL, [rc.play(conv, MODEL, log=lambda *_: None)], partial=False, out_dir=tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["summary"]["overall"]["R"] == 1
    report = rc.write_report(rc.latest(tmp_path), tmp_path).read_text(encoding="utf-8")
    assert "0/1" in report and "תורות שנכשלו" in report


def test_conversation_results_stay_out_of_results_md():
    assert rc.OUT_DIR.parent.name == "results" and rc.OUT_DIR.name == "conversations"


def test_a_level_turn_must_differ_from_95():
    same = {"kind": "number_in_answer", "tool": "inventory_policy",
            "args": {"sku": "SKU-012", "service_level": 0.99}, "field": "lead_time_days"}
    differs = dict(same, field="reorder_point")
    conv = [{"id": "X", "title": "", "turns": [{"tests": "parameter", "say": "?", "check": same},
                                              {"tests": "parameter", "say": "?", "check": differs}]}]
    problems = rc.check_conversations(conv)
    assert len(problems) == 1 and "turn 1" in problems[0]


def test_budget_note_warns_before_the_daily_limit():
    short = [{"id": "A", "turns": [{}] * 4}]
    long = [{"id": "B", "turns": [{}] * 50}]
    assert "--ids" not in rc.budget_note(short)
    assert "--ids" in rc.budget_note(long)


def test_every_label_in_the_repo_file_has_a_hebrew_name():
    labels = {t["tests"] for c in rc.load_conversations() for t in c["turns"] if t["check"] is not None}
    assert labels <= set(rc.TEST_LABELS)
    assert {"alias", "topic_return", "recall", "parameter"} <= labels


def _step(tool, result=None, **args):
    return {"tool": tool, "arguments": args, "result": result or {}}


def test_needs_tool_fails_an_answer_from_memory():
    check = {"kind": "number_in_answer", "tool": "get_stock", "args": {"sku": "SKU-005"},
             "field": "annual_holding_cost", "tolerance": 1, "needs_tool": True}
    exp = rc.expected_turn(check)
    from_memory = ans(f"עלות ההחזקה היא {exp}.")
    looked_up = {**from_memory, "steps": [_step("get_stock", sku="SKU-005")]}
    wrong_item = {**from_memory, "steps": [_step("get_stock", sku="SKU-012")]}
    assert not rc.turn_correct(check, from_memory, exp)
    assert rc.turn_failure(check, from_memory, exp) == "no_tool"
    assert rc.turn_correct(check, looked_up, exp)
    assert rc.turn_failure(check, looked_up, exp) is None
    assert rc.turn_failure(check, wrong_item, exp) == "wrong_argument"


def test_needs_tool_accepts_a_list_call_that_holds_the_value():
    # run of 27.12, C8 turn 3: Qwen called get_stock without a SKU and read SKU-012 from the list
    check = {"kind": "number_in_answer", "tool": "get_stock", "args": {"sku": "SKU-012"},
             "field": "annual_holding_cost", "tolerance": 1, "needs_tool": True}
    exp = rc.expected_turn(check)
    listed = {**ans(f"{exp:,.2f} ש\"ח"),
              "steps": [_step("get_stock", run_tool("get_stock", {"sku": None}), sku=None)]}
    assert rc.turn_correct(check, listed, exp)
    other = {**listed, "steps": [_step("get_stock", run_tool("get_stock", {"sku": "SKU-005"}), sku="SKU-005")]}
    assert rc.turn_failure(check, other, exp) == "wrong_argument"


def test_needs_tool_accepts_another_tool_that_returns_the_field():
    check = {"kind": "number_in_answer", "tool": "get_demand_stats", "args": {"sku": "SKU-005"},
             "field": "mean_daily", "tolerance": 0.05, "needs_tool": True}
    exp = rc.expected_turn(check)
    via_policy = {**ans(f"{exp:.2f} ביום"),
                  "steps": [_step("inventory_policy", {"mean_daily": exp}, sku="SKU-005")]}
    assert rc.turn_correct(check, via_policy, exp)


def test_needs_tool_checks_the_service_level():
    check = {"kind": "number_in_answer", "tool": "inventory_policy",
             "args": {"sku": "SKU-021", "service_level": 0.99}, "field": "reorder_point", "needs_tool": True}
    exp = rc.expected_turn(check)
    at_95 = {**ans(f"{exp}"), "steps": [_step("inventory_policy", sku="SKU-021")]}
    at_99 = {**ans(f"{exp}"), "steps": [_step("inventory_policy", sku="SKU-021", service_level=0.99)]}
    assert rc.turn_failure(check, at_95, exp) == "wrong_argument"
    assert rc.turn_correct(check, at_99, exp)


def test_follow_ups_in_the_repo_file_ask_for_a_new_value():
    convs = {c["id"]: c for c in rc.load_conversations()}
    for cid, n in [("C8", 2), ("C8", 3), ("C8", 4), ("C7", 7), ("C7", 8)]:
        assert convs[cid]["turns"][n - 1]["check"].get("needs_tool"), (cid, n)


def test_needs_tool_accepts_a_value_an_earlier_answer_gave():
    # run of 28.12, C8 turn 3: turn 2 looked up both items, so "ושל הראשון?" needs no new call
    check = {"kind": "number_in_answer", "tool": "get_stock", "args": {"sku": "SKU-012"},
             "field": "annual_holding_cost", "tolerance": 1, "needs_tool": True}
    exp = rc.expected_turn(check)
    repeat = ans(f"עלות ההחזקה היא {exp:,.2f} ש\"ח.")
    assert rc.turn_correct(check, repeat, exp, earlier=[f"של SKU-012 היא {exp:,.2f} ש\"ח"])
    assert rc.turn_failure(check, repeat, exp, earlier=["עלות של SKU-005 היא 9,338.79"]) == "no_tool"


def test_play_turn_passes_the_app_service_level(monkeypatch):
    seen = []

    def fake_agent(history, message, provider, model, service_level=None):
        seen.append(service_level)
        return {**ans("ok"), "history": history + [{"role": "user", "content": message},
                                                  {"role": "assistant", "content": "ok"}]}

    monkeypatch.setattr(rc, "run_agent", fake_agent)
    rc.play_turn([], "מה נקודת ההזמנה?", MODEL)
    assert seen == [0.95] == [rc.APP_SERVICE_LEVEL]


def _saved(tmp_path, monkeypatch, sku_answer, ids, partial, stamp=None, day=None):
    monkeypatch.setattr(rc, "run_agent", lambda h, m, p, mo, service_level=None: {
        **ans(sku_answer), "history": h + [{"role": "user", "content": m}, {"role": "assistant", "content": sku_answer}],
        "tokens": {"prompt": 10, "completion": 1, "max_prompt": 10}})
    if stamp:
        monkeypatch.setattr(rc, "datetime", type("D", (), {"now": staticmethod(lambda: stamp)}))
    if day:
        monkeypatch.setattr(rc, "date", type("T", (), {"today": staticmethod(lambda: day)}))
    convs = [{"id": i, "title": i, "turns": [{"tests": "recall", "say": "?",
                                              "check": {"kind": "mentions_sku", "sku": "SKU-017"}}]} for i in ids]
    return rc.save(MODEL, [rc.play(c, MODEL, log=lambda *_: None) for c in convs], partial=partial, out_dir=tmp_path)


def test_partial_runs_of_one_day_are_joined(tmp_path, monkeypatch):
    from datetime import datetime
    _saved(tmp_path, monkeypatch, "SKU-017", ["C1", "C2"], True, datetime(2026, 12, 28, 10, 0, 0))
    _saved(tmp_path, monkeypatch, "SKU-017", ["C10", "C3"], True, datetime(2026, 12, 28, 11, 0, 0))
    [day] = rc.latest(tmp_path)
    assert [c["id"] for c in day["conversations"]] == ["C1", "C2", "C3", "C10"]
    assert (day["summary"]["overall"]["c"], day["summary"]["overall"]["R"]) == (4, 4)
    assert "4/4" in rc.write_report(rc.latest(tmp_path), tmp_path).read_text(encoding="utf-8")


def test_a_conversation_played_again_keeps_the_later_run(tmp_path, monkeypatch):
    from datetime import datetime
    _saved(tmp_path, monkeypatch, "SKU-012", ["C1", "C2"], False)                       # C1 wrong
    _saved(tmp_path, monkeypatch, "SKU-017", ["C1"], True, datetime(2026, 12, 28, 12, 0, 0))  # C1 again
    [day] = rc.latest(tmp_path)
    assert [t["correct"] for c in day["conversations"] for t in c["turns"]] == [True, False]


def test_runs_of_two_days_are_joined(tmp_path, monkeypatch):
    # review of PR 20: a run split over two days (116 requests, 100 a day) is one result
    from datetime import date, datetime
    _saved(tmp_path, monkeypatch, "SKU-017", ["C1", "C2"], True, datetime(2026, 12, 29, 10, 0, 0), date(2026, 12, 29))
    _saved(tmp_path, monkeypatch, "SKU-017", ["C3"], True, datetime(2026, 12, 30, 9, 0, 0), date(2026, 12, 30))
    [run] = rc.latest(tmp_path)
    assert [c["id"] for c in run["conversations"]] == ["C1", "C2", "C3"]
    assert (run["date"], run["dates"], run["parts"]) == ("2026-12-30", ["2026-12-29", "2026-12-30"], 2)
    assert "3/3" in rc.write_report(rc.latest(tmp_path), tmp_path).read_text(encoding="utf-8")


def test_a_later_day_replaces_a_conversation_of_an_earlier_day(tmp_path, monkeypatch):
    from datetime import date, datetime
    _saved(tmp_path, monkeypatch, "SKU-012", ["C1"], True, datetime(2026, 12, 29, 23, 0, 0), date(2026, 12, 29))
    _saved(tmp_path, monkeypatch, "SKU-017", ["C1"], True, datetime(2026, 12, 30, 1, 0, 0), date(2026, 12, 30))
    [run] = rc.latest(tmp_path)
    assert [t["correct"] for c in run["conversations"] for t in c["turns"]] == [True]
