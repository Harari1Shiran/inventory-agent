"""Results chart tests: numbers come from the runs, the chosen model is marked, the overlap
sentence follows the intervals. No requests are sent."""
import json
import xml.etree.ElementTree as ET

import pytest

from evaluation import plot_results as pr
from evaluation import run_eval as ev


def run_file(tmp_path, model, label, correct, date="2026-12-28", partial=False):
    runs = [{"id": f"Q{i:02}", "type": "regular", "correct": ok, "failure": None if ok else "wrong_answer",
             "requests": 2} for i, ok in enumerate(correct)]
    data = {"label": label, "provider": "groq", "model": model, "date": date, "partial": partial,
            # a stale summary on purpose: the chart must count from the runs
            "summary": {"overall": {"c": 0, "R": 0}}, "runs": runs}
    (tmp_path / f"{model.replace('/', '_')}_{date}{'_p' if partial else ''}.json").write_text(
        json.dumps(data), encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    run_file(tmp_path, "a/big", "Big (Groq)", [True] * 36 + [False])
    run_file(tmp_path, "a/small", "Small (Groq)", [True] * 34 + [False] * 3)
    run_file(tmp_path, "a/small", "Small (Groq)", [False] * 37, partial=True)  # ignored
    return tmp_path


def test_rows_count_from_runs_best_first(results):
    rows = pr.model_rows(ev.latest_results(results))
    assert [(r["label"], r["c"], r["R"]) for r in rows] == [("Big", 36, 37), ("Small", 34, 37)]
    assert (rows[0]["low"], rows[0]["high"]) == pytest.approx(ev.wilson(36, 37))


def test_find_chosen_needs_one_match(results):
    rows = pr.model_rows(ev.latest_results(results))
    assert pr.find_chosen(rows, "big") == "a/big"
    assert pr.find_chosen(rows, None) is None
    with pytest.raises(SystemExit):
        pr.find_chosen(rows, "a/")  # both models


def test_overlap_note():
    row = lambda name, lo, hi: {"label": name, "R": 37, "low": lo, "high": hi}  # noqa: E731
    assert "כל הרווחים חופפים" in pr.overlap_note([row("A", 0.86, 0.99), row("B", 0.79, 0.97)])
    note = pr.overlap_note([row("A", 0.86, 0.99), row("B", 0.40, 0.70)])
    assert "לא חופפים" in note and "A מ-B" in note


def test_axis_floor():
    assert pr.axis_floor([{"low": 0.787}]) == pytest.approx(0.7)
    assert pr.axis_floor([{"low": 0.7}]) == pytest.approx(0.7)
    assert pr.axis_floor([{"low": 0.0}]) == 0.0


def test_svg_is_valid_and_marks_the_chosen_model(results, tmp_path):
    out = tmp_path / "docs" / "results.svg"
    assert pr.main(["--results-dir", str(results), "--out", str(out), "--chosen", "Big"]) == 0
    svg = out.read_text(encoding="utf-8")
    ET.fromstring(svg)  # well-formed
    assert "המודל שנבחר" in svg and svg.count(pr.CHOSEN) >= 4
    assert "97%  ·  36/37" in svg and "92%  ·  34/37" in svg


def test_no_results_returns_error(tmp_path):
    assert pr.main(["--results-dir", str(tmp_path), "--out", str(tmp_path / "x.svg")]) == 1


def test_text_stays_readable_on_a_phone(results, tmp_path):
    """Amit's review of #13, and of #23: on a 375px phone the chart is about 332px wide; keep
    every text at least 12px there."""
    out = tmp_path / "r.svg"
    pr.main(["--results-dir", str(results), "--out", str(out), "--chosen", "Big"])
    root = ET.fromstring(out.read_text(encoding="utf-8"))
    width = float(root.get("viewBox").split()[2])
    sizes = [float(t.get("font-size")) for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert min(sizes) * 332 / width >= 12


def test_note_says_where_the_selection_table_is():
    row = {"label": "A", "R": 37, "low": 0.86, "high": 0.99}
    assert "בטבלת הבחירה בדוח" in pr.overlap_note([row, dict(row, label="B")])


def test_note_never_splits_ee_efshar():
    """Review of #23: the line broke between "אי" and "אפשר"."""
    row = {"label": "A", "R": 37, "low": 0.86, "high": 0.99}
    lines = pr.wrap_note(pr.overlap_note([row, dict(row, label="B")]))
    assert len(lines) > 1
    assert not any(line.endswith("אי") for line in lines)
    assert any("אי\u00a0אפשר" in line for line in lines)


def test_description_is_rounded_like_the_table(results, tmp_path):
    """Review of #23: the description said 98.5% where the table, README and RESULTS.md say 99%."""
    out = tmp_path / "r.svg"
    pr.main(["--results-dir", str(results), "--out", str(out), "--chosen", "Big"])
    desc = ET.fromstring(out.read_text(encoding="utf-8")).find("{http://www.w3.org/2000/svg}desc").text
    low, high = ev.wilson(36, 37)
    assert f"Wilson {ev._pct(low)}–{ev._pct(high)}" in desc and "99.5%" in desc and ".1f" not in desc
