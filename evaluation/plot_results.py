"""The results chart for the landing page: success rate (c/R) of every model with its 95% Wilson
interval as an error bar, and the chosen model marked.

The numbers come only from the saved runs in evaluation/results/*.json (the newest full run of
every model, as in RESULTS.md), never typed by hand. The chart is a plain SVG, so it needs no
extra package and stays sharp on the page.

    python -m evaluation.plot_results                          # -> docs/results.svg
    python -m evaluation.plot_results --chosen "GPT-OSS 120B"  # mark the chosen model
"""
from __future__ import annotations

import argparse
import math
import textwrap
from html import escape
from pathlib import Path

from evaluation.run_eval import RESULTS_DIR, _pct, latest_results, summarize

OUT = Path(__file__).resolve().parent.parent / "docs" / "results.svg"

# The app's palette (app.py)
CHOSEN, OTHER = "#534AB7", "#8E89AD"
TEXT, MUTED, GRID = "#2E2A4A", "#6B6788", "#ECEAF5"
FONT = "Rubik, Arial, sans-serif"

# Narrow on purpose: on a 375px phone the chart is ~332px wide (~69%), so the smallest text
# (18px) still shows at ~12.5px (review of PR 23: 15px came out at ~10px). Each model's numbers
# sit under its name instead of in their own column.
W = 480
PLOT_L, PLOT_R = 28, 290          # the percent axis
NAME_X = W - 16                   # model names and numbers (right edge, Hebrew page)
TOP, ROW = 104, 84
NOTE_CHARS = 44                   # wrap the bottom sentence at about this many characters
# Words that must stay on one line ("אי" / "אפשר" split across lines reads as a typo).
# A no-break space joins them: textwrap splits only on ASCII whitespace.
KEEP_TOGETHER = ("אי אפשר", "על סמך")


def model_rows(results: list[dict]) -> list[dict]:
    """One row per model, best first. c/R is counted again from the runs, not read from the
    saved summary."""
    rows = []
    for d in results:
        o = summarize(d["runs"])["overall"]
        rows.append({"label": d["label"].replace(" (Groq)", ""), "model": d["model"],
                     "c": o["c"], "R": o["R"], "rate": o["rate"],
                     "low": o["wilson_low"], "high": o["wilson_high"]})
    return sorted(rows, key=lambda r: (-r["rate"], -r["low"], r["label"]))


def find_chosen(rows: list[dict], chosen: str | None) -> str | None:
    """The model whose label or id contains `chosen` (case ignored); exactly one must match."""
    if not chosen:
        return None
    hits = [r["model"] for r in rows if chosen.lower() in (r["label"] + " " + r["model"]).lower()]
    if len(hits) != 1:
        raise SystemExit(f"--chosen '{chosen}' matches {len(hits)} models; give a longer name.")
    return hits[0]


def overlap_note(rows: list[dict]) -> str:
    """One sentence on what the intervals allow us to say (session 5)."""
    apart = [(a, b) for i, a in enumerate(rows) for b in rows[i + 1:] if a["low"] > b["high"]]
    n = rows[0]["R"] if rows else 0
    if not apart:
        return (f"כל הרווחים חופפים, ולכן על סמך {n} שאלות אי אפשר לקבוע שמודל אחד טוב מהאחרים; "
                "הבחירה לפי שאר הקריטריונים בטבלת הבחירה בדוח.")
    pairs = ", ".join(f"{a['label']} מ-{b['label']}" for a, b in apart)
    return f"הרווחים לא חופפים, ולכן ההבדל ברור: {pairs}."


def axis_floor(rows: list[dict]) -> float:
    """Left end of the axis: the 10% step below the lowest interval, so the intervals fill
    the width. The marks are dots and lines, not bars, so a cut axis does not mislead."""
    low = min((r["low"] for r in rows), default=0.0)
    return max(0.0, math.floor(low * 10 + 1e-9) / 10)


def wrap_note(sentence: str) -> list[str]:
    for words in KEEP_TOGETHER:
        sentence = sentence.replace(words, words.replace(" ", "\u00a0"))
    return textwrap.wrap(sentence, NOTE_CHARS)


def render_svg(rows: list[dict], chosen_model: str | None = None) -> str:
    lo = axis_floor(rows)
    x = lambda p: PLOT_L + (p - lo) / (1 - lo) * (PLOT_R - PLOT_L)  # noqa: E731
    n = rows[0]["R"] if rows else 0
    bottom = TOP + ROW * len(rows)
    note = wrap_note(overlap_note(rows))
    H = bottom + 74 + 26 * len(note)

    def text(tx, ty, s, size=14, color=TEXT, weight=400, anchor="end", rtl=False):
        d = ' direction="rtl"' if rtl else ' direction="ltr"'  # fixed even inside an RTL page
        return (f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="{size}" fill="{color}" '
                f'font-weight="{weight}" text-anchor="{anchor}"{d}>{escape(s)}</text>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{FONT}" role="img" aria-labelledby="t d">',
           f'<title id="t">אחוז הצלחה לכל מודל עם רווח וילסון 95%</title>',
           f'<desc id="d">' + escape("; ".join(
               # rounded as in RESULTS.md, README and the page's table (82%–99%, not 98.5%)
               f"{r['label']}: {r['c']}/{r['R']} ({_pct(r['rate'])}), "
               f"Wilson {_pct(r['low'])}–{_pct(r['high'])}" for r in rows)) + "</desc>",
           f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
           text(NAME_X, 36, "אחוז הצלחה לכל מודל", 24, weight=600, anchor="start", rtl=True),
           text(NAME_X, 66, f"c/R על {n} שאלות, וקו השגיאה הוא רווח וילסון 95%", 18, MUTED,
                anchor="start", rtl=True)]

    # grid and axis
    step = 0.2 if 1 - lo > 0.5 else 0.1 if 1 - lo > 0.25 else 0.05
    k = 0
    while lo + k * step <= 1 + 1e-9:
        p = lo + k * step
        out.append(f'<line x1="{x(p):.1f}" y1="{TOP - 10}" x2="{x(p):.1f}" y2="{bottom}" '
                   f'stroke="{GRID}" stroke-width="1"/>')
        out.append(text(x(p), bottom + 26, f"{round(100 * p)}%", 18, MUTED, anchor="middle"))
        k += 1
    out.append(f'<line x1="{PLOT_L}" y1="{bottom}" x2="{PLOT_R}" y2="{bottom}" stroke="{MUTED}" '
               f'stroke-width="1"/>')

    for i, r in enumerate(rows):
        cy = TOP + ROW * i + ROW / 2
        is_chosen = r["model"] == chosen_model
        color = CHOSEN if is_chosen else OTHER
        x1, x2, xc = x(r["low"]), x(r["high"]), x(r["rate"])
        out += [f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="{color}" '
                f'stroke-width="2" stroke-linecap="round"/>',
                *(f'<line x1="{xe:.1f}" y1="{cy - 8:.1f}" x2="{xe:.1f}" y2="{cy + 8:.1f}" '
                  f'stroke="{color}" stroke-width="2" stroke-linecap="round"/>' for xe in (x1, x2)),
                f'<circle cx="{xc:.1f}" cy="{cy:.1f}" r="7" fill="{color}" stroke="#FFFFFF" '
                f'stroke-width="2"/>',
                text(NAME_X, cy - 8, r["label"], 20, CHOSEN if is_chosen else TEXT,
                     weight=600 if is_chosen else 400),
                text(NAME_X, cy + 16, f"{100 * r['rate']:.0f}%  ·  {r['c']}/{r['R']}", 18, TEXT,
                     weight=600 if is_chosen else 400)]
        if is_chosen:
            out.append(text(NAME_X, cy + 37, "המודל שנבחר", 18, CHOSEN, weight=600,
                            anchor="start", rtl=True))

    out += [text(NAME_X, bottom + 66 + 26 * j, line, 18, MUTED, anchor="start", rtl=True)
            for j, line in enumerate(note)]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Draw the results chart from the saved runs.")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--chosen", help="the chosen model: part of its label or id, e.g. '120B'")
    a = p.parse_args(argv)

    results = latest_results(a.results_dir)
    if not results:
        print(f"No full runs in {a.results_dir}. Run the evaluation first.")
        return 1
    rows = model_rows(results)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render_svg(rows, find_chosen(rows, a.chosen)), encoding="utf-8")
    for r in rows:
        print(f"{r['label']:16} {r['c']}/{r['R']}  {100 * r['rate']:.1f}%  "
              f"[{100 * r['low']:.1f}%, {100 * r['high']:.1f}%]")
    print(f"Saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
