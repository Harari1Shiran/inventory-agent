"""Generate the synthetic inventory dataset for the project.

Run from the repo root:  python data/generate.py
The seed is fixed, so every run produces exactly the same files.

Files written (next to this script):
  items.csv   sku, name, unit_cost, order_cost, holding_rate, lead_time_days
  stock.csv   sku, on_hand, on_order
  demand.csv  date, sku, qty   (only days with qty > 0 are written)

Planted cases (required by the project guidelines):
  SKU-008  seasonal jump: demand x3 in the last 30 days
  SKU-039  new item: only 10 days of history
  SKU-040  item with no demand at all
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
DAYS = 180
END_DATE = date(2026, 12, 15)  # the "today" of the dataset; fixed for reproducibility
OUT = Path(__file__).resolve().parent

SEASONAL_SKU = "SKU-008"
NEW_SKU = "SKU-039"
NEW_SKU_DAYS = 10
NO_DEMAND_SKU = "SKU-040"

NAMES = [
    "ברגים M6 (קופסה)", "אומים M6 (קופסה)", "דסקיות (קופסה)", "כפפות עבודה",
    "סרט הדבקה", "קרטון אריזה קטן", "קרטון אריזה בינוני", "קרטון אריזה גדול",
    "ניילון נצמד", "מדבקות ברקוד", "משטח עץ", "רצועות קשירה",
    "דבק תעשייתי", "מברג חשמלי", "סוללות AA", "נורות LED",
    "כבל חשמל 3 מ'", "מפסק", "שקע כפול", "צינור PVC 1 אינץ'",
    "ברז כדורי", "אטם גומי", "שמן מכונות", "מגבונים תעשייתיים",
    "משקפי מגן", "אטמי אוזניים", "קסדת מגן", "נעלי בטיחות",
    "אפוד זוהר", "מטף כיבוי", "ערכת עזרה ראשונה", "נייר מדפסת A4",
    "טונר מדפסת", "עט סימון", "לוח מחיקה", "מנעול תלייה",
    "שרשרת פלדה", "גלגלת", "מסנן אוויר", "חלק חילוף לדגם שהופסק",
]


def main() -> None:
    rng = random.Random(SEED)
    start = END_DATE - timedelta(days=DAYS - 1)

    items, stock, demand = [], [], []
    for i, name in enumerate(NAMES, start=1):
        sku = f"SKU-{i:03d}"
        unit_cost = round(rng.uniform(5, 500), 2)
        order_cost = round(rng.uniform(50, 300), 2)
        holding_rate = round(rng.uniform(0.15, 0.30), 2)
        lead_time = rng.randint(3, 21)
        items.append([sku, name, unit_cost, order_cost, holding_rate, lead_time])

        mean = rng.uniform(1, 30)
        p_zero = rng.uniform(0.05, 0.35)  # share of days with no sales at all

        first_day = 0
        if sku == NEW_SKU:
            first_day = DAYS - NEW_SKU_DAYS
        for d in range(first_day, DAYS):
            if sku == NO_DEMAND_SKU:
                break
            m = mean * 3 if (sku == SEASONAL_SKU and d >= DAYS - 30) else mean
            if rng.random() < p_zero and d != first_day:  # the first day always has a sale
                continue
            qty = max(0, round(rng.gauss(m, m * 0.4)))
            if qty > 0:
                demand.append([(start + timedelta(days=d)).isoformat(), sku, qty])

        # Stock around the lead-time demand, so part of the items fall below ROP.
        on_hand = max(0, round(mean * lead_time * rng.uniform(0.4, 3.0)))
        on_order = round(mean * lead_time * 0.5) if rng.random() < 0.2 else 0
        if sku == SEASONAL_SKU:  # stock planned for the old demand level -> must reorder now
            on_hand, on_order = round(mean * lead_time * 0.8), 0
        if sku == NO_DEMAND_SKU:
            on_hand, on_order = 12, 0
        stock.append([sku, on_hand, on_order])

    demand.sort(key=lambda r: (r[0], r[1]))
    write(OUT / "items.csv", ["sku", "name", "unit_cost", "order_cost", "holding_rate", "lead_time_days"], items)
    write(OUT / "stock.csv", ["sku", "on_hand", "on_order"], stock)
    write(OUT / "demand.csv", ["date", "sku", "qty"], demand)
    print(f"items: {len(items)}, demand rows: {len(demand)}, {start} .. {END_DATE}")


def write(path: Path, header: list, rows: list) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    main()
