"""Generate synthetic data for the inventory reorder agent.

Run:  python data/generate.py
Creates items.csv, stock.csv and demand.csv (180 days of daily demand).
The seed is fixed, so everyone gets exactly the same files.

Special cases injected on purpose (see appendix A, project 6):
  SKU-038  seasonal jump: demand triples in the last 30 days
  SKU-039  new item: only 10 days of history
  SKU-040  no demand at all
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
N_ITEMS = 40
N_DAYS = 180
END = date(2026, 12, 15)           # last day of history
DATA_DIR = Path(__file__).parent

NAMES = ["Steel bolt M8", "Aluminium sheet", "PCB controller", "Cardboard box L", "Drill bit set",
         "Solvent 5L", "Pallet wrap", "Printer toner", "Copper wire 10m", "Plastic housing",
         "Safety gloves", "Sensor module", "Hex nut M6", "Cable tie pack", "LED panel",
         "Hydraulic oil 20L", "Bearing 6204", "V-belt A42", "Fuse 10A", "Label roll",
         "Air filter", "Relay 24V", "Paint can 4L", "Welding rod pack", "Shrink film",
         "Thermal paste", "Rubber seal", "Spring washer", "Motor 0.5kW", "Display 7in",
         "Battery pack", "Power supply 24V", "Ethernet cable 5m", "Tape roll", "Glue cartridge",
         "Grease tube", "Hose clamp", "Winter coolant 5L", "Smart sensor v2", "Legacy adapter"]

SEASONAL, NEW, NO_DEMAND = "SKU-038", "SKU-039", "SKU-040"


def main():
    rng = random.Random(SEED)
    items, stock, demand = [], [], []
    days = [END - timedelta(days=N_DAYS - 1 - i) for i in range(N_DAYS)]

    for i in range(N_ITEMS):
        sku = f"SKU-{i + 1:03d}"
        unit_cost = round(rng.uniform(0.5, 300), 2)
        items.append({"sku": sku, "name": NAMES[i], "unit_cost": unit_cost,
                      "order_cost": rng.choice([50, 75, 100, 150]),
                      "holding_rate": rng.choice([0.15, 0.2, 0.25]),
                      "lead_time_days": rng.choice([3, 5, 7, 10, 14])})

        mean = rng.uniform(2, 40)  # average daily demand
        hist_days = days[-10:] if sku == NEW else days
        series = []
        for k, day in enumerate(hist_days):
            if sku == NO_DEMAND:
                q = 0
            else:
                m = mean * 3 if (sku == SEASONAL and k >= N_DAYS - 30) else mean
                q = max(0, round(rng.gauss(m, m * 0.35)))
            series.append(q)
            demand.append({"date": day.isoformat(), "sku": sku, "qty": q})

        # stock: about a third of the items end up at or below their reorder point
        recent = sum(series[-30:]) / max(1, len(series[-30:]))
        lt = items[-1]["lead_time_days"]
        on_hand = round(recent * lt * rng.uniform(0.3, 2.0))
        on_order = 0 if rng.random() < 0.7 else round(recent * rng.uniform(5, 15))
        if sku == NO_DEMAND:
            on_hand, on_order = 25, 0
        if sku in (SEASONAL, NEW):  # low stock, so they show up in the reorder list
            on_hand, on_order = round(recent * lt * 0.8), 0
        stock.append({"sku": sku, "on_hand": on_hand, "on_order": on_order})

    write(DATA_DIR / "items.csv", items)
    write(DATA_DIR / "stock.csv", stock)
    write(DATA_DIR / "demand.csv", demand)
    print(f"{len(items)} items, {len(demand)} demand rows ({days[0]} .. {days[-1]}) written to {DATA_DIR}")


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
