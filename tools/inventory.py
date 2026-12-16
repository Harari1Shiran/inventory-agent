"""The agent's four tools.

Rules (see AGENTS.md):
- Every tool is deterministic and returns a JSON-serialisable dict.
- Every calculation happens here, never in the model.
- On bad input a tool returns {"error": "<explanation>"} and does not raise.
"""
import csv
import math
import os
import re
import statistics
from datetime import date, datetime, timedelta
from pathlib import Path

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# z for the service levels the app offers (one-sided normal quantiles, rounded as in class).
Z_BY_SERVICE_LEVEL = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
DEFAULT_DAYS = 90
MIN_RELIABLE_DAYS = 30  # fewer days of history than this -> estimate is flagged as unreliable
MAX_DAYS = 180


# ---------- data access ----------

def data_dir() -> Path:
    return Path(os.environ.get("INVENTORY_DATA_DIR", DEFAULT_DATA_DIR))


def _read(name: str) -> list[dict]:
    with (data_dir() / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _items() -> dict[str, dict]:
    return {r["sku"]: r for r in _read("items.csv")}


def _stock() -> dict[str, dict]:
    return {r["sku"]: r for r in _read("stock.csv")}


def _demand() -> list[dict]:
    return _read("demand.csv")


def _end_date(demand: list[dict]) -> date:
    """The dataset's 'today': the last date that appears in demand.csv."""
    return max(date.fromisoformat(r["date"]) for r in demand)


def normalize_sku(sku) -> str | None:
    """Accept 'SKU-017', 'sku 17', '17' -> 'SKU-017'."""
    if sku is None:
        return None
    m = re.fullmatch(r"\s*(?:sku)?[\s\-_]*0*(\d{1,3})\s*", str(sku), flags=re.IGNORECASE)
    return f"SKU-{int(m.group(1)):03d}" if m else str(sku).strip().upper()


def _unknown(sku: str) -> dict:
    return {"error": f"מק\"ט {sku} לא קיים במערכת"}


# ---------- tool 1: get_stock ----------

def get_stock(sku: str | None = None) -> dict:
    """Stock on hand and on order. Also the annual holding cost of what is on hand."""
    items, stock = _items(), _stock()
    skus = list(stock)
    if sku is not None:
        sku = normalize_sku(sku)
        if sku not in stock:
            return _unknown(sku)
        skus = [sku]

    rows = []
    for s in skus:
        it, st = items[s], stock[s]
        on_hand, unit_cost, rate = int(st["on_hand"]), float(it["unit_cost"]), float(it["holding_rate"])
        rows.append({
            "sku": s,
            "name": it["name"],
            "on_hand": on_hand,
            "on_order": int(st["on_order"]),
            "unit_cost": unit_cost,
            "inventory_value": round(on_hand * unit_cost, 2),
            "annual_holding_cost": round(on_hand * unit_cost * rate, 2),
        })
    if sku is not None:
        return rows[0]
    return {
        "items": rows,
        "count": len(rows),
        "total_inventory_value": round(sum(r["inventory_value"] for r in rows), 2),
        "total_annual_holding_cost": round(sum(r["annual_holding_cost"] for r in rows), 2),
    }


# ---------- tool 2: get_demand_stats ----------

def get_demand_stats(sku: str, days: int = DEFAULT_DAYS) -> dict:
    """Mean and standard deviation of daily demand over the last `days` days.

    Days without a row in demand.csv count as demand 0, starting from the item's
    first sale (so a new item is not padded with zeros from before it existed).
    """
    sku = normalize_sku(sku)
    if sku not in _items():
        return _unknown(sku)
    try:
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "days חייב להיות מספר שלם"}
    if not 1 <= days <= MAX_DAYS:
        return {"error": f"days חייב להיות בין 1 ל־{MAX_DAYS}"}

    demand = _demand()
    end = _end_date(demand)
    window_start = end - timedelta(days=days - 1)
    by_day = {}
    for r in demand:
        if r["sku"] == sku:
            by_day[date.fromisoformat(r["date"])] = by_day.get(date.fromisoformat(r["date"]), 0) + int(r["qty"])

    result = {"sku": sku, "days_requested": days, "window_end": end.isoformat()}
    if not by_day:
        return {**result, "window_start": window_start.isoformat(), "history_days": 0,
                "mean_daily": 0.0, "std_daily": 0.0, "total_qty": 0, "reliable": False,
                "note": "אין לפריט ביקוש בכלל בנתונים"}

    first = max(window_start, min(by_day))
    n = (end - first).days + 1
    series = [by_day.get(first + timedelta(days=i), 0) for i in range(n)]
    mean = statistics.fmean(series)
    std = statistics.stdev(series) if n >= 2 else 0.0
    reliable = n >= MIN_RELIABLE_DAYS
    return {
        **result,
        "window_start": first.isoformat(),
        "history_days": n,
        "mean_daily": round(mean, 3),
        "std_daily": round(std, 3),
        "total_qty": sum(series),
        "reliable": reliable,
        "note": "" if reliable else f"רק {n} ימי היסטוריה (פחות מ־{MIN_RELIABLE_DAYS}): ההערכה לא אמינה",
    }


# ---------- tool 3: inventory_policy ----------

def inventory_policy(sku: str | None = None, service_level: float = 0.95) -> dict:
    """SS, ROP and EOQ for one item, or for all items when sku is omitted.

    SS = z * sigma_d * sqrt(L),  ROP = d_bar * L + SS,  EOQ = sqrt(2 * D * S / H)
    D = 365 * d_bar,  H = unit_cost * holding_rate.  Quantities are rounded up to whole units.
    Order when on_hand + on_order <= ROP (rounded), and the item has demand.
    """
    try:
        service_level = round(float(service_level), 2)
    except (TypeError, ValueError):
        return {"error": "service_level חייב להיות מספר, למשל 0.95"}
    if service_level not in Z_BY_SERVICE_LEVEL:
        return {"error": "רמות שירות נתמכות: 0.90, 0.95, 0.99"}

    if sku is not None:
        return _policy_for(normalize_sku(sku), service_level)

    results = [_policy_for(s, service_level) for s in _items()]
    to_order = [r for r in results if r["should_order"]]
    return {
        "service_level": service_level,
        "checked": len(results),
        "items_to_order": to_order,
        "flagged": [{"sku": r["sku"], "name": r["name"], "warning": r["warning"]}
                    for r in results if r["warning"]],
    }


def _policy_for(sku: str, service_level: float) -> dict:
    items = _items()
    if sku not in items:
        return _unknown(sku)
    it, st = items[sku], _stock()[sku]
    stats = get_demand_stats(sku, DEFAULT_DAYS)

    z = Z_BY_SERVICE_LEVEL[service_level]
    lead = int(it["lead_time_days"])
    d_bar, sigma = stats["mean_daily"], stats["std_daily"]
    S, H = float(it["order_cost"]), float(it["unit_cost"]) * float(it["holding_rate"])

    ss = z * sigma * math.sqrt(lead)
    rop = d_bar * lead + ss
    eoq = math.sqrt(2 * 365 * d_bar * S / H) if d_bar > 0 else 0.0

    position = int(st["on_hand"]) + int(st["on_order"])
    rop_units = math.ceil(rop)
    should_order = d_bar > 0 and position <= rop_units

    warning = stats["note"]
    if d_bar == 0:
        warning = "אין ביקוש לפריט: לא ממליצים להזמין"

    return {
        "sku": sku,
        "name": it["name"],
        "service_level": service_level,
        "z": z,
        "lead_time_days": lead,
        "mean_daily": d_bar,
        "std_daily": sigma,
        "history_days": stats["history_days"],
        "reliable": stats["reliable"],
        "safety_stock": math.ceil(ss),
        "reorder_point": rop_units,
        "eoq": math.ceil(eoq),
        "on_hand": int(st["on_hand"]),
        "on_order": int(st["on_order"]),
        "inventory_position": position,
        "should_order": should_order,
        "order_qty": math.ceil(eoq) if should_order else 0,
        "warning": warning,
    }


# ---------- tool 4: draft_purchase_request ----------

def draft_purchase_request(sku: str, qty: int, reason: str) -> dict:
    """Append a draft purchase request to purchase_requests.csv.

    Writes a local file only; sends nothing out. The app must call it only
    after the user clicked "אשר" (approve).
    """
    sku = normalize_sku(sku)
    if sku not in _items():
        return _unknown(sku)
    try:
        qty = int(qty)
    except (TypeError, ValueError):
        return {"error": "qty חייב להיות מספר שלם"}
    if qty <= 0:
        return {"error": "qty חייב להיות גדול מ־0"}
    if not str(reason or "").strip():
        return {"error": "חסר נימוק (reason)"}

    path = data_dir() / "purchase_requests.csv"
    existing = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    request_id = f"PR-{len(existing) + 1:04d}"
    row = {"request_id": request_id, "created_at": datetime.now().isoformat(timespec="seconds"),
           "sku": sku, "qty": qty, "reason": str(reason).strip(), "status": "draft"}
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            w.writeheader()
        w.writerow(row)
    return {"ok": True, **row, "file": "purchase_requests.csv"}
