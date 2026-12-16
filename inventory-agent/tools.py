"""The agent's four tools. Every tool is deterministic and returns a JSON-able dict.
On a problem a tool returns {"error": "<explanation>"} and never raises.
All calculations happen here, never in the model.

Formulas (appendix A, project 6):
  d = mean daily demand, sd = std of daily demand (over the last `days` days)
  D = 365 * d (annual demand), H = unit_cost * holding_rate (annual holding cost per unit)
  SS  = z * sd * sqrt(L)
  ROP = d * L + SS
  EOQ = sqrt(2 * D * S / H)
Reorder an item when on_hand + on_order <= ROP. Quantities are rounded UP to whole units.
"""
import csv
import math
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
REQUESTS_FILE = DATA_DIR / "purchase_requests.csv"
MIN_DAYS_RELIABLE = 30   # fewer days of history -> estimate flagged as unreliable
Z = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}  # values used in the course


def _read(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


ITEMS = {r["sku"]: r for r in _read("items.csv")}
STOCK = {r["sku"]: r for r in _read("stock.csv")}
DEMAND = defaultdict(list)  # sku -> [(date, qty)] sorted by date
for r in _read("demand.csv"):
    DEMAND[r["sku"]].append((date.fromisoformat(r["date"]), int(r["qty"])))
LAST_DAY = max(d for rows in DEMAND.values() for d, _ in rows)


def _check_sku(sku):
    if sku not in ITEMS:
        return {"error": f"SKU {sku} does not exist"}
    return None


def get_stock(sku: str = None) -> dict:
    """Stock on hand and on order, plus the annual cost of holding the current stock."""
    if sku and (err := _check_sku(sku)):
        return err
    skus = [sku] if sku else list(ITEMS)
    rows = []
    for s in skus:
        it, st = ITEMS[s], STOCK[s]
        hold = int(st["on_hand"]) * float(it["unit_cost"]) * float(it["holding_rate"])
        rows.append({"sku": s, "name": it["name"], "on_hand": int(st["on_hand"]),
                     "on_order": int(st["on_order"]), "annual_holding_cost": round(hold, 2)})
    return {"items": rows, "total_annual_holding_cost": round(sum(r["annual_holding_cost"] for r in rows), 2)}


def get_demand_stats(sku: str, days: int = 90) -> dict:
    """Mean and std of daily demand over the last `days` days, and how many days of data exist."""
    if err := _check_sku(sku):
        return err
    if not isinstance(days, int) or days < 1:
        return {"error": "days must be a positive integer"}
    start = LAST_DAY - timedelta(days=days - 1)
    qtys = [q for d, q in DEMAND[sku] if d >= start]
    if not qtys:
        return {"sku": sku, "days_with_data": 0, "mean_daily": 0.0, "std_daily": 0.0,
                "reliable": False, "note": "no demand history"}
    return {"sku": sku, "days_requested": days, "days_with_data": len(qtys),
            "mean_daily": round(statistics.mean(qtys), 3),
            "std_daily": round(statistics.stdev(qtys), 3) if len(qtys) > 1 else 0.0,
            "reliable": len(qtys) >= MIN_DAYS_RELIABLE}


def _policy_one(sku, service_level, days):
    it, st = ITEMS[sku], STOCK[sku]
    ds = get_demand_stats(sku, days)
    d, sd = ds["mean_daily"], ds["std_daily"]
    L, S = int(it["lead_time_days"]), float(it["order_cost"])
    H = float(it["unit_cost"]) * float(it["holding_rate"])
    ss = Z[service_level] * sd * math.sqrt(L)
    rop = d * L + ss
    eoq = math.sqrt(2 * 365 * d * S / H) if d > 0 else 0.0
    position = int(st["on_hand"]) + int(st["on_order"])
    reorder = d > 0 and position <= rop
    return {"sku": sku, "name": it["name"], "on_hand": int(st["on_hand"]), "on_order": int(st["on_order"]),
            "mean_daily": d, "std_daily": sd, "lead_time_days": L,
            "safety_stock": math.ceil(ss), "reorder_point": math.ceil(rop), "eoq": math.ceil(eoq),
            "needs_reorder": reorder, "recommended_qty": math.ceil(eoq) if reorder else 0,
            "days_with_data": ds["days_with_data"], "reliable": ds["reliable"]}


def inventory_policy(sku: str = None, service_level: float = 0.95, days: int = 90) -> dict:
    """SS, ROP and EOQ for one SKU, or for all SKUs if sku is omitted (then also a reorder list)."""
    if service_level not in Z:
        return {"error": "service_level must be 0.90, 0.95 or 0.99"}
    if sku:
        if err := _check_sku(sku):
            return err
        return _policy_one(sku, service_level, days)
    rows = [_policy_one(s, service_level, days) for s in ITEMS]
    to_order = [r for r in rows if r["needs_reorder"]]
    return {"service_level": service_level, "items_to_order": to_order,
            "count_to_order": len(to_order),
            "unreliable_items": [r["sku"] for r in rows if not r["reliable"]],
            "no_demand_items": [r["sku"] for r in rows if r["mean_daily"] == 0]}


def draft_purchase_request(sku: str, qty: int, reason: str) -> dict:
    """Write a draft purchase request. The app calls this only after the user clicks Approve."""
    if err := _check_sku(sku):
        return err
    if isinstance(qty, float) and qty.is_integer():
        qty = int(qty)
    if not isinstance(qty, int) or qty <= 0:
        return {"error": "qty must be a positive whole number"}
    new_file = not REQUESTS_FILE.exists()
    with open(REQUESTS_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "sku", "qty", "reason"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), sku, qty, reason])
    return {"ok": True, "sku": sku, "qty": qty}


TOOL_FUNCTIONS = {f.__name__: f for f in (get_stock, get_demand_stats, inventory_policy,
                                          draft_purchase_request)}
WRITE_TOOLS = {"draft_purchase_request"}  # need the user's confirmation in the UI

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_stock",
        "description": "Stock on hand and on order per SKU, and the annual cost of holding the current stock. "
                       "Omit sku to get all items and the total.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "e.g. SKU-017"}}}}},
    {"type": "function", "function": {
        "name": "get_demand_stats",
        "description": "Mean and standard deviation of daily demand for a SKU over the last N days, "
                       "and how many days of data exist (reliable=false if too few).",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string"}, "days": {"type": "integer", "default": 90}},
            "required": ["sku"]}}},
    {"type": "function", "function": {
        "name": "inventory_policy",
        "description": "Compute safety stock, reorder point (ROP) and EOQ. With a sku: one item. "
                       "Without sku: all items, and the list of items to order today "
                       "(on_hand + on_order <= ROP) with recommended quantities.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string"},
            "service_level": {"type": "number", "enum": [0.90, 0.95, 0.99], "default": 0.95}}}}},
    {"type": "function", "function": {
        "name": "draft_purchase_request",
        "description": "Create a draft purchase request for a SKU. The user must confirm before it is saved.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string"}, "qty": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["sku", "qty", "reason"]}}},
]
