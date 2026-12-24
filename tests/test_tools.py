"""Tests for the tools, on a tiny hand-made dataset whose answers are worked out by hand.

Run from the repo root:  python -m pytest
"""
import csv
import math

import pytest

from tools import run_tool
from tools.inventory import (draft_purchase_request, get_demand_stats, get_stock,
                             inventory_policy, normalize_sku)


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture(autouse=True)
def tiny_data(tmp_path, monkeypatch):
    # SKU-001: 4 days of history (12..15 Dec), one day without sales -> demand 10, 0, 20, 10
    # SKU-002: no demand at all
    write(tmp_path / "items.csv", ["sku", "name", "unit_cost", "order_cost", "holding_rate", "lead_time_days"],
          [["SKU-001", "פריט א", 10, 50, 0.2, 4], ["SKU-002", "פריט ב", 5, 100, 0.25, 7]])
    write(tmp_path / "stock.csv", ["sku", "on_hand", "on_order"], [["SKU-001", 50, 10], ["SKU-002", 12, 0]])
    write(tmp_path / "demand.csv", ["date", "sku", "qty"],
          [["2026-12-12", "SKU-001", 10], ["2026-12-14", "SKU-001", 20], ["2026-12-15", "SKU-001", 10]])
    monkeypatch.setenv("INVENTORY_DATA_DIR", str(tmp_path))
    return tmp_path


def test_normalize_sku():
    assert normalize_sku("sku 17") == "SKU-017"
    assert normalize_sku("17") == "SKU-017"
    assert normalize_sku("SKU-017") == "SKU-017"


def test_demand_stats_fills_missing_days_with_zero():
    s = get_demand_stats("SKU-001")
    assert s["history_days"] == 4
    assert s["mean_daily"] == 10.0
    assert s["std_daily"] == round(math.sqrt(200 / 3), 3)  # sample std of 10, 0, 20, 10
    assert s["reliable"] is False


def test_policy_matches_hand_calculation():
    p = inventory_policy("SKU-001", 0.95)
    sd = math.sqrt(200 / 3)
    ss = 1.65 * round(sd, 3) * 2              # sqrt(L) = sqrt(4) = 2
    assert p["safety_stock"] == math.ceil(ss) == 27
    assert p["reorder_point"] == math.ceil(10 * 4 + ss) == 67
    assert p["eoq"] == math.ceil(math.sqrt(2 * 3650 * 50 / 2)) == 428   # H = 10 * 0.2
    assert p["inventory_position"] == 60
    assert p["should_order"] is True and p["order_qty"] == 428
    assert p["warning"]  # only 4 days of history


def test_no_demand_item_is_not_ordered():
    p = inventory_policy("SKU-002")
    assert p["should_order"] is False and p["order_qty"] == 0 and p["warning"]


def test_policy_for_all_items():
    r = inventory_policy()
    assert r["checked"] == 2
    assert [x["sku"] for x in r["items_to_order"]] == ["SKU-001"]
    assert {x["sku"] for x in r["flagged"]} == {"SKU-001", "SKU-002"}


def test_holding_cost():
    s = get_stock("SKU-001")
    assert s["annual_holding_cost"] == 100.0   # 50 * 10 * 0.2
    assert get_stock()["total_annual_holding_cost"] == 100.0 + 15.0


@pytest.mark.parametrize("call", [
    lambda: get_stock("SKU-999"),
    lambda: get_demand_stats("SKU-001", days=0),
    lambda: inventory_policy("SKU-001", 0.5),
    lambda: draft_purchase_request("SKU-001", -3, "x"),
    lambda: draft_purchase_request("SKU-001", 5, ""),
])
def test_errors_are_returned_not_raised(call):
    assert "error" in call()


def test_draft_writes_local_file(tiny_data):
    r1 = draft_purchase_request("SKU-001", 428, "מתחת ל־ROP")
    r2 = draft_purchase_request("SKU-002", 5, "בדיקה")
    assert r1["request_id"] == "PR-0001" and r2["request_id"] == "PR-0002"
    rows = list(csv.DictReader((tiny_data / "purchase_requests.csv").open(encoding="utf-8")))
    assert [r["sku"] for r in rows] == ["SKU-001", "SKU-002"]


def test_run_tool_handles_bad_input():
    assert "error" in run_tool("no_such_tool", {})
    assert "error" in run_tool("get_stock", "{not json")
    assert "error" in run_tool("get_stock", {"wrong_arg": 1})
    assert run_tool("get_stock", '{"sku": "SKU-001"}')["on_hand"] == 50


def test_null_sku_means_every_item(tiny_data):
    # some models send "sku": null instead of leaving it out; the schema allows it, the tool reads it as "every item"
    from tools import TOOL_SCHEMAS
    optional = {s["function"]["name"]: s["function"]["parameters"]["properties"]["sku"]["type"]
                for s in TOOL_SCHEMAS if s["function"]["name"] in ("get_stock", "inventory_policy")}
    assert optional == {"get_stock": ["string", "null"], "inventory_policy": ["string", "null"]}
    assert run_tool("get_stock", {"sku": None}) == run_tool("get_stock", {})
    assert run_tool("inventory_policy", {"sku": None}) == run_tool("inventory_policy", {})
