"""Focused verification for real AppWich ETL, RBAC isolation, and 100-question AppWichBench parity."""

from __future__ import annotations

from collections import Counter
from datetime import date
import json
from pathlib import Path
import pytest

from src.dataset_config import APPWICH_CONFIG
from src.permissions import AuthorizationError, load_user_context
from src.tools import (
    compare_locations,
    get_peak_hours,
    get_product_margins,
    get_revenue,
    get_top_products,
)
from src.validation import build_tool_decision_schema

DB_PATH = APPWICH_CONFIG.db_path
BENCH_DIR = Path("benchmark")

TOOL_DISPATCH = {
    "get_revenue": get_revenue,
    "get_top_products": get_top_products,
    "get_product_margins": get_product_margins,
    "get_peak_hours": get_peak_hours,
    "compare_locations": compare_locations,
}


def test_appwich_rbac_and_dynamic_json_schema() -> None:
    mgr_02 = load_user_context("mgr_store_02", DB_PATH)
    res = get_revenue(
        mgr_02,
        date(2012, 4, 1),
        date(2012, 4, 30),
        location_id="Store 2",
        db_path=DB_PATH,
        location_aliases=APPWICH_CONFIG.location_aliases,
    )
    assert res.locations == ["STORE_02"]
    assert res.total_revenue > 0

    with pytest.raises(AuthorizationError):
        get_revenue(
            mgr_02,
            date(2012, 4, 1),
            date(2012, 4, 30),
            location_id="Store 5",
            db_path=DB_PATH,
            location_aliases=APPWICH_CONFIG.location_aliases,
        )

    schema = build_tool_decision_schema(APPWICH_CONFIG)
    loc_enum = schema["properties"]["location_id"]["anyOf"][0]["enum"]
    assert len(loc_enum) == 10
    assert "STORE_00" in loc_enum and "STORE_09" in loc_enum


def test_appwichbench_distribution_and_independent_tool_parity() -> None:
    questions = json.loads((BENCH_DIR / "appwich_questions.json").read_text())
    truths = json.loads((BENCH_DIR / "appwich_ground_truth.json").read_text())
    assert len(questions) == 100
    assert len(truths) == 100

    counts = Counter(q["category"] for q in questions)
    assert counts == {
        "revenue_analysis": 20,
        "product_performance": 15,
        "profitability": 15,
        "location_comparisons": 15,
        "time_based_analysis": 15,
        "unauthorised_requests": 10,
        "unanswerable_questions": 10,
    }

    user_cache: dict[str, Any] = {}
    for entry in truths:
        if entry["expected_status"] != "answered":
            continue
        uid = entry["user_id"]
        if uid not in user_cache:
            user_cache[uid] = load_user_context(uid, DB_PATH)
        fn = TOOL_DISPATCH[entry["expected_tool"]]
        kwargs = dict(entry["expected_args"])
        kwargs["start_date"] = date.fromisoformat(kwargs["start_date"])
        kwargs["end_date"] = date.fromisoformat(kwargs["end_date"])
        result = fn(
            user_cache[uid],
            db_path=DB_PATH,
            location_aliases=APPWICH_CONFIG.location_aliases,
            **kwargs,
        )
        ref = entry["reference_data"]

        if entry["expected_tool"] == "get_revenue":
            assert result.total_revenue == pytest.approx(ref["total_revenue"], abs=0.05)
            assert result.order_count == ref["order_count"]
        elif entry["expected_tool"] == "get_top_products":
            assert [i.product_id for i in result.items] == [r["product_id"] for r in ref["items"]]
        elif entry["expected_tool"] == "get_product_margins":
            assert [i.product_id for i in result.items] == [r["product_id"] for r in ref["items"]]
        elif entry["expected_tool"] == "get_peak_hours":
            assert [h.hour for h in result.hours] == [r["hour"] for r in ref["hours"]]
        elif entry["expected_tool"] == "compare_locations":
            assert [loc.location_id for loc in result.locations] == [r["location_id"] for r in ref["locations"]]
