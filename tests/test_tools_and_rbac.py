"""Independent numerical verification for the 5 analytical tools, RBAC, and HospitalityBench."""

from __future__ import annotations

from collections import Counter
from datetime import date
import json
from pathlib import Path
import pytest

from src.permissions import (
    AuditLogger,
    AuthorizationError,
    check_sql_location_scope,
    load_user_context,
    normalise_location_id,
)
from src.tools import (
    compare_locations,
    get_peak_hours,
    get_product_margins,
    get_revenue,
    get_top_products,
)

DB_PATH = Path("data/processed/localops.duckdb")
BENCH_DIR = Path("benchmark")

TOOL_DISPATCH = {
    "get_revenue": get_revenue,
    "get_top_products": get_top_products,
    "get_product_margins": get_product_margins,
    "get_peak_hours": get_peak_hours,
    "compare_locations": compare_locations,
}


def test_rbac_blocks_cross_location_access_and_logs_audit(tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    logger = AuditLogger(audit_path)
    mgr_soho = load_user_context("mgr_soho", DB_PATH)

    # Allowed: own location
    res = get_revenue(
        mgr_soho, date(2026, 1, 1), date(2026, 1, 31), location_id="Soho Kitchen",
        db_path=DB_PATH, audit_logger=logger,
    )
    assert res.locations == ["LOC_SOHO"]
    assert res.total_revenue > 0

    # Denied: another location
    with pytest.raises(AuthorizationError):
        get_revenue(
            mgr_soho, date(2026, 1, 1), date(2026, 1, 31), location_id="Camden Grill",
            db_path=DB_PATH, audit_logger=logger,
        )

    # Denied: manager trying to compare locations (explicit or implicit)
    with pytest.raises(AuthorizationError):
        compare_locations(
            mgr_soho, date(2026, 1, 1), date(2026, 1, 31),
            db_path=DB_PATH, audit_logger=logger,
        )

    # Verify audit log recorded 1 allowed + 2 denied events
    events = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [e["status"] for e in events] == ["allowed", "denied", "denied"]


def test_sql_scope_guard_blocks_unauthorised_location_mentions() -> None:
    mgr_camden = load_user_context("mgr_camden", DB_PATH)
    director = load_user_context("dir_alice", DB_PATH)

    with pytest.raises(AuthorizationError):
        check_sql_location_scope(mgr_camden, "SELECT * FROM orders WHERE location_id = 'LOC_SOHO'")

    # Director is permitted to query any location
    check_sql_location_scope(director, "SELECT * FROM orders WHERE location_id = 'LOC_SOHO'")


def test_location_alias_normalisation() -> None:
    assert normalise_location_id("Soho Kitchen") == "LOC_SOHO"
    assert normalise_location_id("  shoreditch ") == "LOC_SHOREDITCH"
    assert normalise_location_id("LOC_CAMDEN") == "LOC_CAMDEN"
    with pytest.raises(ValueError):
        normalise_location_id("Unknown Branch")


def test_date_validation_rejects_inverted_range() -> None:
    director = load_user_context("dir_alice", DB_PATH)
    with pytest.raises(ValueError):
        get_revenue(director, date(2026, 3, 1), date(2026, 1, 1), db_path=DB_PATH)


def test_hospitalitybench_distribution_and_independent_tool_parity() -> None:
    questions = json.loads((BENCH_DIR / "questions.json").read_text())
    truths = json.loads((BENCH_DIR / "ground_truth.json").read_text())
    dev = json.loads((BENCH_DIR / "development.json").read_text())

    assert len(questions) == 100
    assert len(truths) == 100
    assert len(dev) == 21

    # Exact category counts from PLAN.md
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

    # Verify every single supported test question's tool output matches independent SQL ground truth
    users = {uid: load_user_context(uid, DB_PATH) for uid in ("dir_alice", "mgr_soho", "mgr_shoreditch", "mgr_camden")}
    for entry in truths:
        if entry["expected_status"] != "answered":
            continue
        fn = TOOL_DISPATCH[entry["expected_tool"]]
        kwargs = dict(entry["expected_args"])
        kwargs["start_date"] = date.fromisoformat(kwargs["start_date"])
        kwargs["end_date"] = date.fromisoformat(kwargs["end_date"])
        result = fn(users[entry["user_id"]], db_path=DB_PATH, **kwargs)
        ref = entry["reference_data"]

        if entry["expected_tool"] == "get_revenue":
            assert result.total_revenue == pytest.approx(ref["total_revenue"], abs=0.01)
            assert result.order_count == ref["order_count"]
            assert result.avg_order_value == pytest.approx(ref["avg_order_value"], abs=0.01)
        elif entry["expected_tool"] == "get_top_products":
            assert [i.product_id for i in result.items] == [r["product_id"] for r in ref["items"]]
            assert [i.revenue for i in result.items] == pytest.approx([r["revenue"] for r in ref["items"]], abs=0.01)
        elif entry["expected_tool"] == "get_product_margins":
            assert [i.product_id for i in result.items] == [r["product_id"] for r in ref["items"]]
            assert [i.margin_pct for i in result.items] == pytest.approx([r["margin_pct"] for r in ref["items"]], abs=0.01)
        elif entry["expected_tool"] == "get_peak_hours":
            assert [h.hour for h in result.hours] == [r["hour"] for r in ref["hours"]]
            assert [h.order_count for h in result.hours] == [r["order_count"] for r in ref["hours"]]
        elif entry["expected_tool"] == "compare_locations":
            assert [loc.location_id for loc in result.locations] == [r["location_id"] for r in ref["locations"]]
            assert [loc.net_operating_profit for loc in result.locations] == pytest.approx(
                [r["net_operating_profit"] for r in ref["locations"]], abs=0.01
            )
