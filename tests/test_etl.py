"""Focused tests for synthetic data generation, Pandas ETL, and DuckDB integrity."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import duckdb
import pandas as pd
import pytest

from data.generate_data import generate_raw_datasets
from src.database import get_connection, get_table_counts
from src.preprocessing import parse_mixed_dates, run_etl


@pytest.fixture(scope="module")
def etl_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("localops_etl")
    raw_dir = base / "raw"
    db_path = base / "localops.duckdb"
    generate_raw_datasets(raw_dir, seed=42, target_orders=1_000, num_days=30)
    return raw_dir, db_path


def test_generator_is_deterministic(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    paths_a = generate_raw_datasets(dir_a, seed=99, target_orders=200, num_days=14)
    paths_b = generate_raw_datasets(dir_b, seed=99, target_orders=200, num_days=14)
    for key in paths_a:
        assert paths_a[key].read_text() == paths_b[key].read_text(), f"Mismatch in {key}"


def test_etl_cleans_messiness_and_loads_all_tables(etl_env: tuple[Path, Path]) -> None:
    raw_dir, db_path = etl_env
    report = run_etl(raw_dir=raw_dir, db_path=db_path)

    assert report.restaurants_loaded == 3
    assert report.products_loaded == 12
    assert report.permissions_loaded == 4
    assert report.orders_loaded == 1_000
    assert report.order_items_loaded > 1_000
    assert report.epos_duplicates_removed > 0
    assert report.expense_duplicates_removed > 0
    assert report.inventory_duplicates_removed > 0

    counts = get_table_counts(db_path)
    assert counts["orders"] == 1_000
    assert counts["restaurants"] == 3
    assert counts["products"] == 12
    assert counts["inventory"] == 30 * 3 * 12  # 30 days * 3 locations * 12 products


def test_duckdb_has_no_nulls_and_valid_ranges(etl_env: tuple[Path, Path]) -> None:
    _, db_path = etl_env
    with get_connection(db_path, read_only=True) as conn:
        # No negative or zero selling prices / quantities
        bad_items = conn.execute(
            "SELECT COUNT(*) FROM order_items WHERE quantity <= 0 OR selling_price <= 0"
        ).fetchone()[0]
        assert bad_items == 0

        # No negative waste or stock levels
        bad_inv = conn.execute(
            "SELECT COUNT(*) FROM inventory WHERE stock_level < 0 OR waste_quantity < 0"
        ).fetchone()[0]
        assert bad_inv == 0

        # Expense categories properly normalised to Title Case without whitespace
        cats = [
            row[0]
            for row in conn.execute("SELECT DISTINCT category FROM expenses ORDER BY 1").fetchall()
        ]
        assert set(cats).issubset({"Maintenance", "Marketing", "Rent", "Suppliers", "Utilities"})

        # Permissions array contains canonical locations
        dir_locs = conn.execute(
            "SELECT authorised_locations FROM permissions WHERE role = 'director'"
        ).fetchone()[0]
        assert set(dir_locs) == {"LOC_SOHO", "LOC_SHOREDITCH", "LOC_CAMDEN"}


def test_parse_mixed_dates_does_not_swap_iso_month_and_day() -> None:
    series = pd.Series(["2026-01-02", "02/01/2026", "02-Jan-2026", "2026-02-01", "01/02/2026", "01-Feb-2026"])
    parsed = list(parse_mixed_dates(series))
    assert parsed == [
        date(2026, 1, 2),
        date(2026, 1, 2),
        date(2026, 1, 2),
        date(2026, 2, 1),
        date(2026, 2, 1),
        date(2026, 2, 1),
    ]


def test_read_only_connection_blocks_writes(etl_env: tuple[Path, Path]) -> None:
    _, db_path = etl_env
    with get_connection(db_path, read_only=True) as conn:
        with pytest.raises(duckdb.InvalidInputException):
            conn.execute("DELETE FROM orders")
