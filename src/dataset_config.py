"""Dataset configuration registry for slm-bi-bench (Synthetic UK Group + Real AppWich Chain).

Single source of truth for dataset-specific locations, aliases, date bounds, currency,
and shared metric glossary so all architectures and tools stay dataset-agnostic.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from pydantic import BaseModel


class DatasetConfig(BaseModel):
    name: str
    db_path: Path
    start_date: date
    end_date: date
    currency_symbol: str
    locations: dict[str, str]
    location_aliases: dict[str, str]
    glossary: str


SYNTHETIC_UK_CONFIG = DatasetConfig(
    name="synthetic_uk",
    db_path=Path("data/processed/localops.duckdb"),
    start_date=date(2026, 1, 1),
    end_date=date(2026, 3, 31),
    currency_symbol="£",
    locations={
        "LOC_SOHO": "Soho Kitchen",
        "LOC_SHOREDITCH": "Shoreditch Bistro",
        "LOC_CAMDEN": "Camden Grill",
    },
    location_aliases={
        "loc_soho": "LOC_SOHO",
        "soho": "LOC_SOHO",
        "soho kitchen": "LOC_SOHO",
        "loc_shoreditch": "LOC_SHOREDITCH",
        "shoreditch": "LOC_SHOREDITCH",
        "shoreditch bistro": "LOC_SHOREDITCH",
        "loc_camden": "LOC_CAMDEN",
        "camden": "LOC_CAMDEN",
        "camden grill": "LOC_CAMDEN",
    },
    glossary="""Business Metric Glossary & Data Scope (LocalOps AI):
- Available date range: 2026-01-01 through 2026-03-31 (Q1 2026, 90 days).
- Locations:
  - LOC_SOHO = Soho Kitchen
  - LOC_SHOREDITCH = Shoreditch Bistro
  - LOC_CAMDEN = Camden Grill
- Revenue = SUM(order_items.quantity * order_items.selling_price), in GBP (£), rounded to 2 decimals.
- Order count = COUNT(DISTINCT orders.order_id).
- Average order value (AOV) = Revenue / Order count.
- Ingredient cost = SUM(order_items.quantity * products.ingredient_cost).
- Gross profit = Revenue - Ingredient cost.
- Margin percentage (margin_pct) = 100.0 * Gross profit / Revenue.
- Peak hours = EXTRACT(HOUR FROM orders.order_time), ranked by order_count DESC, revenue DESC.
- Net operating profit (location comparison) = Revenue - SUM(expenses.amount) - SUM(staff.labour_cost).
- Unsupported metrics (NOT in database): customer NPS/ratings, weather, competitor prices, future forecasts (e.g. 2027), delivery driver ratings, table turnover time, allergen complaints, Wi-Fi usage, social media followers, reservation no-shows.
""",
)

_APPWICH_LOCATIONS: dict[str, str] = {
    "STORE_00": "Store 0 (Trading Post StripMall)",
    "STORE_01": "Store 1 (Power City FreeStanding)",
    "STORE_02": "Store 2 (Power City FreeStanding)",
    "STORE_03": "Store 3 (Rail City FreeStanding)",
    "STORE_04": "Store 4 (Rail City FreeStanding)",
    "STORE_05": "Store 5 (West Power City StripMall)",
    "STORE_06": "Store 6 (Churchton FreeStanding)",
    "STORE_07": "Store 7 (Power City StripMall)",
    "STORE_08": "Store 8 (Rail City FreeStanding)",
    "STORE_09": "Store 9 (Littletown StripMall)",
}

_APPWICH_ALIASES: dict[str, str] = {}
for _loc_id, _loc_name in _APPWICH_LOCATIONS.items():
    _num = _loc_id.split("_")[1]
    _APPWICH_ALIASES[_loc_id.lower()] = _loc_id
    _APPWICH_ALIASES[_loc_name.lower()] = _loc_id
    _APPWICH_ALIASES[f"store {int(_num)}"] = _loc_id
    _APPWICH_ALIASES[f"store {_num}"] = _loc_id

APPWICH_CONFIG = DatasetConfig(
    name="appwich_real",
    db_path=Path("data/processed/appwich.duckdb"),
    start_date=date(2012, 1, 1),
    end_date=date(2012, 12, 31),
    currency_symbol="$",
    locations=_APPWICH_LOCATIONS,
    location_aliases=_APPWICH_ALIASES,
    glossary="""Business Metric Glossary & Data Scope (Sandwich Analytics Real POS — 2012 Stores 0-9 Cohort):
- Available date range: 2012-01-01 through 2012-12-31 (full year 2012, 10 untruncated stores).
- Locations (10 stores):
  - STORE_00 = Store 0 (Trading Post StripMall)
  - STORE_01 = Store 1 (Power City FreeStanding)
  - STORE_02 = Store 2 (Power City FreeStanding)
  - STORE_03 = Store 3 (Rail City FreeStanding)
  - STORE_04 = Store 4 (Rail City FreeStanding)
  - STORE_05 = Store 5 (West Power City StripMall)
  - STORE_06 = Store 6 (Churchton FreeStanding)
  - STORE_07 = Store 7 (Power City StripMall)
  - STORE_08 = Store 8 (Rail City FreeStanding)
  - STORE_09 = Store 9 (Littletown StripMall)
- Business rules: Cohort restricted to Stores 0-9 (93.2%-96.4% receipt-to-item coverage); returned receipts (Return = True) and non-positive price coupon lines (Price <= 0) are excluded; exact duplicate item rows are deduplicated.
- Revenue = SUM(order_items.quantity * order_items.selling_price), in USD ($), rounded to 2 decimals.
- Order count = COUNT(DISTINCT orders.order_id).
- Average order value (AOV) = Revenue / Order count.
- Ingredient cost = SUM(order_items.quantity * products.ingredient_cost).
- Gross profit = Revenue - Ingredient cost.
- Margin percentage (margin_pct) = 100.0 * Gross profit / Revenue.
- Peak hours = EXTRACT(HOUR FROM orders.order_time), ranked by order_count DESC, revenue DESC.
- Net operating profit (location comparison) = Revenue - SUM(expenses.amount) - SUM(staff.labour_cost).
- Unsupported metrics (NOT in database): customer NPS/ratings, social media followers, competitor menu prices, future forecasts (e.g. 2015 or 2026), delivery driver ratings, table turnover time, allergen complaints, Wi-Fi usage, employee payroll/hours, inventory waste.
""",
)

DATASET_REGISTRY: dict[str, DatasetConfig] = {
    "synthetic_uk": SYNTHETIC_UK_CONFIG,
    "appwich_real": APPWICH_CONFIG,
}
