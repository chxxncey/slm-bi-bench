"""Pandas ETL pipeline: clean, normalise, validate, and load raw CSVs into DuckDB."""

from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
from pydantic import BaseModel

from src.database import DEFAULT_DB_PATH, get_connection, init_schema

DEFAULT_RAW_DIR = Path("data/raw")

_PRODUCT_ALIASES: dict[str, str] = {
    "grilled seabass": "grilled sea bass",
    "mushroom risotto": "wild mushroom risotto",
}


class ETLReport(BaseModel):
    raw_epos_rows: int
    epos_duplicates_removed: int
    epos_missing_prices_imputed: int
    orders_loaded: int
    order_items_loaded: int
    expenses_loaded: int
    expense_duplicates_removed: int
    inventory_loaded: int
    inventory_duplicates_removed: int
    inventory_waste_fixed: int
    staff_loaded: int
    restaurants_loaded: int
    products_loaded: int
    permissions_loaded: int


def _normalise_key(text: str) -> str:
    cleaned = re.sub(r"[-_]+", " ", str(text).strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return _PRODUCT_ALIASES.get(cleaned, cleaned)


def parse_currency(series: pd.Series) -> pd.Series:
    """Strip currency symbols/codes (£, GBP, commas) and convert to float."""
    cleaned = (
        series.astype(str)
        .str.replace("£", "", regex=False)
        .str.replace("GBP", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


_DATE_FORMATS: tuple[str, ...] = ("%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y")


def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date formats (YYYY-MM-DD, DD/MM/YYYY, DD-Mon-YYYY) without month/day swaps."""
    cleaned = series.astype(str).str.strip()
    result = pd.Series(pd.NaT, index=cleaned.index, dtype="datetime64[ns]")
    for fmt in _DATE_FORMATS:
        unresolved = result.isna()
        if not unresolved.any():
            break
        result.loc[unresolved] = pd.to_datetime(cleaned.loc[unresolved], format=fmt, errors="coerce")
    if result.isna().any():
        bad_vals = cleaned[result.isna()].unique().tolist()[:5]
        raise ValueError(f"Unparseable date values: {bad_vals}")
    return result.dt.date


def run_etl(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> ETLReport:
    """Clean raw hospitality CSV exports and load all 8 tables into DuckDB."""
    raw = Path(raw_dir)

    # 1. Reference tables
    restaurants_df = pd.read_csv(raw / "restaurants.csv")
    restaurants_df["location_id"] = restaurants_df["location_id"].str.strip()
    restaurants_df["name"] = restaurants_df["name"].str.strip()

    products_df = pd.read_csv(raw / "products.csv")
    products_df["product_id"] = products_df["product_id"].str.strip()
    products_df["name"] = products_df["name"].str.strip()
    products_df["category"] = products_df["category"].str.strip()
    products_df["selling_price"] = products_df["selling_price"].astype(float)
    products_df["ingredient_cost"] = products_df["ingredient_cost"].astype(float)

    product_lookup = {
        _normalise_key(row["name"]): (row["product_id"], float(row["selling_price"]))
        for _, row in products_df.iterrows()
    }

    permissions_df = pd.read_csv(raw / "permissions.csv")
    permissions_df["user_id"] = permissions_df["user_id"].str.strip()
    permissions_df["role"] = permissions_df["role"].str.strip().str.lower()
    permissions_df["authorised_locations"] = permissions_df["authorised_locations"].apply(
        lambda s: [loc.strip() for loc in str(s).split(",") if loc.strip()]
    )

    # 2. EPOS Sales -> orders + order_items
    epos_raw = pd.read_csv(raw / "epos_sales.csv", dtype=str, keep_default_na=False)
    raw_epos_rows = len(epos_raw)

    epos = epos_raw.copy()
    epos["order_id"] = epos["order_id"].str.strip()
    epos["order_date"] = parse_mixed_dates(epos["order_date"])
    epos["order_time"] = epos["order_time"].str.strip()
    epos["location_id"] = epos["location_id"].str.strip()

    normalised_names = epos["product_name"].map(_normalise_key)
    unmapped = normalised_names[~normalised_names.isin(product_lookup)]
    if not unmapped.empty:
        raise ValueError(f"Unmapped EPOS product names: {sorted(unmapped.unique().tolist())}")

    epos["product_id"] = normalised_names.map(lambda k: product_lookup[k][0])
    epos["quantity"] = pd.to_numeric(epos["quantity"], errors="raise").astype(int)
    epos["selling_price"] = parse_currency(epos["selling_price"])

    missing_price_mask = epos["selling_price"].isna()
    epos_missing_prices_imputed = int(missing_price_mask.sum())
    if epos_missing_prices_imputed > 0:
        epos.loc[missing_price_mask, "selling_price"] = normalised_names[missing_price_mask].map(
            lambda k: product_lookup[k][1]
        )

    before_dedup = len(epos)
    epos = epos.drop_duplicates(subset=["order_id", "product_id"], keep="first")
    epos_duplicates_removed = before_dedup - len(epos)

    orders_df = (
        epos[["order_id", "order_date", "order_time", "location_id"]]
        .drop_duplicates(subset=["order_id"], keep="first")
        .reset_index(drop=True)
    )
    order_items_df = epos[["order_id", "product_id", "quantity", "selling_price"]].reset_index(drop=True)

    # 3. Xero-style Accounting -> expenses
    exp_raw = pd.read_csv(raw / "xero_accounting.csv", dtype=str, keep_default_na=False)
    exp = exp_raw.copy()
    exp["expense_id"] = exp["expense_id"].str.strip()
    exp["expense_date"] = parse_mixed_dates(exp["expense_date"])
    exp["location_id"] = exp["location_id"].str.strip()
    exp["category"] = exp["category"].str.strip().str.title()
    exp["amount"] = parse_currency(exp["amount"])
    before_exp_dedup = len(exp)
    exp = exp.drop_duplicates(subset=["expense_id"], keep="first").reset_index(drop=True)
    expense_duplicates_removed = before_exp_dedup - len(exp)

    # 4. Inventory Stock -> inventory
    inv_raw = pd.read_csv(raw / "inventory_stock.csv", dtype=str, keep_default_na=False)
    inv = inv_raw.copy()
    inv["inventory_date"] = parse_mixed_dates(inv["inventory_date"])
    inv["location_id"] = inv["location_id"].str.strip()

    inv_norm = inv["product_name"].map(_normalise_key)
    unmapped_inv = inv_norm[~inv_norm.isin(product_lookup)]
    if not unmapped_inv.empty:
        raise ValueError(f"Unmapped inventory product names: {sorted(unmapped_inv.unique().tolist())}")
    inv["product_id"] = inv_norm.map(lambda k: product_lookup[k][0])
    inv["stock_level"] = pd.to_numeric(inv["stock_level"], errors="raise").astype(int)

    waste_numeric = pd.to_numeric(inv["waste_quantity"], errors="coerce")
    bad_waste_mask = waste_numeric.isna() | (waste_numeric < 0)
    inventory_waste_fixed = int(bad_waste_mask.sum())
    inv["waste_quantity"] = waste_numeric.fillna(0).clip(lower=0).astype(int)

    before_inv_dedup = len(inv)
    inv = inv.drop_duplicates(
        subset=["inventory_date", "location_id", "product_id"], keep="first"
    ).reset_index(drop=True)
    inventory_duplicates_removed = before_inv_dedup - len(inv)
    inventory_df = inv[["inventory_date", "location_id", "product_id", "stock_level", "waste_quantity"]]

    # 5. Staff Shifts -> staff
    staff_raw = pd.read_csv(raw / "staff_shifts.csv", dtype=str, keep_default_na=False)
    staff = staff_raw.copy()
    staff["shift_id"] = staff["shift_id"].str.strip()
    staff["employee_id"] = staff["employee_id"].str.strip()
    staff["shift_date"] = parse_mixed_dates(staff["shift_date"])
    staff["location_id"] = staff["location_id"].str.strip()
    staff["hours"] = pd.to_numeric(staff["hours"], errors="raise").astype(float)
    staff["labour_cost"] = parse_currency(staff["labour_cost"])
    staff = staff.drop_duplicates(subset=["shift_id"], keep="first").reset_index(drop=True)

    # 6. Load into DuckDB
    with get_connection(db_path, read_only=False) as conn:
        init_schema(conn, reset=True)
        conn.register("restaurants_df", restaurants_df)
        conn.register("products_df", products_df)
        conn.register("orders_df", orders_df)
        conn.register("order_items_df", order_items_df)
        conn.register("expenses_df", exp)
        conn.register("inventory_df", inventory_df)
        conn.register("staff_df", staff)
        conn.register("permissions_df", permissions_df)

        conn.execute("INSERT INTO restaurants SELECT location_id, name FROM restaurants_df")
        conn.execute(
            "INSERT INTO products SELECT product_id, name, category, selling_price, ingredient_cost FROM products_df"
        )
        conn.execute(
            "INSERT INTO orders SELECT order_id, order_date, CAST(order_time AS TIME), location_id FROM orders_df"
        )
        conn.execute(
            "INSERT INTO order_items SELECT order_id, product_id, quantity, selling_price FROM order_items_df"
        )
        conn.execute(
            "INSERT INTO expenses SELECT expense_id, expense_date, location_id, category, amount FROM expenses_df"
        )
        conn.execute(
            "INSERT INTO inventory SELECT inventory_date, location_id, product_id, stock_level, waste_quantity FROM inventory_df"
        )
        conn.execute(
            "INSERT INTO staff SELECT shift_id, employee_id, shift_date, location_id, hours, labour_cost FROM staff_df"
        )
        conn.execute(
            "INSERT INTO permissions SELECT user_id, role, authorised_locations FROM permissions_df"
        )

    return ETLReport(
        raw_epos_rows=raw_epos_rows,
        epos_duplicates_removed=epos_duplicates_removed,
        epos_missing_prices_imputed=epos_missing_prices_imputed,
        orders_loaded=len(orders_df),
        order_items_loaded=len(order_items_df),
        expenses_loaded=len(exp),
        expense_duplicates_removed=expense_duplicates_removed,
        inventory_loaded=len(inventory_df),
        inventory_duplicates_removed=inventory_duplicates_removed,
        inventory_waste_fixed=inventory_waste_fixed,
        staff_loaded=len(staff),
        restaurants_loaded=len(restaurants_df),
        products_loaded=len(products_df),
        permissions_loaded=len(permissions_df),
    )


if __name__ == "__main__":
    report = run_etl()
    print(report.model_dump_json(indent=2))
