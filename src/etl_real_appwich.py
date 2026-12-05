"""ETL pipeline for the untruncated 25-location Sandwich Analytics dataset (2012 Stores 0-9 cohort).

Explicitly documented Phase 0 inclusion & cleaning rules:
- Source: research/Sandwich Analytics Transactional, Socioeconomic, and Weather Data for 25 United States Based Quick Serve Sandwich Locations/
- Cohort: Full calendar year 2012 (2012-01-01 to 2012-12-31), Stores 0-9 (all 10 stores with
  93.2%-96.4% receipt-to-item coverage; Stores 10-24 excluded due to 0%-27% item export coverage).
- Excludes returned receipts (Return = True) and non-positive price coupon lines (Price <= 0 or Count <= 0).
- Deduplicates exact full-row duplicates in E3_Item_on_Receipt.csv before aggregating multiple lines
  per (order_id, product_id).
- Strips all employee names (Server_Name, Cashier_Name) — zero PII stored in DuckDB.
- Loads Monthly_Rent_Est per store across all 12 months of 2012 into expenses.
- Seeds 1 Director (dir_appwich) + 10 Store Manager RBAC profiles (mgr_store_00..mgr_store_09).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from pydantic import BaseModel

from src.database import get_connection, init_schema
from src.dataset_config import APPWICH_CONFIG

DEFAULT_RAW_DIR = Path(
    "research/Sandwich Analytics Transactional, Socioeconomic, and Weather Data for 25 United States Based Quick Serve Sandwich Locations"
)
DEFAULT_APPWICH_DB_PATH = APPWICH_CONFIG.db_path


class AppWichETLReport(BaseModel):
    cohort_raw_receipts: int
    returns_excluded: int
    cohort_raw_item_lines: int
    exact_item_duplicates_removed: int
    non_positive_price_lines_excluded: int
    restaurants_loaded: int
    products_loaded: int
    orders_loaded: int
    order_items_loaded: int
    expenses_loaded: int
    permissions_loaded: int


def run_appwich_etl(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    db_path: Path | str = DEFAULT_APPWICH_DB_PATH,
) -> AppWichETLReport:
    """Clean and load the 2012 Stores 0-9 real POS cohort into canonical DuckDB tables."""
    raw = Path(raw_dir).resolve()
    stores_csv = raw / "E8_Attributes.csv"
    menu_csv = raw / "E4_Menu_Items.csv"
    receipt_csv = raw / "E1_Receipts.csv"
    items_csv = raw / "E3_Item_on_Receipt.csv"

    for p in (stores_csv, menu_csv, receipt_csv, items_csv):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Sandwich Analytics CSV: {p}")

    with get_connection(db_path, read_only=False) as conn:
        init_schema(conn, reset=True)

        # 1. Restaurants (Stores 0-9)
        for loc_id, name in sorted(APPWICH_CONFIG.locations.items()):
            conn.execute("INSERT INTO restaurants VALUES (?, ?)", [loc_id, name])

        # 2. Stage 2012 Stores 0-9 receipts in a temp table for single-pass speed
        conn.execute(
            f"""
            CREATE TEMP TABLE raw_cohort_receipts AS
            SELECT
                TRIM(Receipt_ID) AS order_id,
                Store_Num,
                Date AS order_date,
                Start_Time AS order_time,
                Return AS is_return
            FROM read_csv_auto('{receipt_csv}')
            WHERE Date BETWEEN DATE '2012-01-01' AND DATE '2012-12-31'
              AND Store_Num BETWEEN 0 AND 9
            """
        )

        cohort_raw_receipts, returns_excluded = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN is_return THEN 1 ELSE 0 END) FROM raw_cohort_receipts"
        ).fetchone()

        conn.execute(
            """
            INSERT INTO orders
            SELECT DISTINCT
                order_id,
                order_date,
                order_time,
                'STORE_' || lpad(CAST(Store_Num AS VARCHAR), 2, '0') AS location_id
            FROM raw_cohort_receipts
            WHERE NOT is_return
            """
        )

        # 3. Stage matching 2012 Stores 0-9 item rows (single pass over E3_Item_on_Receipt.csv)
        conn.execute(
            f"""
            CREATE TEMP TABLE raw_cohort_items AS
            SELECT
                TRIM(i.Receipt_ID) AS order_id,
                i.Inv_Num,
                i.Price,
                i.Food_Cost,
                i.Count,
                i.Sales_Total,
                i.Cost_Total
            FROM read_csv_auto('{items_csv}') i
            INNER JOIN orders o ON TRIM(i.Receipt_ID) = o.order_id
            """
        )

        cohort_raw_items = int(conn.execute("SELECT COUNT(*) FROM raw_cohort_items").fetchone()[0])

        conn.execute("CREATE TEMP TABLE dedup_cohort_items AS SELECT DISTINCT * FROM raw_cohort_items")
        dedup_cnt = int(conn.execute("SELECT COUNT(*) FROM dedup_cohort_items").fetchone()[0])
        exact_dups_removed = cohort_raw_items - dedup_cnt

        neg_price_excluded = int(
            conn.execute("SELECT COUNT(*) FROM dedup_cohort_items WHERE Price <= 0 OR Count <= 0").fetchone()[0]
        )

        # 4. Products (median positive price & food_cost across valid cohort lines)
        conn.execute(
            f"""
            WITH item_stats AS (
                SELECT
                    Inv_Num,
                    ROUND(MEDIAN(Price), 4) AS selling_price,
                    ROUND(MEDIAN(GREATEST(COALESCE(Food_Cost, 0.0), 0.0)), 4) AS ingredient_cost
                FROM dedup_cohort_items
                WHERE Price > 0 AND Count > 0
                GROUP BY Inv_Num
            ),
            menu_dedup AS (
                SELECT
                    Inv_Num,
                    TRIM(COALESCE(Item_Description, 'Item ' || CAST(Inv_Num AS VARCHAR))) AS name,
                    TRIM(COALESCE(Cat_Description, 'Other')) AS category,
                    ROW_NUMBER() OVER (PARTITION BY Inv_Num ORDER BY Item_Description) AS rn
                FROM read_csv_auto('{menu_csv}')
            )
            INSERT INTO products
            SELECT
                'ITEM_' || CAST(s.Inv_Num AS VARCHAR) AS product_id,
                COALESCE(m.name, 'Item ' || CAST(s.Inv_Num AS VARCHAR)) AS name,
                COALESCE(m.category, 'Other') AS category,
                s.selling_price,
                s.ingredient_cost
            FROM item_stats s
            LEFT JOIN menu_dedup m ON s.Inv_Num = m.Inv_Num AND m.rn = 1
            """
        )

        # 5. Order Items (aggregate valid lines per order_id, product_id)
        conn.execute(
            """
            INSERT INTO order_items
            SELECT
                i.order_id,
                'ITEM_' || CAST(i.Inv_Num AS VARCHAR) AS product_id,
                CAST(SUM(i.Count) AS INTEGER) AS quantity,
                ROUND(SUM(i.Price * i.Count) / SUM(i.Count), 4) AS selling_price
            FROM dedup_cohort_items i
            WHERE i.Price > 0 AND i.Count > 0
            GROUP BY 1, 2
            """
        )

        # 6. Expenses (monthly rent from E8_Attributes.csv across 12 months of 2012)
        rent_rows = conn.execute(
            f"""
            SELECT
                'STORE_' || lpad(CAST(Store_Num AS VARCHAR), 2, '0') AS location_id,
                CAST(Monthly_Rent_Est AS DOUBLE) AS monthly_rent
            FROM read_csv_auto('{stores_csv}')
            WHERE Store_Num BETWEEN 0 AND 9
            ORDER BY Store_Num
            """
        ).fetchall()
        exp_seq = 1
        for loc_id, monthly_rent in rent_rows:
            for month_num in range(1, 13):
                conn.execute(
                    "INSERT INTO expenses VALUES (?, ?, ?, ?, ?)",
                    [f"RENT_{exp_seq:04d}", date(2012, month_num, 1), loc_id, "Rent", round(float(monthly_rent), 2)],
                )
                exp_seq += 1

        # 7. Permissions (1 Director + 10 Store Managers)
        all_stores = sorted(APPWICH_CONFIG.locations.keys())
        conn.execute("INSERT INTO permissions VALUES (?, ?, ?)", ["dir_appwich", "director", all_stores])
        for loc_id in all_stores:
            num = loc_id.split("_")[1]
            conn.execute("INSERT INTO permissions VALUES (?, ?, ?)", [f"mgr_store_{num}", "manager", [loc_id]])

        counts = {
            tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in ("restaurants", "products", "orders", "order_items", "expenses", "permissions")
        }

    return AppWichETLReport(
        cohort_raw_receipts=int(cohort_raw_receipts),
        returns_excluded=int(returns_excluded),
        cohort_raw_item_lines=cohort_raw_items,
        exact_item_duplicates_removed=exact_dups_removed,
        non_positive_price_lines_excluded=neg_price_excluded,
        restaurants_loaded=counts["restaurants"],
        products_loaded=counts["products"],
        orders_loaded=counts["orders"],
        order_items_loaded=counts["order_items"],
        expenses_loaded=counts["expenses"],
        permissions_loaded=counts["permissions"],
    )


if __name__ == "__main__":
    rep = run_appwich_etl()
    print(rep.model_dump_json(indent=2))
