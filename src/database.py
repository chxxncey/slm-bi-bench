"""DuckDB schema definition and connection management for slm-bi-bench.

Single owner of:
- Canonical DuckDB DDL for all 8 hospitality tables.
- Read-only connection factory for analytical tools and Text-to-SQL.
- Read-write connection factory restricted to ETL loading.
"""

from __future__ import annotations

from pathlib import Path
import duckdb

DEFAULT_DB_PATH = Path("data/processed/localops.duckdb")

SCHEMA_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS restaurants (
        location_id VARCHAR PRIMARY KEY,
        name VARCHAR NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id VARCHAR PRIMARY KEY,
        name VARCHAR NOT NULL,
        category VARCHAR NOT NULL,
        selling_price DOUBLE NOT NULL CHECK (selling_price > 0),
        ingredient_cost DOUBLE NOT NULL CHECK (ingredient_cost >= 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id VARCHAR PRIMARY KEY,
        order_date DATE NOT NULL,
        order_time TIME NOT NULL,
        location_id VARCHAR NOT NULL REFERENCES restaurants(location_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_id VARCHAR NOT NULL REFERENCES orders(order_id),
        product_id VARCHAR NOT NULL REFERENCES products(product_id),
        quantity INTEGER NOT NULL CHECK (quantity > 0),
        selling_price DOUBLE NOT NULL CHECK (selling_price > 0),
        PRIMARY KEY (order_id, product_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS expenses (
        expense_id VARCHAR PRIMARY KEY,
        expense_date DATE NOT NULL,
        location_id VARCHAR NOT NULL REFERENCES restaurants(location_id),
        category VARCHAR NOT NULL,
        amount DOUBLE NOT NULL CHECK (amount >= 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS inventory (
        inventory_date DATE NOT NULL,
        location_id VARCHAR NOT NULL REFERENCES restaurants(location_id),
        product_id VARCHAR NOT NULL REFERENCES products(product_id),
        stock_level INTEGER NOT NULL CHECK (stock_level >= 0),
        waste_quantity INTEGER NOT NULL CHECK (waste_quantity >= 0),
        PRIMARY KEY (inventory_date, location_id, product_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS staff (
        shift_id VARCHAR PRIMARY KEY,
        employee_id VARCHAR NOT NULL,
        shift_date DATE NOT NULL,
        location_id VARCHAR NOT NULL REFERENCES restaurants(location_id),
        hours DOUBLE NOT NULL CHECK (hours > 0),
        labour_cost DOUBLE NOT NULL CHECK (labour_cost >= 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS permissions (
        user_id VARCHAR PRIMARY KEY,
        role VARCHAR NOT NULL CHECK (role IN ('director', 'manager')),
        authorised_locations VARCHAR[] NOT NULL
    )
    """,
)

TABLE_NAMES: tuple[str, ...] = (
    "restaurants",
    "products",
    "orders",
    "order_items",
    "expenses",
    "inventory",
    "staff",
    "permissions",
)


def get_connection(
    db_path: Path | str = DEFAULT_DB_PATH,
    *,
    read_only: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection. Defaults to read_only=True for safe querying."""
    path = Path(db_path)
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {path}")
    return duckdb.connect(str(path), read_only=read_only)


def init_schema(conn: duckdb.DuckDBPyConnection, *, reset: bool = False) -> None:
    """Create all slm-bi-bench tables. If reset=True, drop existing tables first."""
    if reset:
        for table in reversed(TABLE_NAMES):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
    for ddl in SCHEMA_DDL:
        conn.execute(ddl)


def get_table_counts(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return row counts for every canonical table."""
    with get_connection(db_path, read_only=True) as conn:
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in TABLE_NAMES
        }
