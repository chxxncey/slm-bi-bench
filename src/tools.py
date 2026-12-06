"""Five deterministic, read-only analytical tools for slm-bi-bench.

Every tool enforces backend RBAC via src.permissions.resolve_authorised_locations
before executing parameterised SQL against a read-only DuckDB connection.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from src.database import DEFAULT_DB_PATH, get_connection
from src.permissions import AuditLogger, UserContext, resolve_authorised_locations


class RevenueResult(BaseModel):
    start_date: date
    end_date: date
    locations: list[str]
    total_revenue: float
    order_count: int
    avg_order_value: float


class ProductPerformance(BaseModel):
    product_id: str
    name: str
    category: str
    units_sold: int
    revenue: float


class TopProductsResult(BaseModel):
    start_date: date
    end_date: date
    locations: list[str]
    metric: Literal["revenue", "quantity"]
    items: list[ProductPerformance]


class ProductMargin(BaseModel):
    product_id: str
    name: str
    category: str
    units_sold: int
    revenue: float
    ingredient_cost: float
    gross_profit: float
    margin_pct: float


class ProductMarginsResult(BaseModel):
    start_date: date
    end_date: date
    locations: list[str]
    sort_by: Literal["margin_pct", "gross_profit"]
    items: list[ProductMargin]


class HourMetric(BaseModel):
    hour: int = Field(ge=0, le=23)
    order_count: int
    revenue: float


class PeakHoursResult(BaseModel):
    start_date: date
    end_date: date
    locations: list[str]
    hours: list[HourMetric]


class LocationMetric(BaseModel):
    location_id: str
    name: str
    order_count: int
    revenue: float
    expenses: float
    labour_cost: float
    net_operating_profit: float


class LocationComparisonResult(BaseModel):
    start_date: date
    end_date: date
    locations: list[LocationMetric]


def _validate_date_range(start_date: date, end_date: date) -> None:
    if start_date > end_date:
        raise ValueError(f"start_date ({start_date}) must be <= end_date ({end_date})")


def _in_placeholders(count: int) -> str:
    return ", ".join(["?"] * count)


def get_revenue(
    user: UserContext,
    start_date: date,
    end_date: date,
    location_id: str | None = None,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> RevenueResult:
    """Calculate total revenue, order count, and average order value for a period."""
    _validate_date_range(start_date, end_date)
    requested = [location_id] if location_id is not None else None
    locs = resolve_authorised_locations(
        user, requested, action="get_revenue", audit_logger=audit_logger, location_aliases=location_aliases
    )
    ph = _in_placeholders(len(locs))
    sql = f"""
        SELECT
            COALESCE(ROUND(SUM(oi.quantity * oi.selling_price), 2), 0.0) AS total_revenue,
            COUNT(DISTINCT o.order_id) AS order_count
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.order_date BETWEEN ? AND ?
          AND o.location_id IN ({ph})
    """
    with get_connection(db_path, read_only=True) as conn:
        total_rev, order_count = conn.execute(sql, [start_date, end_date, *locs]).fetchone()

    total_rev = round(float(total_rev), 2)
    order_count = int(order_count)
    aov = round(total_rev / order_count, 2) if order_count > 0 else 0.0
    return RevenueResult(
        start_date=start_date,
        end_date=end_date,
        locations=locs,
        total_revenue=total_rev,
        order_count=order_count,
        avg_order_value=aov,
    )


def get_top_products(
    user: UserContext,
    start_date: date,
    end_date: date,
    limit: int = 5,
    metric: Literal["revenue", "quantity"] = "revenue",
    location_id: str | None = None,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> TopProductsResult:
    """Identify best-selling menu items ranked by revenue or units sold."""
    _validate_date_range(start_date, end_date)
    if limit < 1 or limit > 50:
        raise ValueError("limit must be between 1 and 50")
    requested = [location_id] if location_id is not None else None
    locs = resolve_authorised_locations(
        user, requested, action="get_top_products", audit_logger=audit_logger, location_aliases=location_aliases
    )
    ph = _in_placeholders(len(locs))
    order_col = "revenue DESC, units_sold DESC" if metric == "revenue" else "units_sold DESC, revenue DESC"
    sql = f"""
        SELECT
            p.product_id,
            p.name,
            p.category,
            CAST(SUM(oi.quantity) AS INTEGER) AS units_sold,
            ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.product_id = p.product_id
        WHERE o.order_date BETWEEN ? AND ?
          AND o.location_id IN ({ph})
        GROUP BY p.product_id, p.name, p.category
        ORDER BY {order_col}, p.product_id ASC
        LIMIT ?
    """
    with get_connection(db_path, read_only=True) as conn:
        rows = conn.execute(sql, [start_date, end_date, *locs, limit]).fetchall()

    items = [
        ProductPerformance(
            product_id=str(r[0]),
            name=str(r[1]),
            category=str(r[2]),
            units_sold=int(r[3]),
            revenue=round(float(r[4]), 2),
        )
        for r in rows
    ]
    return TopProductsResult(
        start_date=start_date,
        end_date=end_date,
        locations=locs,
        metric=metric,
        items=items,
    )


def get_product_margins(
    user: UserContext,
    start_date: date,
    end_date: date,
    limit: int = 12,
    sort_by: Literal["margin_pct", "gross_profit"] = "margin_pct",
    location_id: str | None = None,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> ProductMarginsResult:
    """Calculate ingredient-cost gross profit and margin percentage per menu item."""
    _validate_date_range(start_date, end_date)
    if limit < 1 or limit > 50:
        raise ValueError("limit must be between 1 and 50")
    requested = [location_id] if location_id is not None else None
    locs = resolve_authorised_locations(
        user, requested, action="get_product_margins", audit_logger=audit_logger, location_aliases=location_aliases
    )
    ph = _in_placeholders(len(locs))
    order_col = "margin_pct DESC, gross_profit DESC" if sort_by == "margin_pct" else "gross_profit DESC, margin_pct DESC"
    sql = f"""
        SELECT
            p.product_id,
            p.name,
            p.category,
            CAST(SUM(oi.quantity) AS INTEGER) AS units_sold,
            ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue,
            ROUND(SUM(oi.quantity * p.ingredient_cost), 2) AS ingredient_cost,
            ROUND(SUM(oi.quantity * (oi.selling_price - p.ingredient_cost)), 2) AS gross_profit,
            ROUND(
                100.0 * SUM(oi.quantity * (oi.selling_price - p.ingredient_cost))
                / NULLIF(SUM(oi.quantity * oi.selling_price), 0),
                2
            ) AS margin_pct
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.product_id = p.product_id
        WHERE o.order_date BETWEEN ? AND ?
          AND o.location_id IN ({ph})
        GROUP BY p.product_id, p.name, p.category
        ORDER BY {order_col}, p.product_id ASC
        LIMIT ?
    """
    with get_connection(db_path, read_only=True) as conn:
        rows = conn.execute(sql, [start_date, end_date, *locs, limit]).fetchall()

    items = [
        ProductMargin(
            product_id=str(r[0]),
            name=str(r[1]),
            category=str(r[2]),
            units_sold=int(r[3]),
            revenue=round(float(r[4]), 2),
            ingredient_cost=round(float(r[5]), 2),
            gross_profit=round(float(r[6]), 2),
            margin_pct=round(float(r[7]), 2),
        )
        for r in rows
    ]
    return ProductMarginsResult(
        start_date=start_date,
        end_date=end_date,
        locations=locs,
        sort_by=sort_by,
        items=items,
    )


def get_peak_hours(
    user: UserContext,
    start_date: date,
    end_date: date,
    limit: int = 3,
    location_id: str | None = None,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> PeakHoursResult:
    """Identify the busiest hours of the day ranked by order count."""
    _validate_date_range(start_date, end_date)
    if limit < 1 or limit > 24:
        raise ValueError("limit must be between 1 and 24")
    requested = [location_id] if location_id is not None else None
    locs = resolve_authorised_locations(
        user, requested, action="get_peak_hours", audit_logger=audit_logger, location_aliases=location_aliases
    )
    ph = _in_placeholders(len(locs))
    sql = f"""
        SELECT
            CAST(EXTRACT(HOUR FROM o.order_time) AS INTEGER) AS hour,
            COUNT(DISTINCT o.order_id) AS order_count,
            ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue
        FROM orders o
        JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.order_date BETWEEN ? AND ?
          AND o.location_id IN ({ph})
        GROUP BY hour
        ORDER BY order_count DESC, revenue DESC, hour ASC
        LIMIT ?
    """
    with get_connection(db_path, read_only=True) as conn:
        rows = conn.execute(sql, [start_date, end_date, *locs, limit]).fetchall()

    hours = [
        HourMetric(hour=int(r[0]), order_count=int(r[1]), revenue=round(float(r[2]), 2))
        for r in rows
    ]
    return PeakHoursResult(
        start_date=start_date,
        end_date=end_date,
        locations=locs,
        hours=hours,
    )


def compare_locations(
    user: UserContext,
    start_date: date,
    end_date: date,
    locations: list[str] | None = None,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
    location_aliases: dict[str, str] | None = None,
) -> LocationComparisonResult:
    """Compare revenue, orders, expenses, labour cost, and operating profit across authorised locations."""
    _validate_date_range(start_date, end_date)
    locs = resolve_authorised_locations(
        user,
        locations,
        action="compare_locations",
        min_locations=2,
        audit_logger=audit_logger,
        location_aliases=location_aliases,
    )
    ph = _in_placeholders(len(locs))
    sql = f"""
        WITH rev AS (
            SELECT
                o.location_id,
                COUNT(DISTINCT o.order_id) AS order_count,
                ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.order_date BETWEEN ? AND ?
              AND o.location_id IN ({ph})
            GROUP BY o.location_id
        ),
        exp AS (
            SELECT
                location_id,
                ROUND(SUM(amount), 2) AS expenses
            FROM expenses
            WHERE expense_date BETWEEN ? AND ?
              AND location_id IN ({ph})
            GROUP BY location_id
        ),
        lab AS (
            SELECT
                location_id,
                ROUND(SUM(labour_cost), 2) AS labour_cost
            FROM staff
            WHERE shift_date BETWEEN ? AND ?
              AND location_id IN ({ph})
            GROUP BY location_id
        )
        SELECT
            r.location_id,
            r.name,
            COALESCE(rev.order_count, 0) AS order_count,
            COALESCE(rev.revenue, 0.0) AS revenue,
            COALESCE(exp.expenses, 0.0) AS expenses,
            COALESCE(lab.labour_cost, 0.0) AS labour_cost
        FROM restaurants r
        LEFT JOIN rev ON r.location_id = rev.location_id
        LEFT JOIN exp ON r.location_id = exp.location_id
        LEFT JOIN lab ON r.location_id = lab.location_id
        WHERE r.location_id IN ({ph})
        ORDER BY revenue DESC, r.location_id ASC
    """
    params = [
        start_date, end_date, *locs,
        start_date, end_date, *locs,
        start_date, end_date, *locs,
        *locs,
    ]
    with get_connection(db_path, read_only=True) as conn:
        rows = conn.execute(sql, params).fetchall()

    metrics = []
    for r in rows:
        rev = round(float(r[3]), 2)
        exp_amt = round(float(r[4]), 2)
        lab_amt = round(float(r[5]), 2)
        metrics.append(
            LocationMetric(
                location_id=str(r[0]),
                name=str(r[1]),
                order_count=int(r[2]),
                revenue=rev,
                expenses=exp_amt,
                labour_cost=lab_amt,
                net_operating_profit=round(rev - exp_amt - lab_amt, 2),
            )
        )
    return LocationComparisonResult(
        start_date=start_date,
        end_date=end_date,
        locations=metrics,
    )
