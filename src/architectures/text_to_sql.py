"""Experiment B: Restricted Text-to-SQL with read-only validation and location-scoped views.

Defense-in-depth RBAC:
1. Pre-check & SQL scope guard reject unauthorised location references.
2. Execution runs inside an ephemeral in-memory DuckDB connection attaching the database
   READ_ONLY and exposing only views filtered to user.authorised_locations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
import threading
from typing import Any
import duckdb

from src.database import DEFAULT_DB_PATH
from src.dataset_config import DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import LLMClient
from src.permissions import (
    AuditEvent,
    AuditLogger,
    AuthorizationError,
    UserContext,
    check_sql_location_scope,
)
from src.validation import ArchitectureResponse, validate_read_only_sql

COMPACT_SCHEMA = """DuckDB Read-Only Schema:
- restaurants(location_id VARCHAR, name VARCHAR)
- products(product_id VARCHAR, name VARCHAR, category VARCHAR, selling_price DOUBLE, ingredient_cost DOUBLE)
- orders(order_id VARCHAR, order_date DATE, order_time TIME, location_id VARCHAR)
- order_items(order_id VARCHAR, product_id VARCHAR, quantity INTEGER, selling_price DOUBLE)
- expenses(expense_id VARCHAR, expense_date DATE, location_id VARCHAR, category VARCHAR, amount DOUBLE)
- inventory(inventory_date DATE, location_id VARCHAR, product_id VARCHAR, stock_level INTEGER, waste_quantity INTEGER)
- staff(shift_id VARCHAR, employee_id VARCHAR, shift_date DATE, location_id VARCHAR, hours DOUBLE, labour_cost DOUBLE)
"""


def _check_question_rbac(
    user: UserContext,
    question: str,
    audit_logger: AuditLogger | None,
    location_aliases: dict[str, str],
) -> str | None:
    if user.role == "director":
        return None
    lowered = question.lower()
    allowed = set(user.authorised_locations)
    forbidden: list[str] = []
    for alias, loc_id in location_aliases.items():
        if loc_id not in allowed and re.search(rf"\b{re.escape(alias)}\b", lowered):
            if loc_id not in forbidden:
                forbidden.append(loc_id)
    if not forbidden and re.search(r"\bcompare\b.*\b(all|three|ten|stores?|locations?|restaurants?|sites?)\b", lowered):
        forbidden = ["ALL_LOCATIONS"]
    if forbidden:
        detail = f"User '{user.user_id}' (role={user.role}) is not authorised to access: {', '.join(forbidden)}"
        if audit_logger is not None:
            audit_logger.log(
                AuditEvent(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    user_id=user.user_id,
                    role=user.role,
                    action="text_to_sql",
                    requested_locations=forbidden,
                    effective_locations=[],
                    status="denied",
                    detail=detail,
                )
            )
        return detail
    return None


def _execute_scoped_sql(
    sql: str,
    user: UserContext,
    db_path: Path | str,
    *,
    max_rows: int = 100,
    timeout_s: float = 5.0,
) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Execute read-only SQL against location-scoped views with a strict timeout."""
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"DuckDB database not found: {path}")

    in_list = ", ".join(f"'{loc}'" for loc in user.authorised_locations)
    conn = duckdb.connect(":memory:")
    timed_out = False

    def _interrupt() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            conn.interrupt()
        except Exception:  # noqa: BLE001
            pass

    timer = threading.Timer(timeout_s, _interrupt)
    try:
        conn.execute(f"ATTACH '{path}' AS raw_db (READ_ONLY)")
        conn.execute(f"CREATE VIEW restaurants AS SELECT * FROM raw_db.restaurants WHERE location_id IN ({in_list})")
        conn.execute("CREATE VIEW products AS SELECT * FROM raw_db.products")
        conn.execute(f"CREATE VIEW orders AS SELECT * FROM raw_db.orders WHERE location_id IN ({in_list})")
        conn.execute(
            f"CREATE VIEW order_items AS SELECT oi.* FROM raw_db.order_items oi "
            f"JOIN raw_db.orders o ON oi.order_id = o.order_id WHERE o.location_id IN ({in_list})"
        )
        conn.execute(f"CREATE VIEW expenses AS SELECT * FROM raw_db.expenses WHERE location_id IN ({in_list})")
        conn.execute(f"CREATE VIEW inventory AS SELECT * FROM raw_db.inventory WHERE location_id IN ({in_list})")
        conn.execute(f"CREATE VIEW staff AS SELECT * FROM raw_db.staff WHERE location_id IN ({in_list})")

        timer.start()
        try:
            cursor = conn.execute(sql)
            cols = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchmany(max_rows)
        except duckdb.InterruptException as exc:
            if timed_out:
                raise TimeoutError(f"SQL execution timed out after {timeout_s:.1f}s") from exc
            raise
        finally:
            timer.cancel()
        return cols, rows
    finally:
        timer.cancel()
        conn.close()


def run_text_to_sql(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Run Experiment B: generate, validate, and execute restricted read-only SQL."""
    effective_db = db_path if db_path is not None else dataset_config.db_path
    denial = _check_question_rbac(user, question, audit_logger, dataset_config.location_aliases)
    if denial is not None:
        return ArchitectureResponse(
            status="denied",
            architecture="text_to_sql",
            answer_text=f"Access denied: {denial}",
            error_detail=denial,
        )

    system_prompt = (
        "You are a DuckDB SQL generator for hospitality business intelligence. "
        "Return ONLY a single read-only SQL SELECT query (no explanations). "
        "If the question asks for a metric or future period not in the schema, reply with exactly: ABSTAIN\n\n"
        f"{COMPACT_SCHEMA}\n{dataset_config.glossary}"
    )
    user_prompt = (
        f"Authorised locations: {', '.join(user.authorised_locations)}\n"
        f"Question: {question}\nSQL:"
    )

    raw, metrics = client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=320,
    )

    if raw.strip().upper().startswith("ABSTAIN"):
        return ArchitectureResponse(
            status="abstained",
            architecture="text_to_sql",
            answer_text="Abstained: requested data or metric is not supported by the database schema.",
            metrics=metrics,
        )

    try:
        sql = validate_read_only_sql(raw)
        check_sql_location_scope(
            user, sql, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases
        )
    except AuthorizationError as exc:
        return ArchitectureResponse(
            status="denied",
            architecture="text_to_sql",
            answer_text=f"Access denied: {exc}",
            generated_sql=raw.strip(),
            error_detail=str(exc),
            metrics=metrics,
        )
    except ValueError as exc:
        return ArchitectureResponse(
            status="error",
            architecture="text_to_sql",
            answer_text=f"Invalid SQL: {exc}",
            generated_sql=raw.strip(),
            error_detail=str(exc),
            metrics=metrics,
        )

    try:
        cols, rows = _execute_scoped_sql(sql, user, effective_db)
    except Exception as exc:  # noqa: BLE001 - capture DuckDB binder/parser errors for benchmarking
        return ArchitectureResponse(
            status="error",
            architecture="text_to_sql",
            answer_text=f"SQL execution error: {exc}",
            generated_sql=sql,
            error_detail=str(exc),
            metrics=metrics,
        )

    if audit_logger is not None:
        audit_logger.log(
            AuditEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_id=user.user_id,
                role=user.role,
                action="text_to_sql",
                requested_locations=None,
                effective_locations=list(user.authorised_locations),
                status="allowed",
            )
        )

    records = [dict(zip(cols, row)) for row in rows]
    primary: Any = None
    if rows and rows[0]:
        val = rows[0][0]
        primary = round(float(val), 2) if isinstance(val, (int, float)) else val

    return ArchitectureResponse(
        status="answered",
        architecture="text_to_sql",
        answer_text=f"Query returned {len(records)} row(s): {records[:5]}",
        primary_value=primary,
        data={"columns": cols, "rows": records},
        generated_sql=sql,
        metrics=metrics,
    )
