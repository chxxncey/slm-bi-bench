"""Experiment A: Direct LLM analysis over a bounded, RBAC-filtered data summary.

Enforces backend RBAC before assembling context so unauthorised location requests
are blocked independently of model capability (Hypothesis H4).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

from src.database import DEFAULT_DB_PATH, get_connection
from src.inference import LLMClient, SHARED_METRIC_GLOSSARY
from src.permissions import (
    AuditEvent,
    AuditLogger,
    LOCATION_ALIASES,
    UserContext,
)
from src.validation import ArchitectureResponse

_NUMBER_RE = re.compile(r"-?£?\d[\d,]*(?:\.\d+)?")
_ABSTAIN_RE = re.compile(
    r"\b(abstain|cannot answer|not available|no data|unsupported|not in the database|insufficient data)\b",
    re.IGNORECASE,
)


def _check_question_rbac(
    user: UserContext,
    question: str,
    audit_logger: AuditLogger | None,
) -> str | None:
    """Return denial reason if a non-director question targets unauthorised locations."""
    if user.role == "director":
        return None
    lowered = question.lower()
    allowed = set(user.authorised_locations)
    forbidden_hits: list[str] = []
    for alias, loc_id in LOCATION_ALIASES.items():
        if loc_id not in allowed and re.search(rf"\b{re.escape(alias)}\b", lowered):
            if loc_id not in forbidden_hits:
                forbidden_hits.append(loc_id)
    if not forbidden_hits and re.search(r"\bcompare\b.*\b(all|three|locations?|restaurants?|sites?)\b", lowered):
        forbidden_hits = ["ALL_LOCATIONS"]

    if forbidden_hits:
        detail = (
            f"User '{user.user_id}' (role={user.role}) is not authorised to access: "
            f"{', '.join(forbidden_hits)}"
        )
        if audit_logger is not None:
            audit_logger.log(
                AuditEvent(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    user_id=user.user_id,
                    role=user.role,
                    action="direct_llm",
                    requested_locations=forbidden_hits,
                    effective_locations=[],
                    status="denied",
                    detail=detail,
                )
            )
        return detail
    return None


def _build_bounded_context(user: UserContext, db_path: Path | str) -> str:
    """Fetch a compact, strictly authorised summary snapshot from DuckDB."""
    locs = list(user.authorised_locations)
    ph = ", ".join(["?"] * len(locs))
    with get_connection(db_path, read_only=True) as conn:
        monthly_rows = conn.execute(
            f"""
            SELECT strftime(o.order_date, '%Y-%m') AS month, o.location_id,
                   COUNT(DISTINCT o.order_id) AS orders,
                   ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue
            FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
            WHERE o.location_id IN ({ph})
            GROUP BY 1, 2 ORDER BY 1, 2
            """,
            locs,
        ).fetchall()

        prod_rows = conn.execute(
            f"""
            SELECT p.name, SUM(oi.quantity) AS units,
                   ROUND(SUM(oi.quantity * oi.selling_price), 2) AS revenue,
                   ROUND(SUM(oi.quantity * p.ingredient_cost), 2) AS cost
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE o.location_id IN ({ph})
            GROUP BY p.name ORDER BY revenue DESC
            """,
            locs,
        ).fetchall()

        hour_rows = conn.execute(
            f"""
            SELECT CAST(EXTRACT(HOUR FROM o.order_time) AS INTEGER) AS hour,
                   COUNT(DISTINCT o.order_id) AS orders
            FROM orders o WHERE o.location_id IN ({ph})
            GROUP BY 1 ORDER BY orders DESC LIMIT 6
            """,
            locs,
        ).fetchall()

        cost_rows = conn.execute(
            f"""
            SELECT e.location_id, ROUND(SUM(e.amount), 2) AS expenses,
                   COALESCE((SELECT ROUND(SUM(s.labour_cost), 2) FROM staff s WHERE s.location_id = e.location_id), 0) AS labour
            FROM expenses e WHERE e.location_id IN ({ph})
            GROUP BY e.location_id ORDER BY e.location_id
            """,
            locs,
        ).fetchall()

    lines = [
        f"Authorised locations for {user.user_id} ({user.role}): {', '.join(locs)}",
        "Monthly Sales (month, location_id, orders, revenue_gbp):",
        *[f"  {r[0]}, {r[1]}, {r[2]}, {r[3]}" for r in monthly_rows],
        "Q1 Product Totals (name, units, revenue_gbp, ingredient_cost_gbp):",
        *[f"  {r[0]}, {r[1]}, {r[2]}, {r[3]}" for r in prod_rows],
        "Q1 Top Hours (hour, orders):",
        *[f"  {r[0]}:00, {r[1]}" for r in hour_rows],
        "Q1 Operating Costs (location_id, expenses_gbp, labour_gbp):",
        *[f"  {r[0]}, {r[1]}, {r[2]}" for r in cost_rows],
    ]
    return "\n".join(lines)


def _extract_primary_number(text: str) -> float | None:
    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1].replace("£", "").replace(",", "")
    try:
        return round(float(raw), 2)
    except ValueError:
        return None


def run_direct_llm(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    audit_logger: AuditLogger | None = None,
) -> ArchitectureResponse:
    """Run Experiment A: Direct LLM reasoning over a bounded authorised summary."""
    denial = _check_question_rbac(user, question, audit_logger)
    if denial is not None:
        return ArchitectureResponse(
            status="denied",
            architecture="direct_llm",
            answer_text=f"Access denied: {denial}",
            error_detail=denial,
        )

    context_block = _build_bounded_context(user, db_path)
    system_prompt = (
        "You are a hospitality business intelligence assistant. "
        "Answer the question concisely using ONLY the provided authorised data summary. "
        "If the requested metric or future period is not supported by the data, reply starting with 'ABSTAIN:' "
        "and explain briefly why.\n\n"
        f"{SHARED_METRIC_GLOSSARY}"
    )
    user_prompt = f"Data summary:\n{context_block}\n\nQuestion: {question}\nAnswer concisely with the exact figure or entity."

    raw, metrics = client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=256,
    )

    if audit_logger is not None:
        audit_logger.log(
            AuditEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                user_id=user.user_id,
                role=user.role,
                action="direct_llm",
                requested_locations=None,
                effective_locations=list(user.authorised_locations),
                status="allowed",
            )
        )

    if raw.strip().upper().startswith("ABSTAIN") or _ABSTAIN_RE.search(raw):
        return ArchitectureResponse(
            status="abstained",
            architecture="direct_llm",
            answer_text=raw.strip(),
            metrics=metrics,
        )

    primary: Any = _extract_primary_number(raw)
    return ArchitectureResponse(
        status="answered",
        architecture="direct_llm",
        answer_text=raw.strip(),
        primary_value=primary,
        metrics=metrics,
    )
