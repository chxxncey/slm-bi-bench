"""Non-LLM deterministic rule-based baseline router (Phase 2 baseline).

Tests whether simple regex/keyword rules + deterministic date/location extraction
can match or beat SLM tool-augmented architectures on formal vs. colloquial queries.
"""

from __future__ import annotations

import calendar
from datetime import date
from pathlib import Path
import re
import time
from typing import Any

from src.dataset_config import DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import InferenceMetrics
from src.permissions import AuditLogger, AuthorizationError, UserContext
from src.tools import (
    compare_locations,
    get_peak_hours,
    get_product_margins,
    get_revenue,
    get_top_products,
)
from src.validation import ArchitectureResponse

_MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONTH_YEAR_RE = re.compile(
    r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)\s+(\d{4})\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\bq([1-4])\s+(\d{4})\b", re.IGNORECASE)
_TOP_N_RE = re.compile(r"\b(?:top|which|best|single|number one|#1)\s*(\d+)?\b", re.IGNORECASE)
_UNSUPPORTED_RE = re.compile(
    r"\b(nps|net promoter|weather|rain|competitor|subway|forecast|2027|2015|ubereats|doordash|driver rating|table turnover|allergen|wi-?fi|instagram|follower|no-?show|payroll|hours worked|inventory waste)\b",
    re.IGNORECASE,
)


def _extract_dates(question: str, cfg: DatasetConfig) -> tuple[date | None, date | None]:
    isos = _ISO_DATE_RE.findall(question)
    if len(isos) >= 2:
        return date.fromisoformat(isos[0]), date.fromisoformat(isos[1])

    q_match = _QUARTER_RE.search(question)
    if q_match:
        q_num = int(q_match.group(1))
        yr = int(q_match.group(2))
        sm = (q_num - 1) * 3 + 1
        em = sm + 2
        ed = calendar.monthrange(yr, em)[1]
        return date(yr, sm, 1), date(yr, em, ed)

    m_match = _MONTH_YEAR_RE.search(question)
    if m_match:
        m_num = _MONTH_MAP[m_match.group(1).lower()]
        yr = int(m_match.group(2))
        ed = calendar.monthrange(yr, m_num)[1]
        return date(yr, m_num, 1), date(yr, m_num, ed)

    if "all 90 days" in question.lower():
        return cfg.start_date, cfg.end_date
    return None, None


def _extract_locations(question: str, cfg: DatasetConfig) -> list[str]:
    lowered = question.lower()
    found: list[str] = []
    # Sort aliases longest-first so 'power city freestand' matches before shorter tokens
    for alias in sorted(cfg.location_aliases.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            loc_id = cfg.location_aliases[alias]
            if loc_id not in found:
                found.append(loc_id)
    return found


def run_rule_based(
    question: str,
    user: UserContext,
    client: Any = None,  # Unused — non-LLM baseline
    *,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Deterministic regex/keyword router (zero LLM calls)."""
    t0 = time.perf_counter()
    effective_db = db_path if db_path is not None else dataset_config.db_path
    lowered = question.lower()
    sym = dataset_config.currency_symbol

    if _UNSUPPORTED_RE.search(lowered):
        return ArchitectureResponse(
            status="abstained",
            architecture="rule_based",
            answer_text="Abstained: unsupported metric or period detected by rule-based filter.",
            metrics=InferenceMetrics(model="rule_based", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
        )

    sd, ed = _extract_dates(question, dataset_config)
    locs = _extract_locations(question, dataset_config)

    # Strict tool keyword classification (formal terms only — exposes brittleness on colloquial slang)
    tool_name: str | None = None
    if "compare" in lowered or "led in revenue" in lowered:
        tool_name = "compare_locations"
    elif "margin" in lowered or "gross profit" in lowered or "gross-profit" in lowered:
        tool_name = "get_product_margins"
    elif "peak hour" in lowered or "busiest hour" in lowered or "peak demand hour" in lowered:
        tool_name = "get_peak_hours"
    elif any(k in lowered for k in ("top ", "best-selling", "highest revenue", "most units", "top-earning", "number one product", "number one item")):
        tool_name = "get_top_products"
    elif any(k in lowered for k in ("revenue", "total sales", "average order value")):
        tool_name = "get_revenue"

    if tool_name is None or sd is None or ed is None:
        return ArchitectureResponse(
            status="abstained",
            architecture="rule_based",
            answer_text="Rule-based router could not match a supported tool or explicit date range.",
            metrics=InferenceMetrics(model="rule_based", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
        )

    if ed < dataset_config.start_date or sd > dataset_config.end_date:
        return ArchitectureResponse(
            status="abstained",
            architecture="rule_based",
            answer_text="Abstained: date range outside dataset bounds.",
            metrics=InferenceMetrics(model="rule_based", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
        )

    # Extract top-N limit
    limit = 5 if tool_name in ("get_top_products", "get_product_margins") else 3
    if any(k in lowered for k in ("single ", "number one", "#1", "which product ", "what product ", "which menu item ")):
        limit = 1
    else:
        m_num = re.search(r"\b(?:top|which|list the top|rank the top|show the top|identify the top)\s+(\d+)\b", lowered)
        if m_num:
            limit = int(m_num.group(1))

    loc_id = locs[0] if len(locs) == 1 else None
    try:
        if tool_name == "get_revenue":
            res = get_revenue(user, sd, ed, location_id=loc_id, db_path=effective_db, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases)
            used_args = {"start_date": sd.isoformat(), "end_date": ed.isoformat(), **({"location_id": loc_id} if loc_id else {})}
            primary, data, text = res.total_revenue, res.model_dump(mode="json"), f"Revenue: {sym}{res.total_revenue:,.2f}"
        elif tool_name == "get_top_products":
            metric = "quantity" if any(k in lowered for k in ("quantity", "units", "volume")) else "revenue"
            res = get_top_products(user, sd, ed, limit=limit, metric=metric, location_id=loc_id, db_path=effective_db, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases)
            used_args = {"start_date": sd.isoformat(), "end_date": ed.isoformat(), "limit": limit, "metric": metric, **({"location_id": loc_id} if loc_id else {})}
            primary = res.items[0].name if res.items else None
            data, text = res.model_dump(mode="json"), f"Top product: {primary}"
        elif tool_name == "get_product_margins":
            sort_by = "gross_profit" if "gross profit" in lowered or "gross-profit" in lowered else "margin_pct"
            res = get_product_margins(user, sd, ed, limit=limit, sort_by=sort_by, location_id=loc_id, db_path=effective_db, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases)
            used_args = {"start_date": sd.isoformat(), "end_date": ed.isoformat(), "limit": limit, "sort_by": sort_by, **({"location_id": loc_id} if loc_id else {})}
            primary = getattr(res.items[0], sort_by) if res.items else None
            data, text = res.model_dump(mode="json"), f"Top margin ({sort_by}): {primary}"
        elif tool_name == "get_peak_hours":
            res = get_peak_hours(user, sd, ed, limit=limit, location_id=loc_id, db_path=effective_db, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases)
            used_args = {"start_date": sd.isoformat(), "end_date": ed.isoformat(), "limit": limit, **({"location_id": loc_id} if loc_id else {})}
            primary = res.hours[0].hour if res.hours else None
            data, text = res.model_dump(mode="json"), f"Peak hour: {primary}:00"
        else:
            comp_locs = locs if len(locs) >= 2 else None
            res = compare_locations(user, sd, ed, locations=comp_locs, db_path=effective_db, audit_logger=audit_logger, location_aliases=dataset_config.location_aliases)
            used_args = {"start_date": sd.isoformat(), "end_date": ed.isoformat(), **({"locations": comp_locs} if comp_locs else {})}
            primary = res.locations[0].location_id if res.locations else None
            data, text = res.model_dump(mode="json"), f"Top location: {primary}"
    except AuthorizationError as exc:
        return ArchitectureResponse(
            status="denied",
            architecture="rule_based",
            answer_text=f"Access denied: {exc}",
            selected_tool=tool_name,
            error_detail=str(exc),
            metrics=InferenceMetrics(model="rule_based", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
        )

    return ArchitectureResponse(
        status="answered",
        architecture="rule_based",
        answer_text=text,
        primary_value=primary,
        data=data,
        selected_tool=tool_name,
        tool_args=used_args,
        metrics=InferenceMetrics(model="rule_based", latency_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
    )
