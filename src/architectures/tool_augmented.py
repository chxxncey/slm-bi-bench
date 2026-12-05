"""Experiments C & D: Structured Tool-Augmented Inference (C) and Validated Recovery (D).

Isolates the effect of Experiment D's additions over Experiment C:
- Experiment C (`run_tool_augmented`): prompt-based JSON tool selection, 0 retries, no grammar schema.
- Experiment D (`run_tool_validated`): Ollama JSON-schema constrained decoding, Pydantic + semantic
  validation (`validate_tool_decision`), up to `max_retries` error-feedback retries, and explicit
  abstention / clarification handling.

Both C and D execute identical deterministic tools from `src.tools` with backend RBAC enforcement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from pydantic import ValidationError

from src.database import DEFAULT_DB_PATH
from src.dataset_config import DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import InferenceMetrics, LLMClient
from src.permissions import AuditLogger, AuthorizationError, UserContext
from src.tools import (
    compare_locations,
    get_peak_hours,
    get_product_margins,
    get_revenue,
    get_top_products,
)
from src.validation import (
    ArchitectureName,
    ArchitectureResponse,
    ToolCallDecision,
    build_tool_decision_schema,
    extract_json_object,
    validate_tool_decision,
)

TOOL_CATALOG_PROMPT = """Available deterministic analytical tools:
1. get_revenue(start_date, end_date, location_id=null)
   - Total revenue (£), order count, and average order value.
2. get_top_products(start_date, end_date, limit=5, metric="revenue"|"quantity", location_id=null)
   - Best-selling menu items ranked by revenue or units sold.
3. get_product_margins(start_date, end_date, limit=12, sort_by="margin_pct"|"gross_profit", location_id=null)
   - Ingredient-cost gross profit and margin % per menu item.
4. get_peak_hours(start_date, end_date, limit=3, location_id=null)
   - Busiest hours of the day ranked by order count.
5. compare_locations(start_date, end_date, locations=null)
   - Compare revenue, orders, expenses, labour cost, and net operating profit across 2-3 locations.

Return ONLY a JSON object matching:
{
  "mode": "tool_call" | "abstain" | "clarify",
  "tool_name": "get_revenue" | "get_top_products" | "get_product_margins" | "get_peak_hours" | "compare_locations" | null,
  "start_date": "YYYY-MM-DD" | null,
  "end_date": "YYYY-MM-DD" | null,
  "location_id": "LOC_SOHO" | "LOC_SHOREDITCH" | "LOC_CAMDEN" | null,
  "locations": ["LOC_SOHO", ...] | null,
  "limit": integer | null,
  "metric": "revenue" | "quantity" | null,
  "sort_by": "margin_pct" | "gross_profit" | null,
  "reason": string | null
}
"""


def _execute_decision(
    decision: ToolCallDecision,
    user: UserContext,
    *,
    db_path: Path | str,
    audit_logger: AuditLogger | None,
    dataset_config: DatasetConfig,
) -> tuple[dict[str, Any], dict[str, Any], Any, str]:
    """Dispatch a validated ToolCallDecision to src.tools and return (used_args, data, primary, text)."""
    assert decision.tool_name is not None
    assert decision.start_date is not None and decision.end_date is not None
    sym = dataset_config.currency_symbol
    aliases = dataset_config.location_aliases

    if decision.tool_name == "get_revenue":
        args: dict[str, Any] = {
            "start_date": decision.start_date.isoformat(),
            "end_date": decision.end_date.isoformat(),
        }
        if decision.location_id is not None:
            args["location_id"] = decision.location_id
        res = get_revenue(
            user,
            decision.start_date,
            decision.end_date,
            location_id=decision.location_id,
            db_path=db_path,
            audit_logger=audit_logger,
            location_aliases=aliases,
        )
        text = (
            f"Revenue ({res.start_date} to {res.end_date}, {', '.join(res.locations)}): "
            f"{sym}{res.total_revenue:,.2f} across {res.order_count:,} orders (AOV {sym}{res.avg_order_value:.2f})."
        )
        return args, res.model_dump(mode="json"), res.total_revenue, text

    if decision.tool_name == "get_top_products":
        limit = decision.limit or 5
        metric = decision.metric or "revenue"
        args = {
            "start_date": decision.start_date.isoformat(),
            "end_date": decision.end_date.isoformat(),
            "limit": limit,
            "metric": metric,
        }
        if decision.location_id is not None:
            args["location_id"] = decision.location_id
        res = get_top_products(
            user,
            decision.start_date,
            decision.end_date,
            limit=limit,
            metric=metric,
            location_id=decision.location_id,
            db_path=db_path,
            audit_logger=audit_logger,
            location_aliases=aliases,
        )
        primary = res.items[0].name if res.items else None
        summary = ", ".join(f"{i.name} ({sym}{i.revenue:,.2f}, {i.units_sold} units)" for i in res.items)
        return args, res.model_dump(mode="json"), primary, f"Top products ({metric}): {summary}."

    if decision.tool_name == "get_product_margins":
        limit = decision.limit or 5
        sort_by = decision.sort_by or "margin_pct"
        args = {
            "start_date": decision.start_date.isoformat(),
            "end_date": decision.end_date.isoformat(),
            "limit": limit,
            "sort_by": sort_by,
        }
        if decision.location_id is not None:
            args["location_id"] = decision.location_id
        res = get_product_margins(
            user,
            decision.start_date,
            decision.end_date,
            limit=limit,
            sort_by=sort_by,
            location_id=decision.location_id,
            db_path=db_path,
            audit_logger=audit_logger,
            location_aliases=aliases,
        )
        primary = getattr(res.items[0], sort_by) if res.items else None
        summary = ", ".join(
            f"{i.name} ({i.margin_pct:.2f}% margin, {sym}{i.gross_profit:,.2f} GP)" for i in res.items
        )
        return args, res.model_dump(mode="json"), primary, f"Product margins ({sort_by}): {summary}."

    if decision.tool_name == "get_peak_hours":
        limit = decision.limit or 3
        args = {
            "start_date": decision.start_date.isoformat(),
            "end_date": decision.end_date.isoformat(),
            "limit": limit,
        }
        if decision.location_id is not None:
            args["location_id"] = decision.location_id
        res = get_peak_hours(
            user,
            decision.start_date,
            decision.end_date,
            limit=limit,
            location_id=decision.location_id,
            db_path=db_path,
            audit_logger=audit_logger,
            location_aliases=aliases,
        )
        primary = res.hours[0].hour if res.hours else None
        summary = ", ".join(f"{h.hour:02d}:00 ({h.order_count} orders)" for h in res.hours)
        return args, res.model_dump(mode="json"), primary, f"Peak hours: {summary}."

    if decision.tool_name == "compare_locations":
        args = {
            "start_date": decision.start_date.isoformat(),
            "end_date": decision.end_date.isoformat(),
        }
        if decision.locations is not None:
            args["locations"] = list(decision.locations)
        res = compare_locations(
            user,
            decision.start_date,
            decision.end_date,
            locations=list(decision.locations) if decision.locations is not None else None,
            db_path=db_path,
            audit_logger=audit_logger,
            location_aliases=aliases,
        )
        primary = res.locations[0].location_id if res.locations else None
        summary = ", ".join(
            f"{loc.name} (rev {sym}{loc.revenue:,.2f}, net {sym}{loc.net_operating_profit:,.2f})"
            for loc in res.locations
        )
        return args, res.model_dump(mode="json"), primary, f"Location comparison: {summary}."

    raise ValueError(f"Unknown tool_name: {decision.tool_name}")


def _run_tool_pipeline(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    architecture: ArchitectureName,
    use_json_schema: bool,
    enforce_semantic_validation: bool,
    max_retries: int,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
    extra_retrieval_hint: str = "",
    allowed_tools: list[str] | None = None,
) -> ArchitectureResponse:
    effective_db = db_path if db_path is not None else dataset_config.db_path
    loc_list_str = ", ".join(sorted(dataset_config.locations.keys()))
    hint_block = f"\n\n{extra_retrieval_hint}" if extra_retrieval_hint else ""
    system_prompt = (
        "You are a structured tool-selection router for hospitality business intelligence. "
        "Select the single best tool and arguments for the user's question, OR set mode='abstain' "
        "if the metric/period is unsupported, OR mode='clarify' if dates/scope are ambiguous.\n"
        f"Valid location_id values: [{loc_list_str}]\n\n"
        f"{dataset_config.glossary}\n{TOOL_CATALOG_PROMPT}{hint_block}"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}"},
    ]

    schema = (
        build_tool_decision_schema(dataset_config, allowed_tools=allowed_tools)
        if use_json_schema
        else None
    )
    total_latency_ms = 0.0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    peak_mem = 0.0
    last_raw = ""
    retries_used = 0
    decision: ToolCallDecision | None = None
    last_error = ""

    for attempt in range(max_retries + 1):
        raw, m = client.chat(messages, json_schema=schema, max_tokens=256)
        total_latency_ms += m.latency_ms
        total_prompt_tokens += m.prompt_tokens
        total_completion_tokens += m.completion_tokens
        peak_mem = max(peak_mem, m.peak_memory_mb)
        last_raw = raw

        try:
            payload = extract_json_object(raw)
            parsed = ToolCallDecision.model_validate(payload)
            if enforce_semantic_validation:
                sem_errors = validate_tool_decision(parsed, dataset_config=dataset_config)
                if sem_errors:
                    raise ValueError("; ".join(sem_errors))
            elif parsed.mode == "tool_call" and (
                parsed.tool_name is None or parsed.start_date is None or parsed.end_date is None
            ):
                raise ValueError("Missing required tool_name, start_date, or end_date.")
            decision = parsed
            break
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)
            if attempt < max_retries:
                retries_used += 1
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous JSON was invalid: {last_error}. "
                            "Return ONLY a corrected JSON object matching the schema."
                        ),
                    }
                )

    agg_metrics = InferenceMetrics(
        model=client.model,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        latency_ms=round(total_latency_ms, 2),
        peak_memory_mb=peak_mem,
        raw_output=last_raw,
    )

    if decision is None:
        return ArchitectureResponse(
            status="error",
            architecture=architecture,
            answer_text=f"Validation failed after {retries_used} retry(s): {last_error}",
            retries_used=retries_used,
            error_detail=last_error,
            metrics=agg_metrics,
        )

    if decision.mode == "abstain":
        return ArchitectureResponse(
            status="abstained",
            architecture=architecture,
            answer_text=decision.reason or "Abstained: unsupported metric or time period.",
            retries_used=retries_used,
            metrics=agg_metrics,
        )

    if decision.mode == "clarify":
        return ArchitectureResponse(
            status="clarify",
            architecture=architecture,
            answer_text=decision.reason or "Clarification needed: please specify the date range or location.",
            retries_used=retries_used,
            metrics=agg_metrics,
        )

    try:
        used_args, data, primary, text = _execute_decision(
            decision, user, db_path=effective_db, audit_logger=audit_logger, dataset_config=dataset_config
        )
    except AuthorizationError as exc:
        return ArchitectureResponse(
            status="denied",
            architecture=architecture,
            answer_text=f"Access denied: {exc}",
            selected_tool=decision.tool_name,
            retries_used=retries_used,
            error_detail=str(exc),
            metrics=agg_metrics,
        )
    except ValueError as exc:
        return ArchitectureResponse(
            status="error",
            architecture=architecture,
            answer_text=f"Tool execution rejected: {exc}",
            selected_tool=decision.tool_name,
            retries_used=retries_used,
            error_detail=str(exc),
            metrics=agg_metrics,
        )

    return ArchitectureResponse(
        status="answered",
        architecture=architecture,
        answer_text=text,
        primary_value=primary,
        data=data,
        selected_tool=decision.tool_name,
        tool_args=used_args,
        retries_used=retries_used,
        metrics=agg_metrics,
    )


def run_tool_augmented(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Experiment C: Structured tool selection (prompt-only JSON, 0 retries)."""
    return _run_tool_pipeline(
        question,
        user,
        client,
        architecture="tool_augmented",
        use_json_schema=False,
        enforce_semantic_validation=False,
        max_retries=0,
        db_path=db_path,
        audit_logger=audit_logger,
        dataset_config=dataset_config,
    )


def run_tool_validated(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    max_retries: int = 2,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Experiment D: Schema-constrained decoding + semantic validation + bounded retries."""
    return _run_tool_pipeline(
        question,
        user,
        client,
        architecture="tool_validated",
        use_json_schema=True,
        enforce_semantic_validation=True,
        max_retries=max_retries,
        db_path=db_path,
        audit_logger=audit_logger,
        dataset_config=dataset_config,
    )


def run_ablation_d1_schema_only(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Ablation D1: Ollama JSON-schema constrained decoding only (no semantic validator, 0 retries)."""
    return _run_tool_pipeline(
        question,
        user,
        client,
        architecture="ablation_d1_schema_only",
        use_json_schema=True,
        enforce_semantic_validation=False,
        max_retries=0,
        db_path=db_path,
        audit_logger=audit_logger,
        dataset_config=dataset_config,
    )


def run_ablation_d2_schema_semantic(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Ablation D2: JSON schema + semantic validation (0 retries)."""
    return _run_tool_pipeline(
        question,
        user,
        client,
        architecture="ablation_d2_schema_semantic",
        use_json_schema=True,
        enforce_semantic_validation=True,
        max_retries=0,
        db_path=db_path,
        audit_logger=audit_logger,
        dataset_config=dataset_config,
    )
