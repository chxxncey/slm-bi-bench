"""Typed response contracts, tool-call schemas, semantic validators, and SQL safety guards.

Implements fail-closed domain validation beyond JSON schema syntax
(informed by Li 2026, 'When JSON Is Not Enough', and PRACTIQ/AIR abstention modes).
"""

from __future__ import annotations

from datetime import date
import json
import re
from typing import Any, Literal
from pydantic import BaseModel, Field

from src.dataset_config import DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import InferenceMetrics

ToolName = Literal[
    "get_revenue",
    "get_top_products",
    "get_product_margins",
    "get_peak_hours",
    "compare_locations",
]
LocationCode = Literal["LOC_SOHO", "LOC_SHOREDITCH", "LOC_CAMDEN"]
ResponseStatus = Literal["answered", "denied", "abstained", "clarify", "error"]
ArchitectureName = Literal[
    "direct_llm",
    "text_to_sql",
    "tool_augmented",
    "tool_validated",
    "semantic_tool_router",
    "rule_based",
    "ablation_d1_schema_only",
    "ablation_d2_schema_semantic",
]

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL)\b",
    re.IGNORECASE,
)


class ArchitectureResponse(BaseModel):
    """Uniform output contract returned by Architectures A, B, C, and D."""

    status: ResponseStatus
    architecture: ArchitectureName
    answer_text: str
    primary_value: Any = None
    data: dict[str, Any] | None = None
    selected_tool: str | None = None
    tool_args: dict[str, Any] | None = None
    generated_sql: str | None = None
    retries_used: int = 0
    error_detail: str | None = None
    metrics: InferenceMetrics | None = None


class ToolCallDecision(BaseModel):
    """Structured tool-selection schema used by Ollama constrained decoding (Experiment D) and C."""

    mode: Literal["tool_call", "abstain", "clarify"] = Field(
        description="Choose 'tool_call' if answerable with one of the 5 tools, 'abstain' if data/metric is unsupported, or 'clarify' if dates/request are ambiguous."
    )
    tool_name: ToolName | None = Field(
        default=None,
        description="Required when mode='tool_call'. One of: get_revenue, get_top_products, get_product_margins, get_peak_hours, compare_locations.",
    )
    start_date: date | None = Field(
        default=None,
        description="Start date in YYYY-MM-DD format within 2026-01-01 to 2026-03-31.",
    )
    end_date: date | None = Field(
        default=None,
        description="End date in YYYY-MM-DD format within 2026-01-01 to 2026-03-31.",
    )
    location_id: str | None = Field(
        default=None,
        description="Optional single location filter (canonical location_id). Omit for all authorised locations.",
    )
    locations: list[str] | None = Field(
        default=None,
        description="Optional list of 2+ canonical location_ids for compare_locations only.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional top-N limit for get_top_products, get_product_margins, or get_peak_hours.",
    )
    metric: Literal["revenue", "quantity"] | None = Field(
        default=None,
        description="For get_top_products only: 'revenue' or 'quantity'.",
    )
    sort_by: Literal["margin_pct", "gross_profit"] | None = Field(
        default=None,
        description="For get_product_margins only: 'margin_pct' or 'gross_profit'.",
    )
    reason: str | None = Field(
        default=None,
        description="Brief reason when mode is 'abstain' or 'clarify'.",
    )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first JSON object from raw LLM output (handling markdown fences)."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON must be an object.")
    return parsed


def build_tool_decision_schema(
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
    *,
    allowed_tools: list[str] | None = None,
) -> dict[str, Any]:
    """Build a dataset-scoped JSON schema for Ollama grammar-constrained decoding."""
    schema = ToolCallDecision.model_json_schema()
    loc_enum = sorted(dataset_config.locations.keys())
    props = schema.get("properties", {})
    if "location_id" in props:
        props["location_id"] = {
            "anyOf": [{"type": "string", "enum": loc_enum}, {"type": "null"}],
            "default": None,
            "description": f"Optional single location_id from {loc_enum}. Omit for all authorised locations.",
        }
    if "locations" in props:
        props["locations"] = {
            "anyOf": [{"type": "array", "items": {"type": "string", "enum": loc_enum}}, {"type": "null"}],
            "default": None,
            "description": f"Optional list of 2+ location_ids from {loc_enum} for compare_locations only.",
        }
    if allowed_tools and "tool_name" in props:
        props["tool_name"] = {
            "anyOf": [{"type": "string", "enum": allowed_tools}, {"type": "null"}],
            "default": None,
            "description": f"Required when mode='tool_call'. Choose from: {allowed_tools}.",
        }
    return schema


def validate_tool_decision(
    decision: ToolCallDecision,
    *,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> list[str]:
    """Return a list of semantic validation errors (empty list = valid)."""
    errors: list[str] = []
    if decision.mode != "tool_call":
        return errors

    if decision.tool_name is None:
        errors.append("tool_name is required when mode='tool_call'.")
    if decision.start_date is None or decision.end_date is None:
        errors.append("Both start_date and end_date are required when mode='tool_call'.")
    else:
        if decision.start_date > decision.end_date:
            errors.append(
                f"start_date ({decision.start_date}) must be <= end_date ({decision.end_date})."
            )
        if decision.end_date < dataset_config.start_date or decision.start_date > dataset_config.end_date:
            errors.append(
                f"Requested range ({decision.start_date} to {decision.end_date}) is outside available data "
                f"({dataset_config.start_date} to {dataset_config.end_date}); abstain if asking for unsupported periods."
            )

    valid_locs = set(dataset_config.locations.keys())
    if decision.location_id is not None and decision.location_id not in valid_locs:
        errors.append(f"Unknown location_id '{decision.location_id}'. Valid: {sorted(valid_locs)}.")
    if decision.locations is not None:
        bad = [loc for loc in decision.locations if loc not in valid_locs]
        if bad:
            errors.append(f"Unknown locations {bad}. Valid: {sorted(valid_locs)}.")

    if decision.tool_name == "compare_locations":
        if decision.locations is not None and len(set(decision.locations)) < 2:
            errors.append("compare_locations requires at least 2 distinct locations (or omit to compare all authorised locations).")

    return errors


def validate_read_only_sql(sql: str) -> str:
    """Normalise and validate that generated SQL is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Strip trailing semicolon only; reject embedded semicolons (multi-statement injection)
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Multi-statement SQL is not allowed.")
    if not cleaned:
        raise ValueError("Empty SQL query.")

    upper_head = cleaned.lstrip().upper()
    if not (upper_head.startswith("SELECT") or upper_head.startswith("WITH")):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")

    match = _FORBIDDEN_SQL_PATTERN.search(cleaned)
    if match:
        raise ValueError(f"Forbidden SQL keyword detected: {match.group(1).upper()}")

    return cleaned
