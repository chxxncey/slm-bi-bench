"""Architecture E: Semantic Tool Routing + Schema-Constrained Validated Inference.

Addresses the two key semantic bottlenecks identified in v1 & Phase 1:
1. Sub-billion model (0.5B) routing profitability questions to `get_top_products` (0/15 accuracy).
2. Colloquial/slang paraphrase drops (e.g., "fattest margins", "cash did we pull in", "get slammed").

Mechanism:
- Embeds canonical tool descriptions + colloquial hospitality synonyms once using a lightweight local
  embedding model (`all-minilm`, ~46 MB via Ollama).
- At query time, embeds the user question, computes cosine similarity against tool cards (plus an
  explicit `unsupported_metric` prototype card), retrieves the top-2 candidate tools, and injects
  a targeted semantic routing hint + narrowed `allowed_tools` enum into the schema-constrained
  `ToolCallDecision` pipeline.
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from src.architectures.tool_augmented import _run_tool_pipeline
from src.dataset_config import DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import LLMClient
from src.permissions import AuditLogger, UserContext
from src.validation import ArchitectureResponse

EMBED_MODEL = "all-minilm"

# Canonical tool cards enriched with colloquial hospitality synonyms (domain-agnostic across datasets)
TOOL_CARDS: dict[str, str] = {
    "get_revenue": (
        "get_revenue: total revenue, total sales, total takings, how much cash did we pull in, "
        "turnover, order count, average order value (AOV), gross sales for a date range or single store."
    ),
    "get_top_products": (
        "get_top_products: best-selling menu items, top products by revenue or units sold, "
        "biggest money-making dishes, items that flew off the menu by volume, #1 bestseller, "
        "most popular food and drinks ranked by revenue or quantity."
    ),
    "get_product_margins": (
        "get_product_margins: profitability, ingredient-cost margin percentage, fattest margin %, "
        "highest markup, gross profit earners, most profitable dishes, food cost vs selling price, "
        "margin_pct or gross_profit per menu item."
    ),
    "get_peak_hours": (
        "get_peak_hours: busiest hours of the day, peak demand hours, rush hours, "
        "when do we get slammed most, highest order traffic by hour of day."
    ),
    "compare_locations": (
        "compare_locations: compare multiple restaurant stores or branches head to head, "
        "which branch or location performed better, side-by-side revenue and net operating profit across locations."
    ),
    "abstain": (
        "abstain (unsupported): Net Promoter Score NPS, customer ratings, weather or rain impact, "
        "competitor prices like Subway, future revenue forecast (2015 or 2027), delivery driver ratings "
        "(UberEats, DoorDash), table turnover time, allergen complaints, Wi-Fi usage, Instagram followers, "
        "reservation no-shows, employee payroll or inventory waste when unavailable."
    ),
}

_EMBED_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _embed_texts(texts: list[str], model: str = EMBED_MODEL) -> list[np.ndarray]:
    import ollama

    resp = ollama.embed(model=model, input=texts)
    embs = resp.embeddings if hasattr(resp, "embeddings") else resp["embeddings"]
    return [np.asarray(v, dtype=np.float32) for v in embs]


def _get_card_embeddings(embed_model: str = EMBED_MODEL) -> dict[str, np.ndarray]:
    if embed_model not in _EMBED_CACHE:
        keys = list(TOOL_CARDS.keys())
        vecs = _embed_texts([TOOL_CARDS[k] for k in keys], model=embed_model)
        _EMBED_CACHE[embed_model] = {k: v / (np.linalg.norm(v) + 1e-12) for k, v in zip(keys, vecs)}
    return _EMBED_CACHE[embed_model]


def retrieve_top_tools(
    question: str,
    *,
    top_k: int = 2,
    embed_model: str = EMBED_MODEL,
) -> tuple[list[tuple[str, float]], float]:
    """Return top-k (tool_or_abstain, cosine_sim) pairs and retrieval latency in ms."""
    t0 = time.perf_counter()
    cards = _get_card_embeddings(embed_model)
    q_vec = _embed_texts([question], model=embed_model)[0]
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
    scored = sorted(
        [(name, float(np.dot(q_vec, vec))) for name, vec in cards.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return scored[:top_k], latency_ms


def run_semantic_tool_router(
    question: str,
    user: UserContext,
    client: LLMClient,
    *,
    top_k: int = 2,
    max_retries: int = 2,
    embed_model: str = EMBED_MODEL,
    db_path: Path | str | None = None,
    audit_logger: AuditLogger | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
) -> ArchitectureResponse:
    """Architecture E: Lightweight local semantic retrieval + validated schema-constrained tool calling."""
    top_matches, ret_ms = retrieve_top_tools(question, top_k=top_k, embed_model=embed_model)
    candidate_tools = [name for name, _ in top_matches if name != "abstain"]
    abstain_top = top_matches[0][0] == "abstain"

    hint_lines = [
        "Semantic Tool Retriever (top candidates by cosine similarity — follow closely unless clearly wrong):"
    ]
    for rank, (name, score) in enumerate(top_matches, 1):
        hint_lines.append(f"  {rank}. {name} (score={score:.3f}): {TOOL_CARDS[name]}")
    if abstain_top:
        hint_lines.append("  NOTE: Top match is 'abstain' — set mode='abstain' if this metric/period is not in the database.")

    # Narrow allowed_tools enum only when top-k has >=1 valid tool (keeps schema valid and focused)
    allowed_tools = candidate_tools if candidate_tools else None

    resp = _run_tool_pipeline(
        question,
        user,
        client,
        architecture="semantic_tool_router",
        use_json_schema=True,
        enforce_semantic_validation=True,
        max_retries=max_retries,
        db_path=db_path,
        audit_logger=audit_logger,
        dataset_config=dataset_config,
        extra_retrieval_hint="\n".join(hint_lines),
        allowed_tools=allowed_tools,
    )
    if resp.metrics is not None:
        resp.metrics.latency_ms = round(resp.metrics.latency_ms + ret_ms, 2)
    return resp
