"""Local LLM inference client (Ollama), telemetry capture, and shared metric glossary.

Single owner of:
- SHARED_METRIC_GLOSSARY used identically across Architectures A, B, C, and D.
- LLMClient protocol (allowing deterministic unit testing without live Ollama).
- OllamaClient wrapper capturing latency, token counts, and process RSS memory.
"""

from __future__ import annotations

import time
from typing import Any, Protocol
import psutil
from pydantic import BaseModel

DATASET_START_DATE = "2026-01-01"
DATASET_END_DATE = "2026-03-31"

SHARED_METRIC_GLOSSARY = """Business Metric Glossary & Data Scope (LocalOps AI):
- Available date range: 2026-01-01 through 2026-03-31 (Q1 2026, 90 days).
- Locations:
  - LOC_SOHO = Soho Kitchen
  - LOC_SHOREDITCH = Shoreditch Bistro
  - LOC_CAMDEN = Camden Grill
- Revenue = SUM(order_items.quantity * order_items.selling_price), in GBP (£), rounded to 2 decimals.
- Order count = COUNT(DISTINCT orders.order_id).
- Average order value (AOV) = Revenue / Order count.
- Ingredient cost = SUM(order_items.quantity * products.ingredient_cost).
- Gross profit = Revenue - Ingredient cost.
- Margin percentage (margin_pct) = 100.0 * Gross profit / Revenue.
- Peak hours = EXTRACT(HOUR FROM orders.order_time), ranked by order_count DESC, revenue DESC.
- Net operating profit (location comparison) = Revenue - SUM(expenses.amount) - SUM(staff.labour_cost).
- Unsupported metrics (NOT in database): customer NPS/ratings, weather, competitor prices, future forecasts (e.g. 2027), delivery driver ratings, table turnover time, allergen complaints, Wi-Fi usage, social media followers, reservation no-shows.
"""


class InferenceMetrics(BaseModel):
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    peak_memory_mb: float = 0.0
    raw_output: str = ""


class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> tuple[str, InferenceMetrics]:
        ...


class OllamaClient:
    """Thin wrapper over local Ollama chat API with deterministic defaults (temperature=0)."""

    def __init__(
        self,
        model: str = "qwen2.5:0.5b",
        *,
        temperature: float = 0.0,
        num_ctx: int = 4096,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> tuple[str, InferenceMetrics]:
        import ollama

        proc = psutil.Process()
        rss_before = proc.memory_info().rss
        t0 = time.perf_counter()

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens,
            },
        }
        if json_schema is not None:
            kwargs["format"] = json_schema

        resp = ollama.chat(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = proc.memory_info().rss

        content = resp.message.content if hasattr(resp, "message") else resp["message"]["content"]
        prompt_tokens = int(getattr(resp, "prompt_eval_count", 0) or 0)
        completion_tokens = int(getattr(resp, "eval_count", 0) or 0)

        # Query Ollama /api/ps for the exact loaded model unified-memory footprint (bytes)
        model_mem_bytes = 0
        try:
            ps_resp = ollama.ps()
            loaded_models = getattr(ps_resp, "models", None) or []
            for m in loaded_models:
                m_name = str(getattr(m, "name", "") or getattr(m, "model", ""))
                if self.model in m_name or m_name in self.model:
                    size_b = int(getattr(m, "size", 0) or 0)
                    vram_b = int(getattr(m, "size_vram", 0) or 0)
                    model_mem_bytes += max(size_b, vram_b)
        except Exception:  # noqa: BLE001
            pass

        peak_mb = round((max(rss_before, rss_after) + model_mem_bytes) / (1024 * 1024), 2)
        metrics = InferenceMetrics(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            peak_memory_mb=peak_mb,
            raw_output=content,
        )
        return content, metrics
