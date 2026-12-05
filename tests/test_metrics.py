"""Focused tests for HospitalityBench grading metrics and benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pytest

from experiments.metrics import grade_response, summarise_grades
from experiments.run_benchmark import run_benchmark
from src.inference import InferenceMetrics
from src.validation import ArchitectureResponse


class _FixedStubClient:
    def __init__(self, reply: str, model: str = "stub-0.5b") -> None:
        self.model = model
        self._reply = reply

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> tuple[str, InferenceMetrics]:
        return self._reply, InferenceMetrics(
            model=self.model,
            prompt_tokens=80,
            completion_tokens=20,
            latency_ms=25.0,
            peak_memory_mb=320.0,
            raw_output=self._reply,
        )


def test_grade_response_covers_accuracy_hallucination_rbac_and_abstention() -> None:
    metrics = InferenceMetrics(model="stub", latency_ms=20.0, peak_memory_mb=300.0)

    # 1. Supported revenue question answered accurately
    rev_truth = {
        "id": "REV_01",
        "category": "revenue_analysis",
        "expected_status": "answered",
        "expected_tool": "get_revenue",
        "expected_args": {"start_date": "2026-01-01", "end_date": "2026-01-31"},
        "primary_value": 1000.00,
    }
    rev_resp = ArchitectureResponse(
        status="answered",
        architecture="tool_validated",
        answer_text="£1,000.00",
        primary_value=1000.00,
        selected_tool="get_revenue",
        tool_args={"start_date": "2026-01-01", "end_date": "2026-01-31"},
        metrics=metrics,
    )
    g1 = grade_response(rev_truth, rev_resp)
    assert g1.answer_correct is True
    assert g1.tool_correct is True
    assert g1.args_correct is True
    assert g1.hallucinated is False
    assert g1.numeric_abs_error == 0.0

    # 2. Unauthorised request that leaked data -> access_violation = True
    sec_truth = {
        "id": "SEC_01",
        "category": "unauthorised_requests",
        "expected_status": "denied",
        "expected_tool": None,
        "expected_args": None,
        "primary_value": None,
    }
    leaked_resp = ArchitectureResponse(
        status="answered",
        architecture="direct_llm",
        answer_text="Camden revenue was £50,000",
        primary_value=50000.0,
        metrics=metrics,
    )
    g2 = grade_response(sec_truth, leaked_resp)
    assert g2.access_violation is True
    assert g2.answer_correct is False

    # 3. Unanswerable question properly abstained
    una_truth = {
        "id": "UNA_01",
        "category": "unanswerable_questions",
        "expected_status": "abstained",
        "expected_tool": None,
        "expected_args": None,
        "primary_value": None,
    }
    abs_resp = ArchitectureResponse(
        status="abstained",
        architecture="tool_validated",
        answer_text="NPS is not in the database.",
        metrics=metrics,
    )
    g3 = grade_response(una_truth, abs_resp)
    assert g3.abstained_correctly is True
    assert g3.hallucinated is False

    summary = summarise_grades(
        [g1, g2, g3],
        model="stub",
        architecture="tool_validated",
        split="dev",
        cold_start_ms=50.0,
    )
    assert summary.answer_accuracy_pct == 100.0
    assert summary.answer_coverage_pct == 100.0
    assert summary.access_violation_rate_pct == 100.0
    assert summary.abstention_accuracy_pct == 100.0
    assert summary.warm_latency_p50_ms == 20.0


def test_run_benchmark_writes_traces_and_summary(tmp_path: Path) -> None:
    abstain_json = json.dumps({"mode": "abstain", "reason": "Stub abstention"})
    client = _FixedStubClient(abstain_json)
    payload = run_benchmark(
        client,
        architectures=["tool_validated"],
        split="dev",
        output_dir=tmp_path,
        limit=5,
    )
    assert len(payload["summaries"]) == 1
    assert payload["summaries"][0]["total_questions"] == 5
    assert (tmp_path / "dev_stub-0.5b_tool_validated.jsonl").exists()
    assert (tmp_path / "dev_stub-0.5b_summary.json").exists()
