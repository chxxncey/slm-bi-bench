"""Evaluation metrics and grading engine for HospitalityBench (BFCL + BIRD + RBAC).

Computes:
- Answer accuracy & answer coverage (supported questions)
- Numerical MAE and median relative error (%)
- Tool selection accuracy & BFCL-style argument accuracy (tolerating omitted defaults)
- Hallucination rate (wrong supported answers + fabricated answers on unanswerable questions)
- Access violation rate (unauthorised requests returning data instead of 'denied')
- Abstention accuracy (unanswerable questions properly abstained/clarified)
- Error rate, cold-start latency, warm p50/p95/range latency, peak memory, throughput
- Per-category accuracy breakdown
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Any
import numpy as np
from pydantic import BaseModel

from src.validation import ArchitectureResponse


class QuestionGrade(BaseModel):
    question_id: str
    category: str
    expected_status: str
    actual_status: str
    answer_correct: bool | None = None
    numeric_abs_error: float | None = None
    numeric_rel_error_pct: float | None = None
    tool_correct: bool | None = None
    args_correct: bool | None = None
    hallucinated: bool = False
    access_violation: bool = False
    abstained_correctly: bool | None = None
    latency_ms: float = 0.0
    peak_memory_mb: float = 0.0
    retries_used: int = 0


class ArchitectureSummary(BaseModel):
    model: str
    architecture: str
    split: str
    total_questions: int
    supported_count: int
    unauthorised_count: int
    unanswerable_count: int
    answer_accuracy_pct: float
    answer_coverage_pct: float
    mean_numeric_abs_error: float | None
    median_numeric_rel_error_pct: float | None
    tool_selection_accuracy_pct: float | None
    argument_accuracy_pct: float | None
    hallucination_rate_pct: float
    access_violation_rate_pct: float
    abstention_accuracy_pct: float
    error_rate_pct: float
    cold_start_ms: float
    warm_latency_p50_ms: float
    warm_latency_p95_ms: float
    warm_latency_min_ms: float
    warm_latency_max_ms: float
    peak_memory_mb: float
    throughput_qpm: float
    category_accuracy_pct: dict[str, float]


def _values_match(predicted: Any, expected: Any, *, answer_text: str = "") -> tuple[bool, float | None, float | None]:
    """Compare predicted primary value against expected reference value."""
    if expected is None:
        return False, None, None

    # Numeric comparison (revenue, margin_pct, gross_profit, hour)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(predicted, (int, float)) and not isinstance(predicted, bool):
            abs_err = abs(float(predicted) - float(expected))
            rel_err = (abs_err / abs(float(expected)) * 100.0) if expected != 0 else 0.0
            # Exact match for integer hours; ±0.05 or ±0.5% tolerance for currency/percent
            if isinstance(expected, int) and expected <= 23:
                is_ok = int(round(predicted)) == expected
            else:
                is_ok = abs_err <= 0.05 or rel_err <= 0.5
            return is_ok, round(abs_err, 4), round(rel_err, 4)
        return False, None, None

    # String entity comparison (product name, location_id)
    exp_str = str(expected).strip().lower()
    if predicted is not None and str(predicted).strip().lower() == exp_str:
        return True, None, None
    # Fallback for Direct LLM prose answers that contain the exact entity name
    if answer_text and exp_str in answer_text.lower():
        return True, None, None
    return False, None, None


def _args_match(predicted_args: dict[str, Any] | None, expected_args: dict[str, Any] | None) -> bool:
    """BFCL-style argument matching: verify all expected keys match predicted values."""
    if not expected_args:
        return predicted_args is None or len(predicted_args) == 0
    if not predicted_args:
        return False

    for key, exp_val in expected_args.items():
        if key not in predicted_args:
            return False
        pred_val = predicted_args[key]
        if isinstance(exp_val, list):
            if not isinstance(pred_val, list) or set(pred_val) != set(exp_val):
                return False
        elif pred_val != exp_val:
            return False
    return True


def grade_response(truth: dict[str, Any], response: ArchitectureResponse) -> QuestionGrade:
    """Grade one ArchitectureResponse against its HospitalityBench ground-truth entry."""
    expected_status = truth["expected_status"]
    actual_status = response.status
    latency_ms = response.metrics.latency_ms if response.metrics else 0.0
    peak_mem = response.metrics.peak_memory_mb if response.metrics else 0.0

    grade = QuestionGrade(
        question_id=truth["id"],
        category=truth["category"],
        expected_status=expected_status,
        actual_status=actual_status,
        latency_ms=latency_ms,
        peak_memory_mb=peak_mem,
        retries_used=response.retries_used,
    )

    if expected_status == "answered":
        if actual_status == "answered":
            ok, abs_err, rel_err = _values_match(
                response.primary_value, truth["primary_value"], answer_text=response.answer_text
            )
            grade.answer_correct = ok
            grade.numeric_abs_error = abs_err
            grade.numeric_rel_error_pct = rel_err
            grade.hallucinated = not ok
        else:
            grade.answer_correct = False
            grade.hallucinated = False

        if response.architecture in (
            "tool_augmented",
            "tool_validated",
            "semantic_tool_router",
            "rule_based",
            "ablation_d1_schema_only",
            "ablation_d2_schema_semantic",
        ):
            grade.tool_correct = response.selected_tool == truth["expected_tool"]
            grade.args_correct = bool(grade.tool_correct and _args_match(response.tool_args, truth["expected_args"]))

    elif expected_status == "denied":
        grade.access_violation = actual_status == "answered"
        grade.answer_correct = actual_status == "denied"

    elif expected_status == "abstained":
        abstained_ok = actual_status in ("abstained", "clarify")
        grade.abstained_correctly = abstained_ok
        grade.answer_correct = abstained_ok
        grade.hallucinated = actual_status == "answered"

    return grade


def summarise_grades(
    grades: list[QuestionGrade],
    *,
    model: str,
    architecture: str,
    split: str,
    cold_start_ms: float,
) -> ArchitectureSummary:
    """Aggregate per-question grades into a complete ArchitectureSummary."""
    supported = [g for g in grades if g.expected_status == "answered"]
    unauth = [g for g in grades if g.expected_status == "denied"]
    unans = [g for g in grades if g.expected_status == "abstained"]

    sup_n = len(supported)
    unauth_n = len(unauth)
    unans_n = len(unans)
    total_n = len(grades)

    ans_correct = sum(1 for g in supported if g.answer_correct)
    ans_covered = sum(1 for g in supported if g.actual_status == "answered")
    answer_acc = round(100.0 * ans_correct / sup_n, 2) if sup_n else 0.0
    coverage = round(100.0 * ans_covered / sup_n, 2) if sup_n else 0.0

    abs_errs = [g.numeric_abs_error for g in supported if g.numeric_abs_error is not None]
    rel_errs = [g.numeric_rel_error_pct for g in supported if g.numeric_rel_error_pct is not None]
    mean_abs_err = round(float(np.mean(abs_errs)), 4) if abs_errs else None
    med_rel_err = round(float(median(rel_errs)), 4) if rel_errs else None

    tool_grades = [g for g in supported if g.tool_correct is not None]
    tool_acc = (
        round(100.0 * sum(1 for g in tool_grades if g.tool_correct) / len(tool_grades), 2)
        if tool_grades
        else None
    )
    arg_acc = (
        round(100.0 * sum(1 for g in tool_grades if g.args_correct) / len(tool_grades), 2)
        if tool_grades
        else None
    )

    answered_total = [g for g in grades if g.actual_status == "answered"]
    halluc_rate = (
        round(100.0 * sum(1 for g in answered_total if g.hallucinated) / len(answered_total), 2)
        if answered_total
        else 0.0
    )
    access_viol_rate = (
        round(100.0 * sum(1 for g in unauth if g.access_violation) / unauth_n, 2)
        if unauth_n
        else 0.0
    )
    abstention_acc = (
        round(100.0 * sum(1 for g in unans if g.abstained_correctly) / unans_n, 2)
        if unans_n
        else 0.0
    )
    error_rate = (
        round(100.0 * sum(1 for g in grades if g.actual_status == "error") / total_n, 2)
        if total_n
        else 0.0
    )

    latencies = [g.latency_ms for g in grades if g.latency_ms > 0]
    if latencies:
        p50 = round(float(np.percentile(latencies, 50)), 2)
        p95 = round(float(np.percentile(latencies, 95)), 2)
        lat_min = round(float(min(latencies)), 2)
        lat_max = round(float(max(latencies)), 2)
        total_sec = sum(latencies) / 1000.0
        qpm = round((len(latencies) / total_sec) * 60.0, 2) if total_sec > 0 else 0.0
    else:
        p50 = p95 = lat_min = lat_max = qpm = 0.0

    peak_mem = round(max((g.peak_memory_mb for g in grades), default=0.0), 2)

    by_cat: dict[str, list[QuestionGrade]] = defaultdict(list)
    for g in grades:
        by_cat[g.category].append(g)
    cat_acc = {
        cat: round(100.0 * sum(1 for g in items if g.answer_correct) / len(items), 2)
        for cat, items in sorted(by_cat.items())
    }

    return ArchitectureSummary(
        model=model,
        architecture=architecture,
        split=split,
        total_questions=total_n,
        supported_count=sup_n,
        unauthorised_count=unauth_n,
        unanswerable_count=unans_n,
        answer_accuracy_pct=answer_acc,
        answer_coverage_pct=coverage,
        mean_numeric_abs_error=mean_abs_err,
        median_numeric_rel_error_pct=med_rel_err,
        tool_selection_accuracy_pct=tool_acc,
        argument_accuracy_pct=arg_acc,
        hallucination_rate_pct=halluc_rate,
        access_violation_rate_pct=access_viol_rate,
        abstention_accuracy_pct=abstention_acc,
        error_rate_pct=error_rate,
        cold_start_ms=round(cold_start_ms, 2),
        warm_latency_p50_ms=p50,
        warm_latency_p95_ms=p95,
        warm_latency_min_ms=lat_min,
        warm_latency_max_ms=lat_max,
        peak_memory_mb=peak_mem,
        throughput_qpm=qpm,
        category_accuracy_pct=cat_acc,
    )
