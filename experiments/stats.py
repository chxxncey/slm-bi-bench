"""Statistical rigor module: bootstrap 95% confidence intervals and exact paired McNemar tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np

RESULTS_RAW = Path("results/raw")


def bootstrap_ci_pct(outcomes: list[bool], *, n_boot: int = 5_000, seed: int = 42) -> tuple[float, float, float]:
    """Return (point_pct, ci_low_pct, ci_high_pct) via percentile bootstrap."""
    arr = np.array(outcomes, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1) * 100.0
    point = float(arr.mean() * 100.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(point, 2), round(float(lo), 2), round(float(hi), 2)


def exact_mcnemar_pvalue(a_correct: list[bool], b_correct: list[bool]) -> dict[str, Any]:
    """Two-sided exact binomial McNemar's test on paired binary outcomes."""
    assert len(a_correct) == len(b_correct)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and not b)
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if not a and b)
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial p-value for Bin(n_disc, 0.5)
        tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    return {
        "a_only_correct": n10,
        "b_only_correct": n01,
        "discordant": n_disc,
        "p_value": p_val,
        "p_value_sci": f"{p_val:.3e}",
    }


def _load_supported_outcomes(model_slug: str, arch: str, split: str = "test") -> list[bool]:
    path = RESULTS_RAW / f"{split}_{model_slug}_{arch}.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [bool(r["grade"]["answer_correct"]) for r in records if r["grade"]["expected_status"] == "answered"]


def compute_all_stats(model_slugs: list[str], split: str = "test") -> dict[str, Any]:
    """Compute bootstrap 95% CIs and paired McNemar tests for all available models/arms."""
    report: dict[str, Any] = {"split": split, "confidence_intervals": {}, "mcnemar_tests": {}}

    for slug in model_slugs:
        summary_path = RESULTS_RAW / f"{split}_{slug}_summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        archs = [s["architecture"] for s in summary["summaries"]]
        report["confidence_intervals"][slug] = {}
        outcomes_by_arch: dict[str, list[bool]] = {}

        for arch in archs:
            outcomes = _load_supported_outcomes(slug, arch, split)
            outcomes_by_arch[arch] = outcomes
            pt, lo, hi = bootstrap_ci_pct(outcomes)
            report["confidence_intervals"][slug][arch] = {
                "n": len(outcomes),
                "accuracy_pct": pt,
                "ci95_low_pct": lo,
                "ci95_high_pct": hi,
            }

        if "tool_validated" in outcomes_by_arch:
            d_out = outcomes_by_arch["tool_validated"]
            report["mcnemar_tests"][slug] = {}
            for baseline in ("direct_llm", "text_to_sql", "tool_augmented"):
                if baseline in outcomes_by_arch:
                    report["mcnemar_tests"][slug][f"D_vs_{baseline}"] = exact_mcnemar_pvalue(
                        d_out, outcomes_by_arch[baseline]
                    )

    # Cross-model H3 test: 0.5B-D vs 1.5B-A and 1.5B-B (when available)
    if (RESULTS_RAW / f"{split}_qwen2.5_0.5b_tool_validated.jsonl").exists():
        d05 = _load_supported_outcomes("qwen2.5_0.5b", "tool_validated", split)
        h3_tests: dict[str, Any] = {}
        if (RESULTS_RAW / f"{split}_qwen2.5_1.5b_direct_llm.jsonl").exists():
            a15 = _load_supported_outcomes("qwen2.5_1.5b", "direct_llm", split)
            h3_tests["0.5B_D_vs_1.5B_direct_llm"] = exact_mcnemar_pvalue(d05, a15)
        if (RESULTS_RAW / f"{split}_qwen2.5_1.5b_text_to_sql.jsonl").exists():
            b15 = _load_supported_outcomes("qwen2.5_1.5b", "text_to_sql", split)
            h3_tests["0.5B_D_vs_1.5B_text_to_sql"] = exact_mcnemar_pvalue(d05, b15)
        if (RESULTS_RAW / f"{split}_qwen2.5-coder_1.5b_text_to_sql.jsonl").exists():
            bc15 = _load_supported_outcomes("qwen2.5-coder_1.5b", "text_to_sql", split)
            h3_tests["0.5B_D_vs_Coder1.5B_text_to_sql"] = exact_mcnemar_pvalue(d05, bc15)
        if h3_tests:
            report["mcnemar_tests"]["H3_cross_model"] = h3_tests

    out_path = RESULTS_RAW / f"{split}_statistics.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    slugs = ["qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_3b", "qwen2.5-coder_1.5b", "llama3.2_3b"]
    res = compute_all_stats(slugs)
    print(json.dumps(res, indent=2))
