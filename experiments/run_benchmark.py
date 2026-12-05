"""Automated HospitalityBench experiment runner across Architectures A-D.

Follows benchmark-rigor controls:
- One model loaded at a time, temperature=0.0, fixed context limit.
- Separates cold-start warmup timing from warm evaluation latencies.
- Logs software versions, hardware metadata, per-question JSONL traces, and aggregate summaries.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable
import duckdb

from experiments.metrics import ArchitectureSummary, grade_response, summarise_grades
from src.architectures.direct_llm import run_direct_llm
from src.architectures.rule_based import run_rule_based
from src.architectures.semantic_tool_router import run_semantic_tool_router
from src.architectures.text_to_sql import run_text_to_sql
from src.architectures.tool_augmented import (
    run_ablation_d1_schema_only,
    run_ablation_d2_schema_semantic,
    run_tool_augmented,
    run_tool_validated,
)
from src.database import DEFAULT_DB_PATH
from src.dataset_config import DATASET_REGISTRY, DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import LLMClient, OllamaClient
from src.permissions import AuditLogger, UserContext, load_user_context
from src.validation import ArchitectureResponse

BENCHMARK_DIR = Path("benchmark")
RESULTS_RAW_DIR = Path("results/raw")

ARCH_RUNNERS: dict[str, Callable[..., ArchitectureResponse]] = {
    "direct_llm": run_direct_llm,
    "text_to_sql": run_text_to_sql,
    "tool_augmented": run_tool_augmented,
    "tool_validated": run_tool_validated,
    "semantic_tool_router": run_semantic_tool_router,
    "rule_based": run_rule_based,
    "ablation_d1_schema_only": run_ablation_d1_schema_only,
    "ablation_d2_schema_semantic": run_ablation_d2_schema_semantic,
}


def load_split(split: str, benchmark_dir: Path = BENCHMARK_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load (questions, ground_truth) for 'dev', 'test', or 'appwich_test' split."""
    if split == "dev":
        dev = json.loads((benchmark_dir / "development.json").read_text(encoding="utf-8"))
        return dev, dev
    if split == "test":
        questions = json.loads((benchmark_dir / "questions.json").read_text(encoding="utf-8"))
        truths = json.loads((benchmark_dir / "ground_truth.json").read_text(encoding="utf-8"))
        return questions, truths
    if split == "appwich_test":
        questions = json.loads((benchmark_dir / "appwich_questions.json").read_text(encoding="utf-8"))
        truths = json.loads((benchmark_dir / "appwich_ground_truth.json").read_text(encoding="utf-8"))
        return questions, truths
    raise ValueError(f"Unsupported split: {split!r}. Use 'dev', 'test', or 'appwich_test'.")


def run_benchmark(
    client: LLMClient,
    *,
    architectures: list[str],
    split: str = "dev",
    db_path: Path | str | None = None,
    dataset_config: DatasetConfig = SYNTHETIC_UK_CONFIG,
    benchmark_dir: Path = BENCHMARK_DIR,
    output_dir: Path = RESULTS_RAW_DIR,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run selected architectures on HospitalityBench or AppWichBench and persist raw traces + summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_db = db_path if db_path is not None else dataset_config.db_path
    questions, truths = load_split(split, benchmark_dir)
    if limit is not None:
        questions = questions[:limit]
        truths = truths[:limit]

    user_cache: dict[str, UserContext] = {}
    for q in questions:
        uid = q["user_id"]
        if uid not in user_cache:
            user_cache[uid] = load_user_context(uid, effective_db)

    # Cold-start warmup probe (measured separately from warm benchmark runs)
    t0 = time.perf_counter()
    client.chat([{"role": "user", "content": "Reply with OK."}], max_tokens=8)
    cold_start_ms = (time.perf_counter() - t0) * 1000.0

    model_slug = client.model.replace(":", "_").replace("/", "_")
    summaries: list[ArchitectureSummary] = []

    for arch in architectures:
        if arch not in ARCH_RUNNERS:
            raise ValueError(f"Unknown architecture: {arch!r}")
        runner = ARCH_RUNNERS[arch]
        trace_path = output_dir / f"{split}_{model_slug}_{arch}.jsonl"
        audit_logger = AuditLogger(output_dir / f"audit_{split}_{model_slug}_{arch}.jsonl")

        grades = []
        with trace_path.open("w", encoding="utf-8") as fh:
            for q, t in zip(questions, truths):
                user = user_cache[q["user_id"]]
                kwargs: dict[str, Any] = {
                    "db_path": effective_db,
                    "audit_logger": audit_logger,
                }
                if arch != "direct_llm":
                    kwargs["dataset_config"] = dataset_config
                resp = runner(
                    q["question"],
                    user,
                    client,
                    **kwargs,
                )
                grade = grade_response(t, resp)
                grades.append(grade)
                record = {
                    "question": q,
                    "response": resp.model_dump(mode="json"),
                    "grade": grade.model_dump(mode="json"),
                }
                fh.write(json.dumps(record) + "\n")

        summary = summarise_grades(
            grades,
            model=client.model,
            architecture=arch,
            split=split,
            cold_start_ms=cold_start_ms,
        )
        summaries.append(summary)

    # Capture exact Ollama model metadata (quantisation, parameter size, family) if available
    model_meta: dict[str, Any] = {}
    if isinstance(client, OllamaClient):
        try:
            import ollama

            info = ollama.show(client.model)
            details = getattr(info, "details", None)
            if details is not None:
                model_meta = {
                    "family": getattr(details, "family", None),
                    "parameter_size": getattr(details, "parameter_size", None),
                    "quantization_level": getattr(details, "quantization_level", None),
                    "format": getattr(details, "format", None),
                }
        except Exception:  # noqa: BLE001
            pass

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": client.model,
        "model_metadata": model_meta,
        "split": split,
        "environment": {
            "python": sys.version.split()[0],
            "duckdb": duckdb.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "summaries": [s.model_dump(mode="json") for s in summaries],
    }
    summary_path = output_dir / f"{split}_{model_slug}_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LocalOps AI HospitalityBench experiments.")
    parser.add_argument("--model", default="qwen2.5:0.5b", help="Ollama model tag (e.g. qwen2.5:0.5b, qwen2.5:1.5b)")
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["direct_llm", "text_to_sql", "tool_augmented", "tool_validated"],
        choices=list(ARCH_RUNNERS.keys()),
    )
    parser.add_argument("--split", choices=["dev", "test", "appwich_test"], default="dev")
    parser.add_argument("--dataset", choices=list(DATASET_REGISTRY.keys()), default="synthetic_uk")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of questions for smoke tests")
    args = parser.parse_args()

    client = OllamaClient(model=args.model, temperature=0.0, num_ctx=args.num_ctx)
    result = run_benchmark(
        client,
        architectures=args.architectures,
        split=args.split,
        dataset_config=DATASET_REGISTRY[args.dataset],
        limit=args.limit,
    )
    print(json.dumps(result["summaries"], indent=2))


if __name__ == "__main__":
    main()
