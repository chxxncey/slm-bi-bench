---
name: benchmark-rigor
description: >-
  Use whenever running HospitalityBench experiments, comparing architectures A-D,
  or reporting accuracy, latency, throughput, or memory numbers for LocalOps AI.
---

# Benchmark Rigor

Apply before running an experiment and before reporting any metric.

## Before Running
1. **Lock controls:** Record model tag, quantisation, `temperature=0`, token/context limits, random seed, Python/DuckDB/Ollama versions, and hardware specs.
2. **Isolate models:** Run one Ollama model at a time; check machine load (`uptime`) so background load does not skew timings.
3. **Preserve holdout:** Never tune prompts or tools on `benchmark/questions.json`; iterate only on `benchmark/development.json`.
4. **Equal security:** Confirm identical backend RBAC enforcement across Architectures A, B, C, and D.

## While Measuring (Check Every Number)
1. **Did it error or skip?** Log error counts, timeouts, invalid JSON, SQL failures, and abstentions alongside accuracy and answer coverage. Fast rejections must never masquerade as low latency.
2. **Did the work happen?** Verify the tool/SQL actually executed against DuckDB and produced non-empty, type-valid results inside the timed window.
3. **Cold vs. warm & repeatability:** Separate cold-start from warm inference. Repeat timing runs and report median (p50), p95, and spread — not single-run cherry-picks.
4. **Dual grading (BFCL + BIRD):**
   - Tool-augmented (C/D): grade both structural match (tool + args) and execution accuracy against ground truth.
   - Text-to-SQL (B): grade Execution Accuracy (EX) on a read-only connection with a strict timeout; write/DDL attempts score `0`.
5. **Explain the limiter:** Name what bounds latency or accuracy (e.g., token generation, context size, retry loop, schema mismatch) using measured logs, not guesses.

## Reporting
- Report exact run count, median/p95/spread, coverage, and error rate with every headline metric.
- Call a comparison **inconclusive** if the gap is smaller than run-to-run noise or a side was untuned.
