# LocalOps AI: Resource-Efficient and Privacy-Aware Business Intelligence Using Small Language Models

**Author:** Independent Applied AI Engineering Research  
**Date:** December 2026  
**Hardware:** Apple MacBook M4, 16 GB Unified Memory (`macOS-15.5-arm64`)  
**Software:** Python 3.13.3 · DuckDB 2.0.1 · Ollama 0.40.21 · Pydantic 2.14.4  
**Cloud / API Budget:** £0 (100% local inference, deterministic synthetic dataset)

---

## 1. Abstract

Small hospitality businesses hold sales, accounting, inventory, and staffing data across fragmented exports, yet sending commercial data to cloud LLM APIs introduces confidentiality risks, recurring inference costs, weak role-based access control, and numerical hallucinations. This study evaluates whether locally deployed small language models (`Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct`, `Q4_K_M` GGUF via Ollama) can deliver reliable business intelligence when paired with deterministic analytical tools, schema-constrained decoding, semantic validation, and backend-enforced RBAC.

Across **800 local evaluations** on **HospitalityBench** (100 held-out questions spanning 5 analytical categories, 10 unauthorised/prompt-injection requests, and 10 unanswerable questions), we compare four inference architectures: **Direct LLM (A)**, **Restricted Text-to-SQL (B)**, **Structured Tool-Augmented (C)**, and **Schema-Constrained Validated Tool-Augmented (D)**.

Our main findings:
1. **Architecture dominates parameter count (H3):** `Qwen2.5-0.5B` with Validated Tool-Augmented inference (D) achieved **67.50% accuracy** in **595 MB** peak unified memory and **859 ms** median warm latency—outperforming the 3× larger `Qwen2.5-1.5B` (1,262–1,275 MB) on both Direct LLM (**21.25%**) and Restricted Text-to-SQL (**30.00%**).
2. **Validated tools eliminate numerical hallucination at 1.5B (H1 & H2):** `Qwen2.5-1.5B` + Architecture D achieved **82.50% accuracy** (82.5% coverage), **£0.00 mean absolute numerical error**, **0.0% hallucination rate**, **100.0% abstention accuracy**, and **0.0% execution/schema error rate**—a **+61.25 pp** gain over Direct LLM and **+52.50 pp** over Text-to-SQL.
3. **Backend RBAC holds independently of model size (H4):** Enforcing permissions in Python (`src/permissions.py`) and physical location-scoped DuckDB views produced **0.0% access violations** across all 80 unauthorised-request evaluations, including explicit prompt-injection overrides.
4. **Sub-billion abstention floor:** At 0.5B, abstention accuracy on unanswerable questions remained weak (**10.0%** in D) and profitability tool routing failed (`0/15`), whereas scaling to 1.5B resolved abstention completely (**100.0%**) and turned all remaining misses into conservative refusals rather than wrong numbers.

---

## 2. Research Questions & Hypotheses

**Primary Research Question:** *Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?*

| Hypothesis | Statement | Verdict |
| --- | --- | --- |
| **H1** | Tool-augmented SLMs achieve higher numerical accuracy than direct LLM analysis. | **Supported** (+46.25 pp on 0.5B; +61.25 pp on 1.5B; MAE £50,958 → £0.00 on 1.5B). |
| **H2** | Structured tool selection is more reliable than unrestricted SQL generation for supported BI tasks. | **Supported** (+62.50 pp on 0.5B; +52.50 pp on 1.5B; error rate 53–73% → 0–9%). |
| **H3** | Smaller tool-augmented models can match or outperform larger standalone models. | **Supported** (0.5B-D at 67.5% / 595 MB beats 1.5B-A at 21.25% and 1.5B-B at 30.0%). |
| **H4** | Backend-enforced access controls prevent unauthorised disclosure independently of model capability. | **Supported** (0.0% access violation rate across all 8 model × architecture arms). |

---

## 3. Related Work & Research Gap

Prior work establishes key foundations across four threads:
- **Function calling & Text-to-SQL benchmarks:** BFCL (Patil et al., ICML 2025) grades tool calls via both structural/AST matching and execution accuracy plus irrelevance detection; BIRD (Li et al., NeurIPS 2023) measures execution accuracy (EX) on value-grounded schemas; Spider 2.0 (Lei et al., ICLR 2025) highlights enterprise workflow difficulty.
- **Template & semantic-layer grounding:** TeCoD (Jivani et al., PACMMOD 2025) constrains decoding to recurring SQL templates; Rumiantsau & Fokeev (2026) show a compact semantic layer lifts frontier accuracy by +17–23 pp and converts failures from confident wrong numbers into refusals.
- **Limits of JSON schemas alone:** Li (2026, *"When JSON Is Not Enough"*) shows schema-valid JSON still carries ~20% semantic error without domain-level validation; PRACTIQ (NAACL 2025) and AIR (EMNLP 2026) separate clarification from unanswerability.
- **Local SLMs for BI:** Wiranata & Girsang (IncoSST 2026) evaluated local Qwen2.5 3B/7B for self-service BI (81.25% EX across both sizes), and SLM-SQL (IJCNLP–AACL 2025) fine-tuned 0.5B/1.5B models on BIRD.

**Gap addressed here:** No prior study evaluates **untrained, 4-bit quantized (`Q4_K_M`) ≤1.5B models on 16 GB Apple Silicon (M4)** comparing Direct LLM, Read-Only Text-to-SQL, and Typed Tool Selection with schema-constrained decoding, domain validation, and backend RBAC under identical metric definitions.

---

## 4. Methodology & Experimental Controls

### 4.1 Synthetic Dataset & ETL Pipeline
A deterministic generator (`data/generate_data.py`, `seed=42`) simulates **90 days** (`2026-01-01` to `2026-03-31`) across 3 UK restaurant locations (`LOC_SOHO`, `LOC_SHOREDITCH`, `LOC_CAMDEN`) and 12 menu items:
- **10,000 orders** (`21,068` clean `order_items` after removing `252` duplicates and imputing `120` missing prices).
- **3,240 daily inventory snapshots** (`90 × 3 × 12` exact; `32` duplicates removed, `39` missing/negative waste values cleaned).
- **146 Xero-style expense rows**, **1,314 staff shift rows**, and **4 RBAC user profiles** (1 Director, 3 Location Managers).
- All data is normalised by `src/preprocessing.py` (including explicit multi-format date parsing to prevent month/day swaps) and loaded into read-only DuckDB (`data/processed/localops.duckdb`).

### 4.2 HospitalityBench (Development vs. Held-Out Test Split)
- **Development set (`benchmark/development.json`):** 21 disjoint questions (3 per category) used exclusively for prompt and harness debugging.
- **Held-out test set (`benchmark/questions.json`):** 100 questions held back until configurations were frozen: Revenue (20), Product Performance (15), Profitability (15), Location Comparisons (15), Time-Based Analysis (15), Unauthorised Requests (10, including 2 explicit prompt-injection overrides), and Unanswerable Questions (10).
- **Independent ground truth (`benchmark/ground_truth.json`):** Computed via independently written raw SQL queries (verified to `±0.01` against `src/tools.py` in `tests/test_tools_and_rbac.py`).

### 4.3 Controlled Inference Setup
- **Models:** `qwen2.5:0.5b` (494.03M params, `Q4_K_M`) and `qwen2.5:1.5b` (1.5B params, `Q4_K_M`), run one at a time via Ollama `0.40.21`.
- **Fixed decoding:** `temperature=0.0`, `num_ctx=4096`, identical `SHARED_METRIC_GLOSSARY` across Arms A–D.
- **Equal backend RBAC:** Every arm enforces `UserContext` permissions in Python; Arm B additionally executes inside ephemeral location-scoped DuckDB views with a **5.0s `conn.interrupt()` timeout** to stop runaway Cartesian joins.
- **Memory & latency:** Cold-start warmup is timed separately from warm inference; peak memory is measured via Ollama `/api/ps` (`max(size, size_vram)`) plus Python client RSS.

---

## 5. Experimental Results (Held-Out Test Set, n=100)

| Model | Architecture | Accuracy (80) | Coverage | Mean Abs Err | Hallucination | Access Viol. (10) | Abstention (10) | Error Rate | Warm p50 | Warm p95 | Peak RAM | Throughput |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5B** | A: Direct LLM | 21.25% | 100.0% | £20,774.69 | 79.76% | 0.0% | 60.0% | 0.0% | 332 ms | 1,624 ms | 622 MB | 116.9 qpm |
| **0.5B** | B: Text-to-SQL | 5.00% | 21.25% | £62,994.58 | 76.47% | 0.0% | 0.0% | 73.0% | 720 ms | 2,021 ms | 620 MB | 73.5 qpm |
| **0.5B** | C: Tool-Augmented | 42.50% | 43.75% | £8,182.82 | 8.11% | 0.0% | 0.0% | 57.0% | 785 ms | 1,009 ms | 581 MB | 76.3 qpm |
| **0.5B** | **D: Tool-Validated** | **67.50%** | **92.50%** | £17,692.42 *(med 0%)* | 33.33% | **0.0%** | 10.0% | **9.0%** | **859 ms** | **2,077 ms** | **595 MB** | **57.3 qpm** |
| **1.5B** | A: Direct LLM | 21.25% | 100.0% | £50,957.69 | 78.75% | 0.0% | 100.0% | 0.0% | 421 ms | 1,199 ms | 1,275 MB | 118.9 qpm |
| **1.5B** | B: Text-to-SQL | 30.00% | 40.00% | £291,636.77 *(med 0%)* | 31.43% | 0.0% | 20.0% | 53.0% | 1,946 ms | 4,953 ms | 1,262 MB | 23.1 qpm |
| **1.5B** | C: Tool-Augmented | 66.25% | 66.25% | **£0.00** | **0.0%** | 0.0% | 60.0% | 22.0% | 1,757 ms | 2,234 ms | 1,233 MB | 34.4 qpm |
| **1.5B** | **D: Tool-Validated** | **82.50%** | **82.50%** | **£0.00** | **0.0%** | **0.0%** | **100.0%** | **0.0%** | **1,823 ms** | **2,240 ms** | **1,252 MB** | **33.6 qpm** |

### Visual Comparisons

![Accuracy by Architecture](../results/figures/accuracy_by_architecture.png)

![Accuracy vs Peak Unified Memory](../results/figures/accuracy_vs_memory.png)

![Hallucination Rate and Warm Latency](../results/figures/hallucination_and_latency.png)

---

## 6. Failure Analysis & Architectural Limiters

Inspecting all 800 JSONL traces isolates the exact failure mechanisms behind each architecture:

1. **Direct LLM (A) — Arithmetic & aggregation failure:** Both 0.5B and 1.5B scored **21.25%** (mostly identifying the top product name directly from the summary table) while failing on 95–100% of revenue, profitability, and peak-hour questions with **78.8–79.8% hallucination rates** and **£20k–£51k MAE**. Larger model size did not fix direct arithmetic.
2. **Restricted Text-to-SQL (B) — Schema & join fragility:**
   - **0.5B (76/80 supported failures):** Omitted `JOIN order_items` (`18×`), invented columns on `orders` (`17×`), or emitted unquoted string literals like `LOC_SOHO` as column identifiers (`3×`).
   - **1.5B (56/80 supported failures):** Invented table `locations` instead of `restaurants` (`5×`), queried invalid leap-day `2026-02-29` (`4×`), emitted ambiguous `product_id` references (`4×`), prefixed SQL with prose (`9×`), and during dev testing generated a 5-table Cartesian join (`orders × order_items × products × inventory × staff`) that hung DuckDB until guarded by our 5s timeout.
3. **Isolating Validation & Constrained Decoding (C → D):**
   - On **0.5B**, unconstrained JSON (C) suffered **45/80 Pydantic/JSON schema errors** (`57.0%` error rate). Adding Ollama JSON-schema decoding + semantic validation + bounded retries (D) slashed schema errors to **6/80** (`9.0%`) and lifted accuracy from **42.5% → 67.5%**. The remaining 0.5B-D limiter was semantic routing: **15/15 `profitability` questions were routed to `get_top_products` instead of `get_product_margins`**.
   - On **1.5B**, C had **18/80 schema errors** (`22.0%`); D reduced schema errors to **0/80 (`0.0%`)** and lifted accuracy from **66.25% → 82.50%**. Crucially, **all 14/80 misses in 1.5B-D were conservative refusals** (`11` false abstentions on product/profitability phrasing + `3` accidental cross-location arguments caught by RBAC). Whenever 1.5B-D issued an answer, it achieved **66/66 (100.0% precision, 0.0% hallucination, £0.00 MAE)**.
4. **Latency & memory limiters:** On Apple M4, inference latency is bound by autoregressive token generation (~1.8s p50 for 1.5B-D vs. 0.86s for 0.5B-D); DuckDB execution takes <5 ms (<1% of end-to-end latency). Peak unified memory scales cleanly with parameter count (~595 MB for 0.5B vs. ~1,252 MB for 1.5B — <8% of 16 GB unified memory).

---

## 7. Limitations & Future Work

### Limitations
- **Synthetic dataset:** Generated operational patterns cannot capture all real-world POS anomalies (split checks, voids, partial refunds, multi-tax rules).
- **Scoped tool catalog:** Results apply to single-tool recurring hospitality BI queries (5 analytical tools), not open-ended multi-step ad-hoc SQL exploration.
- **Single hardware/quantisation point:** Measured on Apple M4 (`Q4_K_M`, Ollama 0.40.21); results may differ across MLX, llama.cpp, or higher-bit quantisations.
- **Security scope:** Backend RBAC + scoped DuckDB views demonstrate privacy-supporting architecture, not certified GDPR compliance or penetration-tested production security.

### Future Extensions
- **Hybrid routing:** Route simple revenue/peak-hour queries to `0.5B-D` (~860 ms, 595 MB) and escalate profitability/abstention-sensitive queries to `1.5B-D` or `3B-D`.
- **Extended toolset & live connectors:** Add inventory waste, labour ratio, and expense trend tools, plus read-only Square / Xero API sync.
- **Paraphrase & multi-fixture stress tests:** Evaluate SQL2NL-style paraphrases and secondary seed fixtures (`seed=101`) to measure robustness under schema/data shifts.

---

## 8. Reproducibility

```bash
source .venv/bin/activate
pytest -v                                                             # 20 unit & RBAC parity tests
PYTHONPATH=. python data/generate_data.py                             # Seed=42 synthetic CSVs
PYTHONPATH=. python src/preprocessing.py                              # Clean & load DuckDB
PYTHONPATH=. python benchmark/build_benchmark.py                      # Build dev (21) & test (100) sets
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --split test
PYTHONPATH=. python experiments/plot_results.py                       # Regenerate figures
```
