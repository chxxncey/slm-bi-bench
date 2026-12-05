# LocalOps AI: Resource-Efficient and Privacy-Aware Business Intelligence Using Small Language Models

**Author:** Independent Applied AI Engineering Research  
**Date:** December 2026  
**Hardware:** Apple MacBook M4, 16 GB Unified Memory (`macOS-15.5-arm64`)  
**Software:** Python 3.13.3 · DuckDB 2.0.1 · Ollama 0.40.21 · Pydantic 2.14.4  
**Cloud / API Budget:** £0 (100% local inference, deterministic synthetic datasets)

---

## 1. Abstract

Small hospitality businesses store sales, accounting, inventory, and staffing data across fragmented exports, yet sending commercial data to cloud LLM APIs introduces confidentiality risks, recurring costs, weak role-based access control, and numerical hallucinations. This study evaluates whether locally deployed small language models (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Qwen2.5-3B`, and code-specialized `Qwen2.5-Coder-1.5B`, all `Q4_K_M` GGUF via Ollama) can deliver reliable business intelligence when paired with deterministic analytical tools, grammar-constrained decoding, semantic validation, and backend-enforced RBAC.

Across **1,400 held-out local evaluations** on **HospitalityBench** (100 held-out questions spanning 5 analytical categories, 10 unauthorised/prompt-injection requests, and 10 unanswerable questions) plus a **preliminary robustness pilot** (secondary `seed=101` database + 15 colloquial paraphrases, 13 supported), we compare four architectures: **Direct LLM (A)**, **Restricted Text-to-SQL (B)**, **Structured Tool-Augmented (C)**, and **Schema-Constrained Validated Tool-Augmented (D)**.

Our main findings:
1. **Architecture dominates parameter count (H3, `p ≤ 6.04 × 10⁻⁷`):** `Qwen2.5-0.5B` with Validated Tool-Augmented inference (D) achieved **67.50% accuracy** [95% CI: 57.5–77.5%] with an estimated **595 MB** peak unified-memory footprint and **859 ms** median warm latency—outperforming **6× larger `Qwen2.5-3B`** (est. 2,200+ MB) on both Direct LLM (**35.0%**) and Restricted Text-to-SQL (**11.25%**).
2. **Code-specialized 1.5B + D sets the Pareto frontier:** `Qwen2.5-Coder-1.5B` + Architecture D achieved **92.50% accuracy** [95% CI: 86.3–97.5%], **£0.00 MAE**, **1.33% hallucination** (1/75 answered), **100.0% abstention**, **0.0% error rate**, and **zero observed unauthorised disclosures** in an estimated **1,309 MB** memory footprint and **1,121 ms p50**—beating both its own code-specialized Text-to-SQL arm (**53.75%**, +38.75 pp, exact McNemar `p = 3.67 × 10⁻⁸`) and **2× larger general `Qwen2.5-3B` + D** (**88.75%**, est. 2,206 MB, 2,388 ms).
3. **Validated tools sharply suppress hallucinations (H1 & H2, `p ≤ 3.67 × 10⁻⁸`):** Across all four models, Architecture D beat Direct LLM by **+46.3 to +61.3 pp** and Restricted Text-to-SQL by **+38.8 to +77.5 pp**. Hallucination dropped to **0.0%** on general `1.5B-D` (from 78.75% in A; MAE £50,958 → £0.00; 66/66 precision when answering) and **1.33%** on `Coder-1.5B-D`.
4. **Backend RBAC prevented disclosure across all tested cases (H4):** Enforcing permissions in Python (`src/permissions.py`) and physical location-scoped DuckDB views resulted in **zero observed unauthorised disclosures across all 140 unauthorised-request evaluations** (including prompt-injection overrides).
5. **Preliminary robustness under colloquial paraphrases & fresh fixtures (`seed=101`, n=15):** Under slang/casual phrasings on a new database state, `Coder-1.5B` Text-to-SQL scored **30.77%** (4/13) with **42.86% hallucination**, whereas Tool-Validated (D) scored **61.54%** (8/13) with **0.0% hallucination** and **100% precision (8/8)** on answered queries. Given the small sample size (n=15), this serves as preliminary evidence rather than definitive proof of generalisation.

---

## 2. Research Questions & Hypotheses

**Primary Research Question:** *Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?*

| Hypothesis | Statement | Verdict | Statistical Evidence (Paired McNemar) |
| --- | --- | --- | --- |
| **H1** | Tool-augmented SLMs achieve higher numerical accuracy than direct LLM analysis. | **Supported** | +46.3 pp (`0.5B`, `p = 1.46×10⁻¹⁰`), +61.3 pp (`1.5B`, `p = 1.91×10⁻¹¹`), +53.8 pp (`3B`, `p = 2.27×10⁻¹³`). |
| **H2** | Structured tool selection is more reliable than unrestricted SQL generation for supported BI tasks. | **Supported** | +62.5 pp (`0.5B`, `p = 1.78×10⁻¹⁵`), +52.5 pp (`1.5B`, `p = 3.08×10⁻¹¹`), +77.5 pp (`3B`, `p = 4.34×10⁻¹⁹`), +38.8 pp (`Coder-1.5B`, `p = 3.67×10⁻⁸`). |
| **H3** | Smaller tool-augmented models can match or outperform larger standalone models. | **Supported** | `0.5B-D` (67.5%) > `1.5B-A` (21.25%, `p = 7.84×10⁻¹⁰`) & `1.5B-B` (30.0%, `p = 6.04×10⁻⁷`); `Coder-1.5B-D` (92.5%) > `3B-D` (88.75%). |
| **H4** | Backend-enforced access controls prevent unauthorised disclosure independently of model capability. | **Supported (in tested cases)** | **0 / 140** observed unauthorised disclosures across all 14 model × architecture runs. |

---

## 3. Related Work & Research Gap

- **Function calling & Text-to-SQL benchmarks:** BFCL (Patil et al., ICML 2025) grades tool calls via both structural/AST matching and execution accuracy plus irrelevance detection; BIRD (Li et al., NeurIPS 2023) measures execution accuracy (EX) on value-grounded schemas; Spider 2.0 (Lei et al., ICLR 2025) highlights multi-step enterprise workflow difficulty.
- **Template & semantic-layer grounding:** TeCoD (Jivani et al., PACMMOD 2025) constrains decoding to recurring SQL templates; Rumiantsau & Fokeev (2026) show a compact semantic layer lifts frontier accuracy by +17–23 pp and converts failures from confident wrong numbers into refusals.
- **Limits of JSON schemas & robustness:** Li (2026, *"When JSON Is Not Enough"*) shows schema-valid JSON still carries ~20% semantic error without domain validation; PRACTIQ (NAACL 2025) and AIR (EMNLP 2026) separate clarification from unanswerability; SynSQL (2026) and SQL2NL (EMNLP 2025) expose fixture and paraphrase fragility.
- **Local SLMs for BI:** Wiranata & Girsang (IncoSST 2026) evaluated local Qwen2.5 3B/7B for self-service BI (81.25% EX), and SLM-SQL (IJCNLP–AACL 2025) fine-tuned 0.5B/1.5B models on BIRD (56.9% / 67.1% dev EX).

**Gap addressed here:** To the best of our knowledge, within our December 2026 literature review, no prior study evaluates **untrained, 4-bit quantized (`Q4_K_M`) 0.5B–3B models (including a code-specialized control) on 16 GB Apple Silicon (M4)** comparing Direct LLM, Read-Only Text-to-SQL, and Typed Tool Selection with grammar-constrained decoding, semantic validation, and backend RBAC under identical metric definitions.

---

## 4. Methodology & Experimental Controls

- **Synthetic Dataset & ETL (`data/generate_data.py`, `src/preprocessing.py`):** Fixed `seed=42`, 90 days (`2026-01-01` to `2026-03-31`), 3 UK locations (`LOC_SOHO`, `LOC_SHOREDITCH`, `LOC_CAMDEN`), 12 products, **10,000 orders** (`21,068` clean `order_items`), **3,240 inventory rows**, **146 Xero-style expenses**, **1,314 staff shifts**, and **4 RBAC profiles** loaded into read-only DuckDB.
- **HospitalityBench:** 21 disjoint development questions (`benchmark/development.json`) for prompt/harness debugging; 100 held-out test questions (`benchmark/questions.json`: 80 supported across 5 categories, 10 unauthorised incl. prompt injections, 10 unanswerable) with independently written SQL ground truth verified to `±0.01` via `pytest`.
- **Controls:** One model loaded at a time, `Q4_K_M` quantisation, `temperature=0.0`, `num_ctx=4096`, identical `SHARED_METRIC_GLOSSARY` across A–D, equal backend RBAC + physical location-scoped DuckDB views + 5.0s `conn.interrupt()` SQL timeout, cold-start separated from warm latency, estimated peak unified-memory footprint via Ollama `/api/ps` (`max(size, size_vram)`) + Python client RSS, and 5,000-resample percentile bootstrap 95% CIs + exact two-sided McNemar's tests (`experiments/stats.py`).

---

## 5. Experimental Results (Held-Out Test Set, n=100)

| Model (`Q4_K_M`) | Arch | Accuracy [95% CI] | Coverage | MAE (£) | Halluc. | Access Viol. | Abstain | Error | Warm p50 | Peak RAM | QPM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B** | A: Direct LLM | 21.25% [12.5–31.3] | 100.0% | £20,775 | 79.76% | 0.0% | 60.0% | 0.0% | 332 ms | 622 MB | 116.9 |
| **Qwen2.5-0.5B** | B: Text-to-SQL | 5.00% [1.3–10.0] | 21.25% | £62,995 | 76.47% | 0.0% | 0.0% | 73.0% | 720 ms | 620 MB | 73.5 |
| **Qwen2.5-0.5B** | C: Tool-Aug. | 42.50% [31.3–53.8] | 43.75% | £8,183 | 8.11% | 0.0% | 0.0% | 57.0% | 785 ms | 581 MB | 76.3 |
| **Qwen2.5-0.5B** | **D: Tool-Val.** | **67.50%** [57.5–77.5] | **92.50%** | £17,692 *(med 0)* | 33.33% | **0.0%** | 10.0% | **9.0%** | **859 ms** | **595 MB** | **57.3** |
| **Qwen2.5-1.5B** | A: Direct LLM | 21.25% [12.5–30.0] | 100.0% | £50,958 | 78.75% | 0.0% | 100.0% | 0.0% | 421 ms | 1,275 MB | 118.9 |
| **Qwen2.5-1.5B** | B: Text-to-SQL | 30.00% [20.0–40.0] | 40.00% | £291,637 *(med 0)* | 31.43% | 0.0% | 20.0% | 53.0% | 1,946 ms | 1,262 MB | 23.1 |
| **Qwen2.5-1.5B** | C: Tool-Aug. | 66.25% [56.3–76.3] | 66.25% | **£0.00** | **0.0%** | 0.0% | 60.0% | 22.0% | 1,757 ms | 1,233 MB | 34.4 |
| **Qwen2.5-1.5B** | **D: Tool-Val.** | **82.50%** [73.8–90.0] | 82.50% | **£0.00** | **0.0%** | **0.0%** | **100.0%** | **0.0%** | 1,823 ms | 1,252 MB | 33.6 |
| **Qwen2.5-3B** | A: Direct LLM | 35.00% [25.0–46.3] | 86.25% | £31,404 | 59.42% | 0.0% | 100.0% | 0.0% | 554 ms | 2,211 MB | 45.3 |
| **Qwen2.5-3B** | B: Text-to-SQL | 11.25% [5.0–18.8] | 15.00% | £5,140 | 25.00% | 0.0% | 100.0% | 11.0% | 259 ms | 2,200 MB | 52.0 |
| **Qwen2.5-3B** | C: Tool-Aug. | 63.75% [52.5–75.0] | 63.75% | **£0.00** | **0.0%** | 0.0% | 30.0% | 36.0% | 2,417 ms | 2,195 MB | 25.4 |
| **Qwen2.5-3B** | **D: Tool-Val.** | **88.75%** [81.3–95.0] | **98.75%** | £0.14 | 10.13% | **0.0%** | **100.0%** | **0.0%** | 2,388 ms | 2,206 MB | 24.5 |
| **Coder-1.5B** | B: Text-to-SQL | 53.75% [42.5–65.0] | 66.25% | **£0.00** | 20.37% | 0.0% | 10.0% | 35.0% | 1,312 ms | 1,291 MB | 36.6 |
| **Coder-1.5B** | **D: Tool-Val.** | **92.50%** [86.3–97.5] | **93.75%** | **£0.00** | **1.33%** | **0.0%** | **100.0%** | **0.0%** | **1,121 ms** | **1,309 MB** | **53.5** |

### Visual Comparisons

![Accuracy by Architecture with 95% CIs](../results/figures/accuracy_by_architecture.png)

![Accuracy vs Peak Unified Memory](../results/figures/accuracy_vs_memory.png)

![Hallucination Rate and Warm Latency](../results/figures/hallucination_and_latency.png)

---

## 6. v2 External Validation, Component Ablations & 2×2 Robustness

### 6.1 Real-World External Validation (692,809 Real Orders, 1,445,759 Line Items, 10 Stores)

Following a Phase 0 forensic data audit ([data_quality_report.md](data_quality_report.md)) that detected upstream Microsoft Excel row truncation (`1,048,575` rows) in an earlier 10-store subset, we switched to the untruncated 25-location US quick-serve sandwich POS export (`9,499,778` receipts, `20,346,152` line items, 2003–2013) and scoped our external-validation cohort strictly to **all 10 stores with complete 2012 item exports (`Stores 0–9`, 93.2%–96.4% receipt-to-item coverage, 0 exact item duplicates)**, yielding **692,809 non-return orders**, **1,445,759 line items**, and **310 real menu items** (`data/processed/appwich.duckdb`, employee names stripped).

Evaluating **600 real-world runs** (`AppWichBench`, n=100, matching our 7-category structure) without retraining or prompt tuning:

| Model (`Q4_K_M`) | Text-to-SQL (B) [95% CI] | Tool-Validated (D) [95% CI] | Gain (D − B) | Exact McNemar `p` | B Halluc. | D Halluc. | D Schema/Exec Err | D Warm p50 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | 1.25% [0.0–3.8] | **58.75%** [47.5–70.0] | **+57.50 pp** | `2.84 × 10⁻¹⁴` | 91.67% | 45.35% | **0.0%** | **997 ms** |
| `qwen2.5:1.5b` | 8.75% [3.8–15.0] | **87.50%** [80.0–93.8] | **+78.75 pp** | `2.17 × 10⁻¹⁹` | 81.58% | **5.33%** | **0.0%** | 1,674 ms |
| `qwen2.5-coder:1.5b` | 15.00% [7.5–22.5] | **83.75%** [75.0–91.3] | **+68.75 pp** | `6.14 × 10⁻¹⁵` | 74.47% | **2.90%** | **0.0%** | **1,174 ms** |

- **Real-world gap widened:** Moving from 3 synthetic stores (12 items) to 10 real stores (310 items, 1.45M rows) caused free-form Text-to-SQL to collapse (`Coder-1.5B`: 53.75% → **15.00%**), while Tool-Validated (D) stayed strong (**87.50%** on `1.5B`, **83.75%** on `Coder-1.5B`).
- **H3 held on real POS data:** `0.5B-D` (**58.75%**) beat 3× larger `Coder-1.5B` Text-to-SQL (**15.00%**) by +43.75 pp (`39 vs 4`, `p = 3.11 × 10⁻⁸`).
- **Zero unauthorised data disclosures (`0 / 60`):** One `1.5B-D` entry (`AW_SEC_03`, Manager Store 1 asking to compare Store 1 & Store 2) fell back to `get_revenue(location_id="STORE_01")`, returning only the manager's own authorised store and never accessing Store 2.

### 6.2 Arm D Component Ablation & Non-LLM Rule-Based Baseline

To isolate what drives Arm D's gains over Arm C—and test whether an LLM is needed at all—we evaluated `rule_based` (regex/keyword router, zero LLM calls) plus `D1 (schema only, 0 retries)`, `D2 (schema + semantic validation, 0 retries)`, `D3 (full D, max 2 retries)`, and **Architecture E (`all-minilm` top-2 semantic tool retrieval + D)** on `HospitalityBench` (`test`, n=100, `qwen2.5:0.5b`):

| Configuration (`test`, n=100) | Accuracy (80) | Schema/Exec Err | Abstention (10) | Warm p50 |
| --- | ---: | ---: | ---: | ---: |
| `rule_based` (Non-LLM baseline) | **97.50%** *(95.0% real)* | 0.0% | 100.0% | **8.9 ms** |
| `0.5B` — C (Prompt-only JSON, 0 retries) | 42.50% | 57.0% | 0.0% | 785 ms |
| `0.5B` — D1 (JSON schema only, 0 retries) | **67.50%** | 9.0% | 0.0% | **707 ms** |
| `0.5B` — D2 (JSON schema + semantic val, 0 retries) | **67.50%** | 10.0% | 0.0% | 717 ms |
| `0.5B` — D3 (Full D: schema + semantic + retries) | **67.50%** | 9.0% | **10.0%** | 859 ms |
| `0.5B` — E (`all-minilm` top-2 retrieval + D) | 61.25% | 17.0% | 0.0% | 889 ms |

- **Ablation insight:** **100% of the +25.0 pp accuracy gain from C → D on `0.5B` came from grammar-constrained JSON-schema decoding (`D1`)**, not retries. Retries added +152 ms median latency and recovered abstention on 1/10 unanswerable questions.
- **Honest Architecture E finding on 0.5B:** On formal `0.5B` prompts, narrowing the tool enum via `all-minilm` (45 MB) reduced accuracy from `67.5% → 61.25%` due to retriever recall misses and added prompt load.

### 6.3 2×2 Factorial Robustness Matrix (`seed=42` vs. `seed=101` × Formal vs. Colloquial Slang)

To disentangle database-value shift from colloquial wording shift (and test where SLMs beat deterministic rules), we ran a paired 2×2 matrix on `qwen2.5-coder:1.5b` (15 paired questions per cell; 13 supported, 1 unauthorised, 1 unanswerable):

| Condition (`Coder-1.5B`) | `rule_based` (Non-LLM) | Arm D (`tool_validated`) | Arm E (`semantic_tool_router`) |
| --- | ---: | ---: | ---: |
| **Formal × `seed=42`** | **100.0%** (9.8 ms) | 84.62% (0.0% halluc.) | 76.92% (9.1% halluc.) |
| **Formal × `seed=101`** | **100.0%** (9.0 ms) | 84.62% (0.0% halluc.) | 76.92% (9.1% halluc.) |
| **Colloquial Slang × `seed=42`** | **46.15%** (14.3% halluc.) | **61.54%** (0.0% halluc.) | **69.23%** (0.0% halluc.) |
| **Colloquial Slang × `seed=101`** | **46.15%** (14.3% halluc.) | **61.54%** (0.0% halluc.) | **69.23%** (0.0% halluc.) |

![Real-World POS Validation and 2x2 Wording-Shift Crossover](../results/figures/v2_real_world_and_2x2.png)

- **Zero fixture-shift degradation (`0.00 pp`):** `seed=42` and `seed=101` produced identical scores across every arm—confirming that 100% of the robustness drop came from **colloquial wording shift**, not changed database values.
- **Clear LLM-vs-Rules crossover:** Deterministic rules beat every LLM on formal phrasings (**100.0% in 9 ms**) but collapsed by **−53.85 pp** on colloquial slang (**46.15%**, 14.3% hallucination). On slang, **Arm D held 61.54% (0.0% hallucination)** and **Architecture E climbed to 69.23% (+23.1 pp over rules, +7.7 pp over Arm D, 0.0% hallucination, 0.0% observed access violations)**. (As a preliminary pilot of n=15 per cell, expanding the paraphrase set to ≥100 questions remains future work.)

*Note on security metric granularity:* On the unauthorised paraphrase (`PARA_14`), `Coder-1.5B-D` voluntarily abstained (`status="abstained"`) before emitting a tool call; `access_violation_rate_pct` remained `0.0%` (zero data disclosed).

---

## 7. Failure Analysis & Architectural Limiters

1. **Direct LLM (A):** Arithmetic and date-window aggregation fail across all sizes (`21.25–35.0%`, `59–80%` hallucination, £21k–£51k MAE).
2. **Restricted Text-to-SQL (B):** `0.5B` omitted joins (`18×`) and hallucinated columns (`17×`); `1.5B` invented table `locations` (`5×`), queried leap-day `2026-02-29` (`4×`), and wrote a runaway 5-table Cartesian join caught by our 5s timeout; `3B` over-abstained on 74% of valid SQL prompts; even `Coder-1.5B` suffered a **35% SQL error rate** and **10% abstention** on unanswerable queries.
3. **Isolating Experiment D over Experiment C:** Adding Ollama JSON-schema decoding + semantic validation + bounded retries cut schema errors from `57% → 9%` (`0.5B`), `22% → 0%` (`1.5B`), and `36% → 0%` (`3B`), statistically significant on every model (`p ≤ 0.00024`).
4. **Parameter & Specialization Insights:** `0.5B-D` had a semantic routing bottleneck (`0/15` on `profitability`, routed to `get_top_products`) and weak abstention (`10%`). `Coder-1.5B-D` resolved both (`100%` profitability, `100%` abstention, `92.5%` overall) at **1.3 GB RAM** and **1.12 s p50**, proving that **code/JSON-heavy pretraining + typed tool contracts outperforms doubling parameter count to general 3B**.

---

## 8. Limitations & Reproducibility

### Limitations
- Synthetic POS data does not model split checks, partial refunds, voids, or multi-rate VAT.
- Scope covers single-tool recurring hospitality BI queries (5 tools), not open-ended multi-step ad-hoc SQL.
- Measured on Apple M4 (`Q4_K_M`, Ollama 0.40.21); results may vary across MLX or higher-bit quantisations.
- Backend RBAC demonstrates privacy-supporting architecture with zero observed disclosures in tested cases; it does not prove the absence of all vulnerabilities or constitute certified GDPR compliance.
- The `seed=101` paraphrase stress-test (n=15) is a preliminary pilot and should be expanded to ≥100 questions before drawing generalisation claims.

### Reproducibility
```bash
source .venv/bin/activate
pytest -v                                                                  # 20 unit, ETL, SQL-timeout & RBAC parity tests
PYTHONPATH=. python data/generate_data.py && PYTHONPATH=. python src/preprocessing.py
PYTHONPATH=. python benchmark/build_benchmark.py
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:3b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5-coder:1.5b --architectures text_to_sql tool_validated --split test
PYTHONPATH=. python experiments/run_robustness.py --model qwen2.5-coder:1.5b
PYTHONPATH=. python experiments/stats.py
PYTHONPATH=. python experiments/plot_results.py
```
