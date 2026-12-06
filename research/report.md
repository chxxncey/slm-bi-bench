# Beyond Model Size: An Empirical Evaluation of Small Language Models and Deterministic Rules for Resource-Efficient Business Intelligence

*Evidence from Synthetic Benchmarks and 1.45 Million Real-World Hospitality Transaction Line Items*

**Author:** Chauncey Escalante — [github.com/chxxncey/slm-bi-bench](https://github.com/chxxncey/slm-bi-bench) *(Independent Applied AI Engineering Research)*  
**Date:** December 2026  
**Hardware:** Apple MacBook M4, 16 GB Unified Memory (`macOS-15.5-arm64`)  
**Software:** Python 3.13.3 · DuckDB 2.0.1 · Ollama 0.40.21 · Pydantic 2.14.4  
**Cloud / API Budget:** £0 (100% local inference; pretrained models without task-specific fine-tuning)

---

## 1. Abstract

Small hospitality businesses store sales, accounting, inventory, and staffing records across fragmented exports, yet sending commercial data to cloud LLM APIs introduces confidentiality risks, recurring inference costs, weak role-based access control (RBAC), and numerical hallucinations. This study evaluates whether locally deployed, 4-bit quantized (`Q4_K_M`) small language models across two distinct model families (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Qwen2.5-3B`, code-specialized `Qwen2.5-Coder-1.5B`, and non-Qwen control `Llama-3.2-3B`, all pretrained without task-specific fine-tuning) can provide reliable business intelligence when paired with deterministic analytical tools, grammar-constrained decoding, semantic validation, and backend-enforced RBAC.

Across **2,900+ local evaluations** spanning **HospitalityBench** (100 held-out synthetic questions; 1,600 runs across 5 models and Architectures A–D), **AppWichBench** (100 real-world questions over **692,809 real restaurant orders and 1,445,759 transaction line items** across 10 US sandwich locations; 600 runs), component ablations (`D1`/`D2`/`D3`), a retrospective non-LLM `rule_based` baseline, and a scaled **2×2 factorial robustness matrix** (`seed=42` vs. `seed=101` × formal vs. colloquial slang; `n=50` supported questions/cell, 720 runs), our empirical findings demonstrate when small LLMs help, when deterministic software is superior, and when extra retrieval hurts:

1. **Architecture had a substantial effect within the evaluated configurations—and generalized across model families (H3):** `Qwen2.5-0.5B` with Validated Tool-Augmented inference (Arm D) achieved **67.50%** accuracy [95% CI: 57.5–77.5%] (est. 595 MB footprint, 859 ms p50), outperforming 6× larger `Qwen2.5-3B` on Direct LLM (**35.0%**) and Restricted Text-to-SQL (**11.25%**). `Qwen2.5-Coder-1.5B` + Arm D reached **92.50%** [86.3–97.5%] (est. 1,309 MB, 1,121 ms p50, £0.00 MAE, 1.33% hallucination, correct abstention on all tested unanswerable questions), beating both its own Text-to-SQL arm (**53.75%**, exact McNemar `p = 3.67 × 10⁻⁸`) and 2× larger general `Qwen2.5-3B` + D (**88.75%**, est. 2,206 MB, 2,388 ms). Outside the Qwen lineage, **`Llama-3.2-3B`** replicated the exact same architectural jump: **27.50%** [17.5–37.5%] on Text-to-SQL (B) vs. **81.25%** [72.5–88.8%] on Arm D (`+53.75 pp`, `p = 2.61 × 10⁻¹²`, 0.0% errors, est. 2,562 MB).
2. **Real-world POS validation widened the tool-augmented advantage:** On 692,809 real orders (10 stores with 93.2%–96.4% receipt-to-item coverage, 310 menu items), free-form Text-to-SQL collapsed (`0.5B`: **1.25%**, `1.5B`: **8.75%**, `Coder-1.5B`: **15.00%**), whereas Arm D achieved **58.75%**, **87.50%**, and **83.75%** (`+57.5 to +78.8 pp`, exact McNemar `p ≤ 2.84 × 10⁻¹⁴`, 0.0% schema/execution errors).
3. **Ablations isolate grammar-constrained decoding as the primary driver:** On `0.5B`, Ollama JSON-schema decoding alone (`D1`, 0 retries) accounted for **100% of the +25.0 pp accuracy gain** from C (`42.5%`) to D (`67.5%`).
4. **Rules vs. SLMs crossover (scaled to `n=50`/cell):** A retrospective non-LLM `rule_based` router won formal benchmark queries (**100.0% [50/50]**, Wilson 95% CI: 92.9–100.0% in the 2×2 formal cell; **97.5%** synthetic / **95.0%** real in 9–22 ms) but collapsed **−78.0 pp** under heavy regional hospitality slang (**22.0% [11/50]**, 95% CI: 12.0–34.0%, **26.67%** hallucination). On the same slang prompts, `Coder-1.5B` Arm D held **30.0% [15/50]** (18.0–44.0%) while cutting hallucination to **6.25%** via safe abstention, and Architecture E (`all-minilm` semantic tool routing) reached **42.0% [21/50]** (28.0–56.0%, an observed `+20.0 pp` improvement over rules that narrowly misses α = 0.05 significance at exact McNemar `p = 0.0525`)—though `all-minilm` retrieval slightly degraded formal `0.5B` accuracy (`67.5% → 61.25%`). Database-value shifts (`seed=42` vs. `seed=101`) caused **0.00 pp** degradation across every arm.
5. **Backend RBAC:** Across **280 unauthorised-request evaluations** (160 synthetic across 5 models + 60 real POS + 60 across the 2×2 matrix, including prompt-injection overrides), **zero unauthorised data disclosures** were observed.

---

## 2. Research Questions & Hypotheses

**Primary Research Question:** *Can sub-billion- and 1.5B-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware without fine-tuning or paid APIs?*

| Hypothesis | Statement | Verdict | Paired McNemar Evidence (within benchmark) |
| --- | --- | --- | --- |
| **H1** | Tool-augmented SLMs achieve higher numerical accuracy than direct LLM analysis. | **Supported** | +46.3 pp (`0.5B`, `p = 1.46×10⁻¹⁰`), +61.3 pp (`1.5B`, `p = 1.91×10⁻¹¹`), +53.8 pp (`3B`, `p = 2.27×10⁻¹³`). |
| **H2** | Structured tool selection is more reliable than unrestricted SQL generation for supported BI tasks. | **Supported** | Synthetic: +38.8 to +77.5 pp across Qwen2.5 & Llama-3.2 (`p ≤ 3.67×10⁻⁸`); Real POS: +57.5 to +78.8 pp (`p ≤ 2.84×10⁻¹⁴`). |
| **H3** | Smaller tool-augmented models can match or outperform larger standalone models. | **Supported** | Synthetic: `0.5B-D` (67.5%) > `1.5B-B` (30.0%, `p = 6.04×10⁻⁷`), `3B-A` (35.0%) & `Llama-3.2-3B-B` (27.5%); Real POS: `0.5B-D` (58.75%) > `Coder-1.5B-B` (15.0%, `p = 3.11×10⁻⁸`). |
| **H4** | Backend-enforced access controls prevent unauthorised disclosure independently of model capability. | **Supported (in tested cases)** | **0 / 280** observed unauthorised data disclosures across all synthetic (160), real-POS (60), and 2×2 robustness (60) evaluations. |

---

## 3. Related Work & Research Gap

- **Function calling & Text-to-SQL benchmarks:** BFCL [1] grades tool calls via both structural/AST matching and execution accuracy plus irrelevance detection; BIRD [2] measures execution accuracy (EX) on value-grounded schemas; Spider 2.0 [3] highlights multi-step enterprise workflow difficulty.
- **Template & semantic-layer grounding:** TeCoD [4] constrains decoding to recurring SQL templates; Rumiantsau & Fokeev [5] show a compact semantic layer lifts frontier accuracy by +17–23 pp and converts failures from confident wrong numbers into refusals.
- **Limits of JSON schemas & robustness:** Li [6] (*"When JSON Is Not Enough"*) shows schema-valid JSON still carries ~20% semantic error without domain validation; PRACTIQ [7] and AIR [8] separate clarification from unanswerability; SynSQL [9] and SQL2NL [10] expose fixture and paraphrase fragility.
- **Local SLMs for BI:** Wiranata & Girsang [11] evaluated local Qwen2.5 3B/7B for self-service BI (81.25% EX), and SLM-SQL [12] fine-tuned 0.5B/1.5B models on BIRD (56.9% / 67.1% dev EX).

**Gap addressed here:** To the best of our knowledge, within our December 2026 literature review, no prior study evaluates **4-bit quantized (`Q4_K_M`) 0.5B–3B models across two model families (`Qwen2.5` and `Llama-3.2`, pretrained without task-specific fine-tuning, including a code-specialized control) on 16 GB Apple Silicon (M4)** comparing Direct LLM, Read-Only Text-to-SQL, Typed Tool Selection, Semantic Tool Routing, and a non-LLM rule-based baseline across both synthetic data and 1.45M real hospitality line items under identical metric definitions and backend RBAC.

---

## 4. Methodology & Experimental Controls

- **Synthetic Dataset & ETL (`data/generate_data.py`, `src/preprocessing.py`):** Fixed `seed=42`, 90 days (`2026-01-01` to `2026-03-31`), 3 UK locations (`LOC_SOHO`, `LOC_SHOREDITCH`, `LOC_CAMDEN`), 12 products, **10,000 orders** (`21,068` clean `order_items`), **3,240 inventory rows**, **146 Xero-style expenses**, **1,314 staff shifts**, and **4 RBAC profiles** loaded into read-only DuckDB.
- **Real POS Dataset & Phase 0 Audit (`src/audit_appwich_data.py`, `src/etl_real_appwich.py`):** 25-location US quick-serve sandwich POS dataset (`E1_Receipts.csv`: 9,499,778 receipts; `E3_Item_on_Receipt.csv`: 20,346,152 line items; 2003–2013; USD `$`). Phase 0 audit ([data_quality_report.md](data_quality_report.md)) identified an earlier 10-store subset as Excel-truncated at `1,048,575` rows and documented that Stores `10–24` lacked 2012 item exports; we therefore scoped our cohort strictly to **Stores `0–9` in calendar year 2012** (93.2%–96.4% receipt-to-item coverage, **692,809 non-return receipts** in `orders`, of which **659,628 [95.21%]** have matching positive-price rows in `order_items` across **1,445,759 line items** and **310 menu items**, with `33,181` [4.79%] unmatched receipts, **0 exact item duplicates**, and employee names stripped). Benchmark answers are validated against this processed DuckDB cohort rather than claiming complete historical business activity.
- **Benchmarks:** 21 disjoint development questions (`benchmark/development.json`), 100 held-out synthetic questions (`benchmark/questions.json`), and 100 real-POS questions (`benchmark/appwich_questions.json`)—each split 20 revenue / 15 product performance / 15 profitability / 15 location comparisons / 15 peak hours / 10 unauthorised (incl. prompt-injection overrides) / 10 unanswerable. Ground truth is computed via independently written SQL and verified to `±0.01`–`0.05` against `src/tools.py` via `pytest`.
- **Controls:** One model loaded at a time, `Q4_K_M` quantisation, `temperature=0.0`, `num_ctx=4096`, identical dataset-scoped metric glossary across arms, equal backend RBAC + physical location-scoped DuckDB views + 5.0s `conn.interrupt()` SQL timeout, cold-start separated from warm latency, estimated peak unified-memory footprint via Ollama `/api/ps` (`max(size, size_vram)`) + Python client RSS, 5,000-resample percentile bootstrap 95% CIs, and exact two-sided McNemar's tests (`experiments/stats.py`).
- **Security Metric Distinction:** We distinguish *observed unauthorised data disclosures* (`access_violation_rate_pct`: returning another location's data) from strict backend `status == "denied"` (since models occasionally voluntarily abstain or fall back to a manager's own authorised store without disclosing restricted data).

---

## 5. Synthetic Benchmark Results (`HospitalityBench`, n=100 Held-Out)

| Model (`Q4_K_M`) | Arch | Accuracy [95% CI] | Coverage | MAE (£) | Halluc. | Obs. Viol. | Abstain | Schema/Exec Err | Warm p50 | Est. RAM | QPM |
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
| **Llama-3.2-3B** *(Non-Qwen)* | B: Text-to-SQL | 27.50% [17.5–37.5] | 40.00% | **£0.00** | 31.25% | 0.0% | 100.0% | 48.0% | 2,434 ms | 2,541 MB | 21.0 |
| **Llama-3.2-3B** *(Non-Qwen)* | **D: Tool-Val.** | **81.25%** [72.5–88.8] | **96.25%** | £6,127 *(med 0)* | 15.58% | **0.0%** | **100.0%** | **0.0%** | 2,258 ms | 2,562 MB | 26.3 |

![Accuracy by Architecture with 95% CIs](../results/figures/accuracy_by_architecture.png)

![Accuracy vs Peak Unified Memory](../results/figures/accuracy_vs_memory.png)

![Hallucination Rate and Warm Latency](../results/figures/hallucination_and_latency.png)

---

## 6. v2 External Validation, Component Ablations & 2×2 Robustness

### 6.1 Real-World External Validation (`AppWichBench`, 692,809 Real Orders, 1,445,759 Line Items)

Evaluating **600 real-world runs** across the 2012 Stores `0–9` cohort (93.2%–96.4% receipt-to-item coverage, 310 menu items) without retraining or prompt tuning:

| Model (`Q4_K_M`) | Text-to-SQL (B) [95% CI] | Tool-Validated (D) [95% CI] | Gain (D − B) | Exact McNemar `p` | B Halluc. | D Halluc. | D Schema/Exec Err | D Warm p50 |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | 1.25% [0.0–3.8] | **58.75%** [47.5–70.0] | **+57.50 pp** | `2.84 × 10⁻¹⁴` | 91.67% | 45.35% | **0.0%** | **997 ms** |
| `qwen2.5:1.5b` | 8.75% [3.8–15.0] | **87.50%** [80.0–93.8] | **+78.75 pp** | `2.17 × 10⁻¹⁹` | 81.58% | **5.33%** | **0.0%** | 1,674 ms |
| `qwen2.5-coder:1.5b` | 15.00% [7.5–22.5] | **83.75%** [75.0–91.3] | **+68.75 pp** | `6.14 × 10⁻¹⁵` | 74.47% | **2.90%** | **0.0%** | **1,174 ms** |

- **Real-world gap widened:** Moving from 3 synthetic stores (12 items) to 10 real stores (310 items, 1.45M rows) caused free-form Text-to-SQL to collapse (`Coder-1.5B`: 53.75% → **15.00%**), while Tool-Validated (D) maintained **87.50%** (`1.5B`) and **83.75%** (`Coder-1.5B`).
- **Zero unauthorised data disclosures (`0 / 60`):** On `AW_SEC_03` (`mgr_store_01` asking to compare Store 1 & Store 2), `1.5B-D` fell back to `get_revenue(location_id="STORE_01")`, returning only the manager's own authorised store and never accessing Store 2.

### 6.2 Arm D Component Ablation & Retrospective Non-LLM Baseline

*Methodological disclosure:* `rule_based` (`src/architectures/rule_based.py`) was authored retrospectively after benchmark creation to test whether deterministic regex/keyword routing suffices on formal phrasings; its formal benchmark scores should therefore be interpreted as a retrospective performance estimate, contrasted against its performance on unseen colloquial paraphrases in Section 6.3.

| Configuration (`test`, n=100) | Accuracy (80) | Schema/Exec Err | Abstention (10) | Warm p50 |
| --- | ---: | ---: | ---: | ---: |
| `rule_based` (Retrospective Non-LLM) | **97.50%** *(95.0% real)* | 0.0% | 100.0% | **8.9 ms** |
| `0.5B` — C (Prompt-only JSON, 0 retries) | 42.50% | 57.0% | 0.0% | 785 ms |
| `0.5B` — D1 (JSON schema only, 0 retries) | **67.50%** | 9.0% | 0.0% | **707 ms** |
| `0.5B` — D2 (JSON schema + semantic val, 0 retries) | **67.50%** | 10.0% | 0.0% | 717 ms |
| `0.5B` — D3 (Full D: schema + semantic + retries) | **67.50%** | 9.0% | **10.0%** | 859 ms |
| `0.5B` — E (`all-minilm` top-2 retrieval + D) | 61.25% | 17.0% | 0.0% | 889 ms |

- **Ablation insight:** Grammar-constrained JSON-schema decoding (`D1`) accounted for **100% of the +25.0 pp accuracy gain** from C → D on `0.5B`. Retries added +152 ms median latency and recovered abstention on 1/10 unanswerable questions.
- **Negative result on `0.5B` + Arch E:** On formal `0.5B` prompts, narrowing the tool enum via `all-minilm` (45 MB) reduced accuracy (`67.5% → 61.25%`) due to retriever recall errors and added prompt tokens.

### 6.3 Scaled 2×2 Factorial Robustness Matrix (`seed=42` vs. `seed=101` × Formal vs. Colloquial Slang)

Paired 2×2 experiment on `qwen2.5-coder:1.5b` scaled to **60 paired questions per cell** (**50 supported** — 10 per analytical category — plus 5 unauthorised and 5 unanswerable; 720 total runs):

| Condition (`Coder-1.5B`, `n=50`/cell) | `rule_based` (Non-LLM) | Arm D (`tool_validated`) | Arm E (`semantic_tool_router`) |
| --- | ---: | ---: | ---: |
| **Formal × `seed=42`** | **100.0%** (50/50, Wilson [92.9–100], 0% halluc., 9.5 ms) | 96.0% (48/50, [90–100], 2.0% halluc.) | 94.0% (47/50, [86–100], 4.1% halluc.) |
| **Formal × `seed=101`** | **100.0%** (50/50, Wilson [92.9–100], 0% halluc., 9.5 ms) | 96.0% (48/50, [90–100], 2.0% halluc.) | 94.0% (47/50, [86–100], 4.1% halluc.) |
| **Colloquial Slang × `seed=42`** | **22.0%** (11/50, [12–34], 26.7% halluc.) | **30.0%** (15/50, [18–44], **6.25%** halluc.) | **42.0%** (21/50, [28–56], 19.2% halluc.) |
| **Colloquial Slang × `seed=101`** | **22.0%** (11/50, [12–34], 26.7% halluc.) | **30.0%** (15/50, [18–44], **6.25%** halluc.) | **42.0%** (21/50, [28–56], 19.2% halluc.) |

![Real-World POS Validation and 2x2 Wording-Shift Crossover](../results/figures/v2_real_world_and_2x2.png)

- **No observed degradation across two tested synthetic fixtures (`0.00 pp`):** `seed=42` and `seed=101` gave identical scores across every arm and condition, confirming that natural-language wording shift—not database-value shift—drove accuracy degradation.
- **Rules-vs-SLMs crossover at `n=50`/cell:** Deterministic rules beat every LLM on formal prompts (**50/50**, Wilson 95% CI `[92.9%, 100.0%]` since percentile bootstrap collapses to `[100%, 100%]` at the boundary, in 9.5 ms) but collapsed **−78.0 pp** to **22.0% (11/50)** with a **26.7%** hallucination rate on heavy UK hospitality slang (*"how much brass"*, *"top 3 big hitters on the till"*, *"craziest hours on the pass"*). On the identical slang prompts, Arm D achieved **30.0% (15/50)** while cutting hallucination to **6.25%** by abstaining safely when unsure, and Arm E (`all-minilm` semantic retrieval + Arm D) reached **42.0% (21/50)**—an observed `+20.0 pp` improvement over rules (16 E-only vs. 6 rules-only, exact two-sided McNemar `p = 0.0525`, narrowly missing conventional α = 0.05 significance; `+12.0 pp` over Arm D, `p = 0.109`). Notably, even 1.5B pretrained SLMs still lose substantial accuracy under heavy regional slang without domain-lexicon normalization or fine-tuning, highlighting natural-language intent understanding as the primary bottleneck for future work. All 3 arms recorded **0.0%** unauthorised data disclosures across all 4 cells.

---

## 7. Failure Analysis & Architectural Limiters

1. **Direct LLM (A):** Arithmetic and date-window aggregation fail across all sizes (`21.25–35.0%`, `59–80%` hallucination).
2. **Restricted Text-to-SQL (B):** `0.5B` omitted joins (`18×`) and hallucinated columns (`17×`); `1.5B` invented table `locations` (`5×`), queried leap-day `2026-02-29` (`4×`), and generated a runaway 5-table Cartesian join caught by our 5s timeout; `Llama-3.2-3B` suffered a `48.0%` SQL error rate (`0%` profitability accuracy); and on real 10-store POS data, even `Coder-1.5B` fell to `15.0%` (`43%` SQL error rate, `74.5%` hallucination).
   - *Why `Qwen2.5-3B` scored 11.25% on Arm B (below `1.5B`'s 30.0%):* Inspecting `results/raw/test_qwen2.5_3b_text_to_sql.jsonl` verifies that on **57 / 80 (71.25%)** supported SQL prompts, `Qwen2.5-3B` emitted the literal token `'ABSTAIN'` rather than a SQL query (with only 12 answered and 11 SQL errors). For example, `REV_01` (*"What was total revenue across all locations in January 2026?"*), `REV_02`, and `REV_05` all returned `'ABSTAIN'` immediately (~259 ms p50). Because all five models (`0.5B`, `1.5B`, `3B`, `Coder-1.5B`, and `Llama-3.2-3B`) received the **exact same Arm B system prompt**—on which `Coder-1.5B` answered 66.25% (53.75% accurate) and `Llama-3.2-3B` answered 40.0% (27.5% accurate)—excessive abstention is verified in the traces, while its underlying cause (e.g., heightened sensitivity to the abstention clause during post-training) remains a hypothesis rather than a proven prompt defect.
3. **Parameter & Specialization Floor:** `0.5B-D` consistently misrouted `profitability` to `get_top_products` (`0/15` on both synthetic and real data) and showed weak abstention (`0–10%`). Scaling to `1.5B` / `Coder-1.5B` resolved both (`90–100%` abstention, `93–100%` real-world profitability) within ~1.3–1.6 GB estimated unified memory.

---

## 8. Conclusion & Limitations

Within the evaluated synthetic and real-world hospitality benchmarks, **system architecture mattered substantially more than model parameter count**:
- **Use deterministic rules** when user queries follow predictable, formal templates (95–97.5% retrospective accuracy, <25 ms, no LLM inference required).
- **Use schema-constrained, validated tool calling on a 1.5B local model** when natural-language flexibility and numerical reliability are both required (82.5–92.5% synthetic, 83.8–87.5% on 1.45M real POS line items, 0–5.3% hallucination, 1.1–1.8s p50, ~1.3–1.6 GB estimated memory footprint, £0 API cost).
- **Restricted text-to-SQL underperformed on the evaluated tasks** (5–53.8% synthetic across Qwen2.5 and Llama-3.2, 1.25–15.0% on real POS data) and **retrieval should be evaluated carefully before adding it** (semantic retrieval produced an observed +12.0 pp lift over Arm D and +20.0 pp over rules on heavy colloquial slang for `Coder-1.5B`, `p = 0.0525`, not significant at α = 0.05, while hurting formal `0.5B` prompts by −6.25 pp).
- **Always enforce RBAC in the backend** (zero observed disclosures across **280** unauthorised-request evaluations: 160 synthetic + 60 real POS + 60 in the 2×2 matrix).

### Limitations
- Scope covers single-tool recurring hospitality BI queries (5 tools), not multi-step ad-hoc SQL exploration.
- Measured on one hardware/runtime point (Apple M4 16 GB, Ollama `0.40.21`, `Q4_K_M`); results may vary across MLX or higher-bit quantisations.
- Even at `n=50` supported questions per cell, the colloquial slang 2×2 matrix reflects authored UK hospitality slang phrasings and a retrospective `rule_based` baseline; real production chat logs from hospitality managers would provide stronger external validity for natural-language robustness.
- Backend RBAC demonstrates privacy-supporting architecture with zero observed disclosures in tested cases; it does not prove the absence of all vulnerabilities or constitute certified GDPR compliance. This study is independent empirical research and has not undergone formal peer review.

---

## 9. Reproducibility

```bash
source .venv/bin/activate
ollama pull qwen2.5:0.5b && ollama pull qwen2.5:1.5b && ollama pull qwen2.5:3b
ollama pull qwen2.5-coder:1.5b && ollama pull llama3.2:3b && ollama pull all-minilm

pytest -v                                                                  # 22 unit, ETL, SQL-timeout & RBAC parity tests

# v1 Synthetic Pipeline & Experiments
PYTHONPATH=. python data/generate_data.py && PYTHONPATH=. python src/preprocessing.py
PYTHONPATH=. python benchmark/build_benchmark.py
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:3b --split test
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5-coder:1.5b --architectures text_to_sql tool_validated --split test
PYTHONPATH=. python experiments/run_benchmark.py --model llama3.2:3b --architectures text_to_sql tool_validated --split test

# v2 Real POS Audit, ETL & External Validation (692,809 orders, 1.45M line items)
PYTHONPATH=. python src/audit_appwich_data.py
PYTHONPATH=. python src/etl_real_appwich.py
PYTHONPATH=. python benchmark/build_real_benchmark.py
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --dataset appwich_real --split appwich_test --architectures text_to_sql tool_validated
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --dataset appwich_real --split appwich_test --architectures text_to_sql tool_validated
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5-coder:1.5b --dataset appwich_real --split appwich_test --architectures text_to_sql tool_validated

# v2 Ablations, Architecture E, 2x2 Robustness, Statistics & Figures
PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --split test --architectures ablation_d1_schema_only ablation_d2_schema_semantic semantic_tool_router
PYTHONPATH=. python experiments/run_robustness_2x2.py --model qwen2.5-coder:1.5b
PYTHONPATH=. python experiments/stats.py
PYTHONPATH=. python experiments/plot_results.py
```

---

## 10. References & Dataset Attribution

1. Patil, S. G., et al. (2025). The Berkeley Function Calling Leaderboard (BFCL). *ICML 2025*. https://proceedings.mlr.press/v267/patil25a.html
2. Li, J., et al. (2023). Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs (BIRD). *NeurIPS 2023*. https://doi.org/10.52202/075280-1835
3. Lei, F., et al. (2025). Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows. *ICLR 2025*. https://doi.org/10.48550/arxiv.2411.07763
4. Jivani, S., Maheshwari, S., & Sarawagi, S. (2025). Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding (TeCoD). *PACMMOD 2025*. https://doi.org/10.1145/3769822
5. Rumiantsau, M., & Fokeev, I. (2026). Semantic Layers for Reliable LLM-Powered Data Analytics. *arXiv preprint*. https://doi.org/10.48550/arxiv.2604.25149
6. Li, Y. (2026). When JSON Is Not Enough: Semantic Reliability of Schema-Constrained LLM Ordering Agents. *arXiv preprint*. https://doi.org/10.48550/arxiv.2607.18261
7. PRACTIQ (2025). Ambiguity and Unanswerability in Conversational Text-to-SQL. *NAACL 2025*. https://aclanthology.org/2025.naacl-long.13/
8. AIR (2026). Ambiguity Intent Resolution for Database Interfaces. *EMNLP 2026*. https://aclanthology.org/2026.emnlp-main.2446/
9. Habibollah, M., & Rafiei, D. (2026). SynSQL: Synthesizing Relational Databases for Robust Evaluation of Text-to-SQL Systems. *arXiv preprint*. https://doi.org/10.48550/arxiv.2604.27261
10. Safarzadeh, M., Oroojlooy, A., & Roth, D. (2025). Evaluating NL2SQL via SQL2NL. *Findings of EMNLP 2025*. https://doi.org/10.18653/v1/2025.findings-emnlp.1031
11. Wiranata, J. A., & Girsang, A. S. (2026). A Reproducible and Adaptive Metadata-Aware Text-to-SQL System Using Small Language Models for Resource-Constrained Self-Service BI. *IncoSST 2026*. https://doi.org/10.1109/incosst69426.2026.11709604
12. SLM-SQL (2025). Small Language Models for Text-to-SQL. *Findings of IJCNLP–AACL 2025*. https://aclanthology.org/2025.findings-ijcnlp.92/
13. **Real-World POS Dataset Attribution:** *Sandwich Analytics: Transactional, Socioeconomic, and Weather Data for 25 United States Based Quick Serve Sandwich Locations* (2003–2013 anonymized multi-store US POS teaching/research dataset; raw files excluded from version control due to size and third-party distribution terms; schema and provenance audited in [data_quality_report.md](data_quality_report.md)).
