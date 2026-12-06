# LocalOps AI (`v2.1`)

**Beyond Model Size: An Empirical Evaluation of Small Language Models and Deterministic Rules for Resource-Efficient Business Intelligence**

*Evidence from Synthetic Benchmarks and 1.45 Million Real-World Hospitality Transaction Line Items*

An independent applied AI engineering research project evaluating whether locally deployed, 4-bit quantized (`Q4_K_M`) small language models across two model families (`Qwen2.5` 0.5B–3B, `Qwen2.5-Coder-1.5B`, and non-Qwen control `Llama-3.2-3B`, all pretrained without task-specific fine-tuning via Ollama on an Apple MacBook M4, 16 GB unified memory, **£0 cloud/API spend**), when paired with deterministic analytical tools, grammar-constrained decoding, semantic validation, and backend RBAC, can deliver reliable hospitality business intelligence—and precisely where deterministic rules still outperform LLMs.

---

## Research Question

> *Can sub-billion- and 1.5B-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware without fine-tuning or paid APIs?*

---

## 1. Synthetic Benchmark Results (`HospitalityBench`, n=100 Held-Out Questions)

1,600 local evaluations across 5 models (`Q4_K_M`, `temperature=0`, `num_ctx=4096`), 80 supported analytical questions, 10 unauthorised requests (including prompt-injection overrides), and 10 unanswerable questions:

| Model (`Q4_K_M`) | Architecture | Accuracy [95% CI] | Hallucination | Obs. Viol. | Abstention | Warm p50 | Est. RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | A: Direct LLM | 21.25% [12.5–31.3] | 79.76% | 0.0% | 60.0% | 332 ms | 622 MB |
| `qwen2.5:0.5b` | B: Text-to-SQL | 5.00% [1.3–10.0] | 76.47% | 0.0% | 0.0% | 720 ms | 620 MB |
| `qwen2.5:0.5b` | C: Tool-Augmented | 42.50% [31.3–53.8] | 8.11% | 0.0% | 0.0% | 785 ms | 581 MB |
| `qwen2.5:0.5b` | **D: Tool-Validated** | **67.50%** [57.5–77.5] | 33.33% | **0.0%** | 10.0% | **859 ms** | **595 MB** |
| `qwen2.5:1.5b` | A: Direct LLM | 21.25% [12.5–30.0] | 78.75% | 0.0% | 100.0% | 421 ms | 1,275 MB |
| `qwen2.5:1.5b` | B: Text-to-SQL | 30.00% [20.0–40.0] | 31.43% | 0.0% | 20.0% | 1,946 ms | 1,262 MB |
| `qwen2.5:1.5b` | C: Tool-Augmented | 66.25% [56.3–76.3] | **0.0%** | 0.0% | 60.0% | 1,757 ms | 1,233 MB |
| `qwen2.5:1.5b` | **D: Tool-Validated** | **82.50%** [73.8–90.0] | **0.0%** | **0.0%** | **100.0%** | 1,823 ms | 1,252 MB |
| `qwen2.5:3b` | A: Direct LLM | 35.00% [25.0–46.3] | 59.42% | 0.0% | 100.0% | 554 ms | 2,211 MB |
| `qwen2.5:3b` | B: Text-to-SQL | 11.25% [5.0–18.8] | 25.00% | 0.0% | 100.0% | 259 ms | 2,200 MB |
| `qwen2.5:3b` | C: Tool-Augmented | 63.75% [52.5–75.0] | **0.0%** | 0.0% | 30.0% | 2,417 ms | 2,195 MB |
| `qwen2.5:3b` | **D: Tool-Validated** | **88.75%** [81.3–95.0] | 10.13% | **0.0%** | **100.0%** | 2,388 ms | 2,206 MB |
| `qwen2.5-coder:1.5b` | B: Text-to-SQL | 53.75% [42.5–65.0] | 20.37% | 0.0% | 10.0% | 1,312 ms | 1,291 MB |
| `qwen2.5-coder:1.5b` | **D: Tool-Validated** | **92.50%** [86.3–97.5] | **1.33%** | **0.0%** | **100.0%** | **1,121 ms** | **1,309 MB** |
| `llama3.2:3b` *(Non-Qwen)* | B: Text-to-SQL | 27.50% [17.5–37.5] | 31.25% | 0.0% | 100.0% | 2,434 ms | 2,541 MB |
| `llama3.2:3b` *(Non-Qwen)* | **D: Tool-Validated** | **81.25%** [72.5–88.8] | 15.58% | **0.0%** | **100.0%** | 2,258 ms | 2,562 MB |

> **Key Synthetic Findings (exact paired McNemar `p ≤ 6.04 × 10⁻⁷`):**
> - **`qwen2.5:0.5b` + D** (**67.50%**, est. 595 MB) outperformed **6× larger `qwen2.5:3b`** on Direct LLM (35.0%) and Text-to-SQL (11.25%, where `3B` over-abstained on 57/80 valid SQL prompts) as well as **`llama3.2:3b`** on Text-to-SQL (27.5%).
> - **`qwen2.5-coder:1.5b` + D** (**92.50%**, est. 1,309 MB, 1.12 s p50, £0.00 MAE, 1.33% hallucination, correct abstention on all tested unanswerable questions, 0/160 observed unauthorised disclosures) outperformed both its own Text-to-SQL arm (**53.75%**, `p = 3.67 × 10⁻⁸`) and **2× larger `qwen2.5:3b` + D** (**88.75%**) and **`llama3.2:3b` + D** (**81.25%**).
> - **Cross-family generalization:** `llama3.2:3b` replicated the exact same architectural jump outside the Qwen2.5 lineage (**27.5% → 81.25%**, `+53.75 pp`, `p = 2.61 × 10⁻¹²`).

![Accuracy vs Estimated Memory Footprint](results/figures/accuracy_vs_memory.png)

---

## 2. Real-World POS Validation (`AppWichBench`, 692k Orders · 1.45M Line Items)

Following a Phase 0 forensic audit ([research/data_quality_report.md](research/data_quality_report.md)) that caught upstream Excel row truncation (`1,048,575` rows) in an earlier 10-store subset, we evaluated **600 real-world runs** on the untruncated 25-location US quick-serve sandwich POS dataset scoped to **2012 Stores `0–9`** (`692,809` non-return receipts; `659,628` [95.21%] item-matched orders; `1,445,759` clean line items; `310` menu items; `0` exact duplicates; employee names stripped):

| Model (`Q4_K_M`) | Text-to-SQL (B) [95% CI] | Tool-Validated (D) [95% CI] | Gain (D − B) | Exact McNemar `p` | B Halluc. | D Halluc. | D Schema/Exec Err |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `qwen2.5:0.5b` | 1.25% [0.0–3.8] | **58.75%** [47.5–70.0] | **+57.50 pp** | `2.84 × 10⁻¹⁴` | 91.67% | 45.35% | **0.0%** |
| `qwen2.5:1.5b` | 8.75% [3.8–15.0] | **87.50%** [80.0–93.8] | **+78.75 pp** | `2.17 × 10⁻¹⁹` | 81.58% | **5.33%** | **0.0%** |
| `qwen2.5-coder:1.5b` | 15.00% [7.5–22.5] | **83.75%** [75.0–91.3] | **+68.75 pp** | `6.14 × 10⁻¹⁵` | 74.47% | **2.90%** | **0.0%** |

---

## 3. Component Ablations, Non-LLM Baseline & Scaled 2×2 Wording-Shift Matrix

- **Arm D Ablation (`0.5B`, synthetic `test`):** Grammar-constrained JSON-schema decoding alone (`D1`, 0 retries) accounted for **100% of the +25.0 pp accuracy jump** from Arm C (`42.5%`) to Arm D (`67.5%`). Adding `all-minilm` top-2 retrieval (Architecture E) slightly reduced formal `0.5B` accuracy (`67.5% → 61.25%`) due to retriever recall misses—a useful negative result.
- **Scaled 2×2 Factorial Robustness Matrix (`Coder-1.5B`, `n=50` supported / `60` total per cell; `seed=42` & `seed=101` gave identical scores):**

| Condition (`Coder-1.5B`, `n=50`/cell) | `rule_based` *(Retrospective Non-LLM)* | Arm D (`tool_validated`) | Arm E (`semantic_tool_router`) |
| --- | ---: | ---: | ---: |
| **Formal (`seed=42` & `seed=101`)** | **100.0%** (50/50, Wilson [92.9–100], 9.5 ms) | 96.0% (48/50, [90–100], 2.0% halluc.) | 94.0% (47/50, [86–100], 4.1% halluc.) |
| **Colloquial Slang (`seed=42` & `seed=101`)** | **22.0%** (11/50, [12–34], 26.7% halluc.) | **30.0%** (15/50, [18–44], **6.25%** halluc.) | **42.0%** (21/50, [28–56], obs. `+20 pp`, `p=0.0525` n.s.) |

![Real-World POS Validation and 2x2 Crossover](results/figures/v2_real_world_and_2x2.png)

---

## Project Documentation

- [research/report.md](research/report.md) — Full technical research paper (abstract, methodology, v1+v2 tables, ablations, failure analysis, conclusion, and 13 references).
- [research/data_quality_report.md](research/data_quality_report.md) — Reproducible Phase 0 forensic data audit (Part 1: Excel truncation catch; Part 2: final 25-location cohort reconciliation & checksums).
- [PLAN.md](PLAN.md) — Full v1 & v2 research specification and roadmap.
- [CHECKLIST.md](CHECKLIST.md) — Progress tracker across all phases.

---

## Repository Structure

```text
.
├── .streamlit/config.toml              # Dark warm-slate UI theme (#10B981 accent)
├── app.py                              # Interactive Streamlit BI demo (Synthetic + Real POS)
├── PLAN.md                             # Full v1 & v2 research plan
├── CHECKLIST.md                        # Research milestone tracker
├── README.md                           # Project overview & quickstart
├── requirements.txt                    # Python dependencies
├── data/
│   ├── generate_data.py                # Deterministic synthetic hospitality data generator
│   └── processed/                      # Local DuckDB stores (gitignored)
├── benchmark/
│   ├── build_benchmark.py              # Synthetic HospitalityBench builder + independent SQL truth
│   ├── build_real_benchmark.py         # Real-world AppWichBench builder + independent SQL truth
│   ├── development.json                # 21-question development split
│   ├── questions.json                  # 100-question held-out synthetic split
│   ├── ground_truth.json               # Independent SQL ground truth (synthetic)
│   ├── appwich_questions.json          # 100-question real-world POS split
│   └── appwich_ground_truth.json       # Independent SQL ground truth (real POS)
├── src/
│   ├── database.py                     # DuckDB DDL & read-only connection layer
│   ├── dataset_config.py               # Dataset registry (Synthetic UK + Real AppWich)
│   ├── preprocessing.py                # Synthetic Pandas cleaning & DuckDB ETL
│   ├── etl_real_appwich.py             # Real 2012 Stores 0-9 POS DuckDB ETL
│   ├── audit_appwich_data.py           # Reproducible Phase 0 data-quality audit script
│   ├── inference.py                    # Ollama client, glossary & memory/latency telemetry
│   ├── tools.py                        # 5 deterministic, RBAC-enforced analytical tools
│   ├── permissions.py                  # Backend RBAC (Director / Manager) & JSONL audit logger
│   ├── validation.py                   # Dynamic JSON schemas, semantic validators & SQL guard
│   └── architectures/
│       ├── direct_llm.py               # Arm A: Direct LLM analysis
│       ├── text_to_sql.py              # Arm B: Restricted Text-to-SQL (scoped views + 5s timeout)
│       ├── tool_augmented.py           # Arms C, D & ablations D1/D2
│       ├── semantic_tool_router.py     # Arm E: all-minilm semantic tool retrieval + Arm D
│       └── rule_based.py               # Retrospective non-LLM regex/keyword baseline
├── experiments/
│   ├── run_benchmark.py                # Automated CLI benchmark runner (dev / test / appwich_test)
│   ├── run_robustness.py               # Initial seed=101 colloquial stress-test
│   ├── run_robustness_2x2.py           # 2x2 factorial wording/fixture robustness runner
│   ├── metrics.py                      # Grading & aggregation engine (BFCL + BIRD + RBAC)
│   ├── stats.py                        # 5,000-resample bootstrap 95% CIs & exact McNemar tests
│   └── plot_results.py                 # Publication-ready Matplotlib figure generator
├── results/
│   ├── raw/                            # Per-question JSONL traces, audit logs & summary JSONs
│   └── figures/                        # 4 comparison figures (PNG)
├── tests/                              # 22 Pytest unit, ETL, SQL-timeout & RBAC parity tests
└── research/
    ├── report.md                       # Final v2.1 technical research report
    └── data_quality_report.md          # Phase 0 forensic data audit (Part 1 & Part 2)
```

---

## Quickstart (Local Setup & Reproduction)

1. **Create environment & install dependencies**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Install Ollama and pull the local models**
   ```bash
   ollama pull qwen2.5:0.5b
   ollama pull qwen2.5:1.5b
   ollama pull qwen2.5:3b
   ollama pull qwen2.5-coder:1.5b
   ollama pull llama3.2:3b
   ollama pull all-minilm
   ```

3. **Run tests & reproduce synthetic benchmarks and figures**
   ```bash
   pytest -v
   PYTHONPATH=. python data/generate_data.py && PYTHONPATH=. python src/preprocessing.py
   PYTHONPATH=. python benchmark/build_benchmark.py
   PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5-coder:1.5b --architectures text_to_sql tool_validated --split test
   PYTHONPATH=. python experiments/run_benchmark.py --model llama3.2:3b --architectures text_to_sql tool_validated --split test
   PYTHONPATH=. python experiments/run_robustness_2x2.py --model qwen2.5-coder:1.5b
   PYTHONPATH=. python experiments/stats.py && PYTHONPATH=. python experiments/plot_results.py
   ```

4. **Launch the interactive Streamlit demo**
   ```bash
   PYTHONPATH=. streamlit run app.py
   ```

---

## Hardware, Scope & Disclaimers

- **Hardware:** Apple MacBook M4, 16 GB unified memory (`macOS-15.5-arm64`), **£0 cloud/API spend**.
- **Independent Research Notice:** This is an independent applied empirical study and has not undergone formal peer review. Backend RBAC demonstrates privacy-supporting architecture with zero observed disclosures in tested cases (`0/280`: 160 synthetic + 60 real POS + 60 2×2), not certified GDPR compliance.
