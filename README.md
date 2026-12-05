# LocalOps AI

**Beyond Model Size: An Empirical Evaluation of Small Language Models and Deterministic Rules for Resource-Efficient Business Intelligence**

*Evidence from Synthetic Benchmarks and 1.45 Million Real-World Hospitality Transaction Line Items*

An independent applied AI engineering research project evaluating whether locally deployed 4-bit quantized small language models (`Qwen2.5` 0.5B–3B & `Qwen2.5-Coder-1.5B` via Ollama on Apple MacBook M4, 16 GB unified memory, £0 cloud cost), when paired with deterministic analytical tools, grammar-constrained decoding, semantic validation, and backend RBAC, can deliver reliable hospitality business intelligence—and precisely where deterministic rules still beat LLMs.

## Research Question

> *Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?*

## Headline Results (HospitalityBench, n=100 Held-Out Questions, MacBook M4 16GB)

| Model (`Q4_K_M`) | Architecture | Accuracy [95% CI] | Hallucination | Access Viol. | Abstention | Warm p50 | Peak RAM |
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

> **Headline Findings (1,400 held-out runs, exact paired McNemar `p ≤ 6.04 × 10⁻⁷`):**
> - **`qwen2.5:0.5b` + D** (**67.50%**, est. 595 MB footprint) outperformed **6× larger `qwen2.5:3b`** on Direct LLM (35.0%) and Text-to-SQL (11.25%).
> - **`qwen2.5-coder:1.5b` + D** (**92.50%**, est. 1,309 MB footprint, 1.12 s p50, £0.00 MAE, 1.33% hallucination, 100% abstention, 0/140 observed unauthorised disclosures) outperformed both its own code-specialized Text-to-SQL arm (**53.75%**, `p = 3.67 × 10⁻⁸`) and **2× larger general `qwen2.5:3b` + D** (**88.75%**, est. 2,206 MB, 2.39 s).

![Accuracy vs Peak Memory](results/figures/accuracy_vs_memory.png)

### v2 Highlights — Real-World POS Validation (692k Orders, 1.45M Line Items) & 2×2 Robustness

- **Real-World External Validation (`appwich_test`, 10 untruncated stores, 310 menu items):** Free-form Text-to-SQL collapsed (`0.5B`: **1.25%**, `1.5B`: **8.75%**, `Coder-1.5B`: **15.00%**), while **Tool-Validated (D)** stayed strong (**58.75%**, **87.50%**, **83.75%**; `+57.5 to +78.8 pp`, exact McNemar `p ≤ 2.84 × 10⁻¹⁴`, `0.0%` schema/execution errors, `0/60` unauthorised data disclosures).
- **Ablation & Non-LLM Baseline:** Grammar-constrained JSON-schema decoding (`D1`) drove **100% of the C → D accuracy jump** on `0.5B` (`42.5% → 67.5%`). A zero-LLM `rule_based` baseline won formal queries (`95–97.5%` in 9–22 ms) but crashed **−53.9 pp** on colloquial slang (`46.15%`, 14.3% halluc.), where **Arm D (`61.54%`)** and **Architecture E (`all-minilm` semantic tool routing, `69.23%`)** outperformed rules with **0.0% hallucination**.

![Real-World POS Validation and 2x2 Crossover](results/figures/v2_real_world_and_2x2.png)

## Project Documentation

- [research/report.md](research/report.md) — Full technical research report, failure analysis, and limitations.
- [PLAN.md](PLAN.md) — Research specification, hypotheses, architecture, and 10-day roadmap.
- [CHECKLIST.md](CHECKLIST.md) — 31-item progress tracker (`28 / 31` completed).

## Repository Structure

```text
.
├── PLAN.md                     # Full research plan & experimental specification
├── CHECKLIST.md                # Day-by-day research checklist (0/31)
├── README.md                   # Project overview & quickstart
├── requirements.txt            # Python dependencies
├── data/
│   ├── raw/                    # Simulated EPOS, Xero-style accounting & inventory CSVs
│   ├── processed/              # Cleaned DuckDB database & normalised outputs
│   └── generate_data.py        # Reproducible synthetic hospitality data generator
├── benchmark/
│   ├── development.json        # Development questions for prompt/tool iteration
│   ├── questions.json          # Held-out HospitalityBench (100 questions)
│   └── ground_truth.json       # Independently verified reference answers
├── src/
│   ├── database.py             # DuckDB connection & read-only query layer
│   ├── preprocessing.py        # ETL pipeline (cleaning, normalisation, ingestion)
│   ├── inference.py            # Ollama client & inference instrumentation
│   ├── tools.py                # 5+ deterministic analytical SQL/Python tools
│   ├── permissions.py          # Backend RBAC (Director vs. Manager) & audit logging
│   ├── validation.py           # Pydantic schemas, retries & controlled rejection
│   └── architectures/
│       ├── direct_llm.py       # Experiment A: Direct LLM analysis
│       ├── text_to_sql.py      # Experiment B: Restricted Text-to-SQL
│       └── tool_augmented.py   # Experiments C & D: Structured tool-augmented inference
├── experiments/
│   ├── run_benchmark.py        # Automated benchmark runner
│   └── metrics.py              # Accuracy, error, security, latency & memory metrics
├── results/
│   ├── raw/                    # Raw experiment run outputs (JSONL/CSV)
│   └── figures/                # Comparison charts (accuracy, latency, memory)
├── tests/                      # Pytest unit & RBAC security test suite
├── research/
│   └── report.md               # Final technical research report
└── app.py                      # Minimal Streamlit interactive demonstration
```

## Quickstart (Local Setup)

1. **Create and activate a virtual environment**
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
   ollama pull all-minilm
   ```

3. **Reproduce v1 synthetic & v2 real-world benchmarks, ablations, and figures**
   ```bash
   pytest -v
   PYTHONPATH=. python data/generate_data.py && PYTHONPATH=. python src/preprocessing.py
   PYTHONPATH=. python benchmark/build_benchmark.py
   PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5-coder:1.5b --architectures text_to_sql tool_validated --split test
   # Optional v2 real POS validation (requires local Sandwich Analytics CSVs):
   PYTHONPATH=. python src/etl_real_appwich.py && PYTHONPATH=. python benchmark/build_real_benchmark.py
   PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --dataset appwich_real --split appwich_test --architectures text_to_sql tool_validated
   PYTHONPATH=. python experiments/run_robustness_2x2.py --model qwen2.5-coder:1.5b
   PYTHONPATH=. python experiments/stats.py && PYTHONPATH=. python experiments/plot_results.py
   ```

4. **Launch the interactive Streamlit demo**
   ```bash
   PYTHONPATH=. streamlit run app.py
   ```

## Hardware & Budget Target

- **Hardware**: Apple MacBook M4, 16GB unified memory
- **Cloud / API Budget**: £0 (100% local inference, synthetic data, no paid APIs)
