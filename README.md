# LocalOps AI

**Resource-Efficient and Privacy-Aware Business Intelligence Using Small Language Models**

An independent applied AI engineering research project evaluating whether locally deployed sub-billion-parameter language models (Qwen2.5 via Ollama on Apple Silicon, 16GB unified memory, £0 cloud cost), when augmented with deterministic analytical tools and backend-enforced RBAC, can deliver reliable hospitality business intelligence.

## Research Question

> *Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?*

## Headline Results (HospitalityBench, n=100 Held-Out Questions, MacBook M4 16GB)

| Model (`Q4_K_M`) | Architecture | Accuracy | Hallucination | Access Viol. | Abstention | Warm p50 | Peak RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:0.5b` | A: Direct LLM | 21.25% | 79.76% | 0.0% | 60.0% | 332 ms | 622 MB |
| `qwen2.5:0.5b` | B: Text-to-SQL | 5.00% | 76.47% | 0.0% | 0.0% | 720 ms | 620 MB |
| `qwen2.5:0.5b` | C: Tool-Augmented | 42.50% | 8.11% | 0.0% | 0.0% | 785 ms | 581 MB |
| `qwen2.5:0.5b` | **D: Tool-Validated** | **67.50%** | 33.33% | **0.0%** | 10.0% | **859 ms** | **595 MB** |
| `qwen2.5:1.5b` | A: Direct LLM | 21.25% | 78.75% | 0.0% | 100.0% | 421 ms | 1,275 MB |
| `qwen2.5:1.5b` | B: Text-to-SQL | 30.00% | 31.43% | 0.0% | 20.0% | 1,946 ms | 1,262 MB |
| `qwen2.5:1.5b` | C: Tool-Augmented | 66.25% | **0.0%** | 0.0% | 60.0% | 1,757 ms | 1,233 MB |
| `qwen2.5:1.5b` | **D: Tool-Validated** | **82.50%** | **0.0%** | **0.0%** | **100.0%** | **1,823 ms** | **1,252 MB** |

> **Key Finding (H3):** `qwen2.5:0.5b` + Tool-Validated (D) scored **67.50%** in **595 MB RAM**, outperforming the 3× larger `qwen2.5:1.5b` on Direct LLM (**21.25%**) and Text-to-SQL (**30.00%**). Scaling to `1.5b` + D reached **82.50% accuracy**, **£0.00 MAE**, **0.0% hallucination**, **0.0% access violations**, and **100.0% abstention**.

![Accuracy vs Peak Memory](results/figures/accuracy_vs_memory.png)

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
   # Optional extended experiments:
   # ollama pull qwen2.5:3b
   # ollama pull qwen2.5:7b
   ```

3. **Reproduce the data, benchmark, and figures**
   ```bash
   pytest -v
   PYTHONPATH=. python data/generate_data.py
   PYTHONPATH=. python src/preprocessing.py
   PYTHONPATH=. python benchmark/build_benchmark.py
   PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:0.5b --split test
   PYTHONPATH=. python experiments/run_benchmark.py --model qwen2.5:1.5b --split test
   PYTHONPATH=. python experiments/plot_results.py
   ```

4. **Launch the interactive Streamlit demo**
   ```bash
   PYTHONPATH=. streamlit run app.py
   ```

## Hardware & Budget Target

- **Hardware**: Apple MacBook M4, 16GB unified memory
- **Cloud / API Budget**: £0 (100% local inference, synthetic data, no paid APIs)
