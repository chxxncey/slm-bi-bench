# LocalOps AI

**Resource-Efficient and Privacy-Aware Business Intelligence Using Small Language Models**

An independent applied AI engineering research project evaluating whether locally deployed sub-billion-parameter language models (Qwen2.5 via Ollama on Apple Silicon, 16GB unified memory, £0 cloud cost), when augmented with deterministic analytical tools and backend-enforced RBAC, can deliver reliable hospitality business intelligence.

## Research Question

> *Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?*

## Project Documentation

- [PLAN.md](PLAN.md) — Full research specification, hypotheses, architecture, benchmark design, and 10-day roadmap.
- [CHECKLIST.md](CHECKLIST.md) — 31-item progress tracker across Days 1–10.
- `research/report.md` — Technical research report (to be completed after experiments).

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

3. **Run tests**
   ```bash
   pytest
   ```

## Hardware & Budget Target

- **Hardware**: Apple MacBook M4, 16GB unified memory
- **Cloud / API Budget**: £0 (100% local inference, synthetic data, no paid APIs)
