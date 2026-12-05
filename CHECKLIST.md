# LocalOps AI — Research Checklist

**Progress:** `28 / 31` completed

---

## Day 1 — Research Environment
- [x] Install Ollama and download the two smallest models (`qwen2.5:0.5b`, `qwen2.5:1.5b`)
- [x] Create Python environment (`.venv` + `requirements.txt`) and Git repository *(connect GitHub remote when ready)*
- [x] Read the introductory research papers (BFCL, BIRD, Ollama Structured Outputs + `research/restaurant-ai-literature-review.md`)
- [x] Finalise research questions and evaluation metrics

## Day 2 — Data Engineering
- [x] Generate synthetic restaurant transactions (~10,000 orders, 3 locations, 90 days, fixed seed)
- [x] Create EPOS, accounting (Xero-style), and inventory CSV exports
- [x] Implement data cleaning and validation pipeline (Pandas ETL)
- [x] Import cleaned datasets into DuckDB

## Day 3 — Analytical Engine
- [x] Implement five SQL analytical functions (`get_revenue`, `get_top_products`, `get_product_margins`, `get_peak_hours`, `compare_locations`)
- [x] Test numerical calculations independently (Pytest)
- [x] Implement Director and Manager permissions (backend RBAC + audit logging)
- [x] Create development (`development.json`) and evaluation (`questions.json`, `ground_truth.json`) questions

## Day 4 — AI Inference
- [x] Implement Direct LLM baseline (Experiment A)
- [x] Implement Restricted Text-to-SQL baseline (Experiment B)
- [x] Implement Structured Tool Selection (Experiment C)
- [x] Add Pydantic validation, retries, and controlled rejection (Experiment D)

## Days 5–6 — Research Experiments
- [x] Run 0.5B model experiments across Architectures A–D
- [x] Run 1.5B model experiments across Architectures A–D
- [x] Measure accuracy, latency (cold/warm, p50/p95), throughput, and peak memory
- [x] Test unauthorised and unsupported/unanswerable requests
- [x] Analyse failure cases

## Day 7 — Results & Visualisation
- [x] Generate comparison graphs (accuracy by architecture, accuracy vs. memory consumption)
- [x] Analyse accuracy versus resource consumption trade-offs
- [x] Document limitations
- [x] Summarise experimental findings

## Days 8–10 — Publication & Demonstration
- [x] Build simple Streamlit interface (`app.py`)
- [x] Write technical research report (`research/report.md`)
- [x] Complete GitHub documentation (`README.md`, reproduction instructions)
- [ ] Record demonstration video
- [ ] Publish LinkedIn research post
- [ ] Update CV with measured experimental results
