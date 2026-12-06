# slm-bi-bench — Research Checklist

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

## Days 8–10 — Publication & Demonstration (v1.0)
- [x] Build simple Streamlit interface (`app.py`)
- [x] Write technical research report (`research/report.md`)
- [x] Complete GitHub documentation (`README.md`, reproduction instructions)
- [ ] Record demonstration video
- [ ] Publish LinkedIn research post
- [ ] Update CV with measured experimental results

---

## v2 — Real-World External Validation, Ablations & Architecture E
- [x] **Phase 0 (Data Audit):** Forensic Phase 0 audit & reproducible `research/data_quality_report.md` (caught Excel truncation in `Sandwich Part 2`, switched to untruncated 25-location 2012 Stores `0–9` cohort)
- [x] **Phase 1 (Real POS Data):** Build `src/etl_real_appwich.py` to load 692,809 real orders / 1,445,759 items into `data/processed/appwich.duckdb` with pytest verification
- [x] **Phase 1 (AppWichBench):** Build `benchmark/build_real_benchmark.py` (100 real-world questions + independent SQL ground truth)
- [x] **Phase 1 (Experiments):** Run Arm B vs. Arm D on `appwich.duckdb` (`0.5b`, `1.5b`, `coder:1.5b`) with McNemar tests & 95% CIs
- [x] **Phase 2 (Ablations):** Run Arm D component ablation (`rule_based`, `D1 schema-only`, `D2 schema+semantic`, `D3 full`)
- [x] **Phase 3 (Architecture E):** Implement local embedding semantic tool routing + 2×2 robustness matrix (Original vs. Paraphrase × `seed=42` vs. `seed=101`)
- [x] **Phase 4 (Synthesis):** Regenerate v2 figures, update `research/report.md`, `README.md`, and `app.py` dataset switcher
