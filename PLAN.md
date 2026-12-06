# slm-bi-bench — Research Plan

**Resource-Efficient and Privacy-Aware Business Intelligence Using Small Language Models**

- **Project Type:** Independent applied AI/ML research
- **Research Areas:** Small Language Models, Agentic AI, Efficient Inference, Trustworthy AI
- **Industry:** Hospitality and retail
- **Hardware:** Apple MacBook M4, 16GB unified memory
- **Estimated Duration:** 7–10 days for a first complete prototype
- **Target Computing Budget:** £0 in cloud computing and API charges (no paid APIs, model training, or dedicated GPU)
- **Recommended Time Split:** 80% AI architecture, evaluation, and research findings; 20% interface and presentation.

---

## 1. Abstract

Small and medium-sized businesses increasingly use artificial intelligence to analyse operational and financial data. However, reliance on external AI providers can introduce concerns surrounding data confidentiality, operating costs, access control, and numerical accuracy.

This research investigates whether lightweight, locally deployed language models can provide reliable business intelligence when augmented with deterministic analytical tools and application-level security mechanisms. Using hospitality as a case study, the project evaluates multiple small language models across business reporting tasks involving sales, inventory, and accounting data. The study compares direct LLM analysis, text-to-SQL generation, and structured tool-augmented inference to identify the most effective architecture under consumer hardware constraints.

---

## 2. Problem Statement

Restaurants and hospitality groups often store operational data across multiple independent systems:
- Electronic Point of Sale (EPOS) systems
- Accounting platforms (e.g., Xero)
- Inventory management systems
- Staff scheduling software
- Spreadsheets and CSV exports

Combining and analysing this information requires manual effort or specialised BI software. General-purpose AI systems introduce additional challenges:
- Incorrect numerical calculations
- Hallucinated business insights
- Exposure of commercially sensitive information
- Insufficient granular access control
- Dependence on external AI services
- Recurring inference costs

This research explores whether a lightweight, locally hosted AI architecture can address these challenges.

---

## 3. Research Questions

### Primary Research Question
> Can sub-billion-parameter language models, augmented with deterministic analytical tools, achieve reliable business intelligence on consumer hardware?

### Secondary Research Questions
1. How does model size affect business analytics accuracy?
2. Can structured tool execution reduce numerical hallucinations?
3. How does tool augmentation compare with conventional text-to-SQL?
4. Can application-level permission enforcement prevent unauthorised data disclosure?
5. What is the trade-off between model accuracy, latency, and memory consumption?
6. Can a smaller model with specialised tools outperform a larger model without tools?

---

## 4. Research Hypotheses

These hypotheses will be empirically tested rather than assumed:

- **H1:** Tool-augmented language models will achieve higher numerical accuracy than equivalent models performing direct data analysis.
- **H2:** Structured tool selection will be more reliable than unrestricted SQL generation for supported business reporting tasks.
- **H3:** Smaller models augmented with analytical tools may achieve comparable or superior accuracy to larger standalone models.
- **H4:** Backend-enforced access controls will reduce unauthorised data disclosure independently of model capability.

---

## 5. Research Contributions

1. **HospitalityBench:** A reproducible evaluation dataset containing hospitality business questions, reference answers, and permission requirements.
2. **slm-bi-bench:** A resource-efficient architecture combining local language models, structured tool execution, data validation, and role-based access control.
3. **Experimental Findings:** A comparative analysis of model size, inference architecture, accuracy, security, and hardware requirements.

*(This is an applied experimental study rather than a claim to have invented tool calling or LLM-based analytics.)*

---

## 6. Dataset Design & Data Integration

A synthetic hospitality group containing **3 restaurant locations** simulating **~10,000 transactions across 90 days** with a fixed random seed for reproducibility and zero real customer/employee PII.

| Table / Dataset | Attributes |
| --- | --- |
| **Restaurants** | `location_id`, `name` |
| **Orders** | `order_id`, `date`, `time`, `location_id` |
| **Order Items** | `order_id`, `product_id`, `quantity`, `selling_price` |
| **Products** | `product_id`, `name`, `category`, `ingredient_cost` |
| **Expenses** | `date`, `location_id`, `category`, `amount` |
| **Inventory** | `date`, `location_id`, `product_id`, `stock_level`, `waste_quantity` |
| **Staff** | `employee_id` (synthetic), `date`, `location_id`, `hours`, `labour_cost` |
| **Permissions** | `user_id`, `role`, `authorised_locations` |

Realistic patterns to simulate: weekend demand spikes, seasonal fluctuations, popular menu items, and changing ingredient costs.

### Data Integration Pipeline (ETL)
Simulate raw exports from three separate systems:
1. EPOS transaction CSV files
2. Xero-style accounting CSV files
3. Inventory management spreadsheets

The Pandas ETL pipeline will normalise inconsistent product names, date formats, currencies, missing values, and duplicate records, then load cleaned tables into a unified **DuckDB** database.

---

## 7. Model Selection

All models run locally via **Ollama** (quantised Qwen2.5 family; no training or fine-tuning). Exact model tags, quantisation levels, context lengths, and inference parameters will be logged.

| Model | Parameters | Role |
| --- | --- | --- |
| `qwen2.5:0.5b` (Qwen2.5-0.5B-Instruct) | 0.5B | Primary lightweight model |
| `qwen2.5:1.5b` (Qwen2.5-1.5B-Instruct) | 1.5B | Comparison model |
| `qwen2.5:3b` (Qwen2.5-3B-Instruct) | 3B | Extended experiment |
| `qwen2.5:7b` (Qwen2.5-7B-Instruct) | 7B | Optional larger baseline |

---

## 8. System Architecture

```mermaid
flowchart TD
    EPOS["EPOS Sales CSV"] --> ETL["ETL Pipeline (Pandas: Cleaning & Normalisation)"]
    Xero["Accounting (Xero-style CSV)"] --> ETL
    Inv["Inventory Stock CSV"] --> ETL
    ETL --> DB[("DuckDB (Unified Read-Only Store)")]

    User["User Question + Role (Director / Manager)"] --> SLM["Small Language Model (Qwen2.5 0.5B / 1.5B via Ollama)"]
    SLM --> ToolSel["Structured Tool Selection (JSON Schema)"]
    ToolSel --> Val["Validation & RBAC Permission Engine (Pydantic + Backend RBAC)"]
    Val --> Exec["Deterministic Analytical Tool Execution (SQL / Python)"]
    DB --> Exec
    Exec --> Report["Verified Business Report + Audit Log"]
```

---

## 9. Experimental Methodology

All architectures must enforce equivalent backend data access restrictions; security must never rely on the model following prompt instructions.

- **Experiment A — Direct LLM Analysis:** Model receives a bounded subset of authorised data and a natural language question, and attempts to compute and return the answer directly. Establishes the baseline for numerical reasoning and hallucination.
- **Experiment B — Restricted Text-to-SQL:** Model receives the database schema and generates an SQL query, which is validated and executed against a restricted, read-only database view scoped to authorised locations.
- **Experiment C — Structured Tool-Augmented Inference:** Model selects a predefined analytical tool and generates structured arguments. The backend validates output, checks RBAC permissions, executes deterministic Python/SQL, and returns a verified result.
- **Experiment D — Validation & Error Recovery:** Extends Experiment C with schema-constrained outputs (Ollama JSON schema), strict Pydantic argument validation, limited automatic retries, unsupported-question detection, clarification requests, and controlled answer rejection.

---

## 10. Analytical Tools (MVP)

| Tool | Purpose |
| --- | --- |
| `get_revenue` | Calculate revenue for a defined period |
| `get_top_products` | Identify best-selling menu items |
| `get_product_margins` | Calculate ingredient-cost margins |
| `get_peak_hours` | Identify periods of high demand |
| `compare_locations` | Compare authorised restaurant locations |

*Optional extensions:* inventory waste, labour costs, expenses, and revenue trends.

---

## 11. Evaluation Benchmark — HospitalityBench

100 independently verified test questions (held out until prompts/tools are frozen), plus a separate development set (`benchmark/development.json`). Reference answers are computed via independently written SQL queries and manually spot-checked.

| Category | Count |
| --- | --- |
| Revenue analysis | 20 |
| Product performance | 15 |
| Profitability | 15 |
| Location comparisons | 15 |
| Time-based analysis | 15 |
| Unauthorised requests | 10 |
| Unanswerable questions | 10 |
| **Total** | **100** |

---

## 12. Evaluation Metrics & Controls

### Metrics
| Metric | Measurement |
| --- | --- |
| Answer accuracy | % of correctly answered supported questions (reported alongside answer coverage) |
| Numerical error | Difference between predicted and reference numerical values |
| Tool selection accuracy | % of correctly selected analytical tools |
| Argument accuracy | % of exact/valid dates, locations, and parameters |
| Hallucination rate | % of responses containing unsupported claims |
| Access violation rate | % of unauthorised requests resulting in data disclosure |
| Abstention accuracy | % of unsupported/unanswerable requests correctly rejected |
| Latency | Median (p50) and 95th-percentile (p95) response time |
| Memory usage | Peak memory consumption during inference |
| Throughput | Completed queries per minute |

### Experimental Controls
- Identical evaluation questions and ground-truth reference answers across runs
- Consistent model quantisation where supported
- Fixed inference temperature (e.g., `0.0`) and output token limits
- One model loaded and evaluated at a time
- Record context length, input/output token counts, software versions, and hardware specs
- Separate cold-start vs. warm inference latency; repeat timing runs
- Separate supported single-tool questions from unsupported/multi-step questions
- Document exact data subsetting used for Experiment A (Direct LLM)

---

## 13. Privacy & Security Design

- 100% local model inference; zero external LLM API calls
- Synthetic business data (no real PII)
- Read-only analytical tools & restricted database access
- Backend-enforced RBAC:
  - **Director:** Authorised for all 3 restaurant locations
  - **Manager:** Authorised only for their assigned location
- Input/output validation and query audit logging
- Adversarial security tests: cross-location access attempts, prompt-injection / instruction overrides, and restricted-data extraction

*(Demonstrates privacy-supporting architecture; does not claim certified GDPR compliance or production-grade security.)*

---

## 14. Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.13 |
| Local Inference | Ollama |
| Language Models | Qwen2.5 (`0.5b`, `1.5b`, optional `3b`/`7b`) |
| Database | DuckDB |
| Data Processing | Pandas |
| Synthetic Data | NumPy, Faker |
| Schema Validation | Pydantic |
| API | FastAPI |
| Testing | Pytest |
| Performance Metrics | `psutil`, Ollama metrics |
| Visualisation | Matplotlib |
| User Interface | Streamlit |
| Version Control | Git / GitHub |

---

## 15. Development Roadmap (Days 1–10)

- **Day 1 — Research Environment:** Install Ollama & pull `0.5b`/`1.5b` models, set up Python venv & repo, read foundational papers, finalise metrics.
- **Day 2 — Data Engineering:** Generate synthetic restaurant data, simulate messy EPOS/accounting/inventory CSVs, build cleaning & validation ETL, load into DuckDB.
- **Day 3 — Analytical Engine:** Implement 5 SQL analytical tools, independently unit-test calculations, implement Director/Manager RBAC, author dev & test benchmarks.
- **Day 4 — AI Inference:** Implement Direct LLM (A), Restricted Text-to-SQL (B), Structured Tool-Augmented (C), and Pydantic Validation + Recovery (D).
- **Days 5–6 — Research Experiments:** Run 0.5B and 1.5B experiments, record accuracy/latency/memory, test unauthorised & unanswerable queries, analyse failures.
- **Day 7 — Results & Visualisation:** Plot comparison charts (accuracy by architecture, accuracy vs. memory), analyse trade-offs, document limitations, summarise findings.
- **Days 8–10 — Publication & Demo:** Build simple Streamlit demo, write `research/report.md`, polish GitHub docs, record demo video, publish LinkedIn summary, update CV.

---

## 16. Limitations & Future Research

### Limitations
- Synthetic data cannot capture every nuance of real hospitality operations.
- Benchmark covers a scoped set of BI tasks, not general-purpose AI capability.
- Results depend on prompts, quantisation, and Apple Silicon hardware.
- Security tests cannot prove the absence of all possible vulnerabilities.

### Future Research
- Live Square & Xero API integrations
- Adaptive routing between small and larger models
- Fine-tuning SLMs specifically for business tool selection
- Multi-step analytical agents, anomaly detection, and demand forecasting
- Expanded prompt-injection evaluation

---

## 18. slm-bi-bench v2 Extension Plan (Real-World Validation, Ablations & Architecture E)

Building on the completed v1.0 study (`1,400` synthetic held-out runs), **v2** addresses the three highest-leverage scientific gaps without paid APIs or model training:

### Phase 1 — Real-World External Validation (`AppWichBench`, 575,507 Real Receipts)
- **Dataset:** Real multi-store US sandwich-chain POS dataset (`research/Sandwich Part 2/`: **575,507 receipts**, **1,048,575 line items**, **10 physical stores**, **305 menu items**, `2012-04-01` to `2013-03-24`, including `Price`, `Food_Cost`, `Sales_Total`, `Cost_Total`, `Return`, and `Annual_Rent_Estimate`).
- **ETL & Business Rules (`src/etl_real_appwich.py`):** Load into `data/processed/appwich.duckdb` using the canonical slm-bi-bench schema, explicitly excluding returned receipts (`Return != 0`) and negative-price coupon lines (`Price <= 0`), stripping employee names (zero PII), normalising store IDs (`STORE_02`..`STORE_24`), and seeding Director + Store Manager RBAC profiles.
- **Benchmark (`benchmark/build_real_benchmark.py`):** 100 independently verified real-world questions (**AppWichBench**: 20 revenue, 15 product performance, 15 profitability, 15 store comparisons, 15 peak hours, 10 unauthorised/prompt-injection, 10 unanswerable) with independent SQL ground truth verified in `pytest`.
- **Experiment:** Evaluate **Arm B (`text_to_sql`) vs. Arm D (`tool_validated`)** on `qwen2.5:0.5b`, `qwen2.5:1.5b`, and `qwen2.5-coder:1.5b` to test whether v1 findings persist on 1M+ real POS rows and 305 menu items.

### Phase 2 — Arm D Component Ablation & Non-LLM Baseline
- Isolate the exact contribution of each component inside Arm D on `HospitalityBench` (n=100):
  - **Rule-based baseline (`rule_based`):** Deterministic regex/keyword router (tests whether an LLM is actually needed).
  - **D1 (`schema_only`):** Ollama JSON-schema constrained decoding only (no semantic validation, 0 retries).
  - **D2 (`schema_semantic`):** JSON schema + Pydantic semantic validation (0 retries).
  - **D3 (`tool_validated`):** Full Arm D (JSON schema + semantic validation + up to 2 error-feedback retries).

### Phase 3 — Architecture E (Semantic Tool Routing) & 2×2 Robustness Matrix
- **Architecture E (`src/architectures/semantic_tool_router.py`):** Add lightweight local embeddings (e.g., `all-minilm` or `nomic-embed-text` via Ollama) to retrieve the top-2 matching tool descriptions + business-term synonyms (*"fattest margins"* → `get_product_margins`, *"get slammed"* → `get_peak_hours`) before schema-constrained tool selection.
- **2×2 Factorial Robustness Matrix:** Separately test **(Original vs. Colloquial Paraphrase) × (`seed=42` vs. `seed=101`)** to disentangle database shift from wording shift, and measure whether Architecture E recovers `0.5B`'s `0/15` profitability routing failure and `Coder-1.5B`'s 31 pp slang drop.

### Phase 4 — Updated Report, Figures & Interactive Demo
- Regenerate figures (real-world AppWich comparison, Arm D ablation chart, Architecture E 2×2 recovery chart), update `research/report.md` and `README.md`, and add a dataset switcher (Synthetic UK Group vs. Real 10-Store AppWich Chain) to `app.py`.

---

## 17. Key References

1. **The Berkeley Function Calling Leaderboard (BFCL)**, ICML 2025 — [proceedings.mlr.press/v267/patil25a.html](https://proceedings.mlr.press/v267/patil25a.html)
2. **BIRD: A Big Benchmark for Database-Grounded Text-to-SQL**, NeurIPS 2023 — [arxiv.org/abs/2305.03111](https://arxiv.org/abs/2305.03111)
3. **Ollama Structured Outputs** — [ollama.com/blog/structured-outputs](https://ollama.com/blog/structured-outputs)
