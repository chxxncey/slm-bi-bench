# Literature review: Local AI for restaurant sales reporting

**Evidence cutoff:** 5 December 2026  
**Target:** Apple M4 MacBook, 16 GB unified memory · SQLite · synthetic multi-venue POS data · local inference · no training in v1  
**Question:** Can a small quantized model widen the natural-language coverage of fixed reports without increasing the rate of wrong numbers, and how does that approach compare with model-written SQL?

The first section is a primary-source cross-check and an implementation brief. The original Consensus review follows, with its inline citations preserved. **For code or experiment design, use the decisions and qualifications here first.** No restaurant or Mac benchmark has been run yet.

## What the evidence actually supports

| Evidence | Result in its own setting | Decision for this project |
|---|---|---|
| [BIRD official leaderboard](https://bird-bench.github.io/), checked 5 December 2026 | The first system row on the overall execution-accuracy table is AskData at 83.40% hidden-test EX (78.49% dev), marked as using oracle knowledge; the system size is not reported in the row. On the separately labeled single-trained-model track, Gemini-SQL2 shows 80.04% test EX, with multiple candidates. | These are useful frontier reference points, not local single-pass targets. Don't mix hidden test, dev, new dev, Mini-Dev, oracle evidence, or candidate budgets. |
| [SLM-SQL, Findings of IJCNLP–AACL 2025](https://aclanthology.org/2025.findings-ijcnlp.92/) | 0.5B and 1.5B scored 56.87% and 67.08% EX on BIRD dev, and 61.82% and 70.49% on the private test, respectively. The method uses supervised fine-tuning, reinforcement-learning post-training and corrective self-consistency at inference. | This is relevant small-model evidence, not a result for stock Qwen, 4-bit weights or single-pass inference. Include a published checkpoint as an optional separate text-to-SQL arm, with its actual decoding budget disclosed. |
| [TeCoD, PACMMOD 2025](https://doi.org/10.1145/3769822) · [authors' implementation](https://sslab-cse-iitb.github.io/tecod/) | Reuses recurring query structure, selects templates using a trained NLI matcher and constrains generation. Authors report gains over in-context learning for matched queries. | Closest published analogue. Track unmatched requests explicitly; this result does not establish parity with hand-coded reports. Our approved-report arm executes fixed SQL, not model-completed SQL templates. |
| [Spider 2.0, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/46c10f6c8ea5aa6f267bcdabcb123f97-Abstract-Conference.html) · [BIRD-Ent / Spider-Ent, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1971/) | Spider 2.0 measures multi-step enterprise workflows; the ICLR version reports 21.3% task success for its o1-preview agent. The 2026 work evaluates grounding in both schema and dispersed business knowledge. | Start with a compact schema and a shared metric glossary, not a schema-retrieval system. Add retrieval only if schema breadth eventually warrants an ablation. |
| [Semantic Layers, 2026 preprint](https://arxiv.org/abs/2604.25149) | A paired single-shot study on 100 Contoso retail questions in ClickHouse reports +17–23 percentage points with a semantic document across three frontier models. | Put explicit business definitions in both model arms. This is adjacent, not a forecast for small local models. |
| [PRACTIQ, NAACL 2025](https://aclanthology.org/2025.naacl-long.13/) · [AIR, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2446/) | PRACTIQ separates ambiguity from unanswerability. Under schema-only AMBROSIA conditions, AIR reports F1 0.679 vs. IntentRL's 0.618. This is an intent-resolution comparison, not local SQL execution accuracy. | Make clarification and no-data responses distinct, with different gold labels. For v1, one targeted follow-up is enough. |
| [Test-suite accuracy, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.29/) · [Dr.Spider, ICLR 2023](https://openreview.net/forum?id=Wc5bmZZU9cy) · [annotation audit, PVLDB 2026](https://www.vldb.org/pvldb/vol19/p931-jin.pdf) | One database state can make wrong SQL appear correct. Perturbations expose brittleness; the PVLDB audit found substantial flaws in evaluated benchmark annotations. | Score held-out paraphrases and multiple distinct fixture states. Hand-check reference answers independently of the report SQL and adjudicate ambiguous questions. |
| [Apple Silicon runtime comparison, 2025 preprint](https://arxiv.org/abs/2511.05502) · [Apple Silicon inference optimization experiments, 2026](https://research.macpaw.com/publications/llm-optimizations-apple-silicon) | Runtime, context, quantization method and hardware affect results. These studies are not restaurant SQL benchmarks on this exact Mac. | Pin a runtime and quantization for the first controlled comparison. Measure cold/warm latency and memory on the actual Mac; don't extrapolate from another chip or report model download size as peak memory. |

**Read carefully:** The 81.25% result in Consensus citation [9] is described for a system using both 3B and 7B variants; do not attribute it to the 3B model alone. Similarly, GRAMMAR or JSON-schema validity does not establish correct metric choice. The backend observation in Consensus [16] concerns that study's software stack and is not a universal limitation of MLX-based runtimes. “No direct evidence” means this review did not identify a matching study; it is not a priority or novelty claim. The bibliography embedded in the original narrative uses a different ordering: use the **References** footer or portable citation map below for inline markers.

## IDE implementation brief (proposed, not measured)

1. **Start with 15 hand-checked question cases**, including routine reports, held-out paraphrases, explicit ties, ambiguous requests and unavailable metrics. Use two fixture states for a smoke test. Expand to a frozen, stratified test set only after fixture and scoring tests pass. Keep related paraphrases in the same split and record dataset/fixture hashes.
2. **Compare three arms over an identical answer contract:** A = deterministic intent rules and fixed reports; B = one model call producing read-only SQL or a non-answer; C = the same model, weights, quantization, context budget and sampling settings producing an allowlisted report ID and typed parameters or a non-answer. Give B and C the same business glossary and date anchor. Use gold report/parameter input as an **oracle subtest** of the renderer and registry, not as a natural-language baseline.
3. **Pin the business rules before prompting.** Store monetary amounts as integer pence. Exclude voids. For fixture v1 only, assign refunds to the original order date. Define net sales as gross less discounts and refunds under these synthetic rules; no VAT or profit claim. Explicitly define local business-day boundaries, coverage, zero vs. missing, net vs. gross, and ties. Use half-open date ranges. Treat “How did we do?” as underspecified and “What was profit?” as unsupported without cost data.
4. **Use a typed result contract.** Modes: `answer`, `clarify`, `unsupported`. For C an answer contains `report_id` plus validated parameters (venue scope, start, end, optional limit). For B an answer contains one candidate query. Validate all inputs in code. Render numbers and dates from query results, not model prose. Do not use an uncalibrated model confidence score as authority to run a query.
5. **Bound the SQL arm.** Use only synthetic fixtures, a read-only SQLite connection, an authorizer allowlisting approved reads/functions, and bounded execution time and result size. Parameter-bind values for fixed reports. Keep customer data, live EPOS, Xero, cloud calls and production access outside this pilot. See SQLite's [read-only connection](https://www.sqlite.org/c3ref/open.html) and [authorization callback](https://www.sqlite.org/c3ref/set_authorizer.html). Local-by-design is not a compliance finding.
6. **Score outcomes, not SQL strings.** Require the right result across applicable fixture states. Report correct-answer rate among answerable cases, answered coverage, wrong-answer rate among issued answers, and a breakdown of correct clarification versus correct rejection. Show per-category counts and paired disagreements; expand the dataset before interpreting small accuracy differences as evidence of parity. Report cold and warm p50/p95 separately with repetitions and sample sizes. Log the runtime version, hardware, quantization, model digest, context and candidate count, and the measurement method for peak memory.
7. **Start with one practical runtime.** [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs) provides a JSON-schema interface for C; validate separately. The [Qwen2.5-Coder family](https://ollama.com/library/qwen2.5-coder) offers 1.5B and 3B sizes as controlled starting points, not a claim that these are December 2026's strongest weights. Run the same checkpoint in B/C first. Only then trial a newer checkpoint, another quantization or a second backend, changing one factor at a time.

Suggested layout: `data/fixtures/`, `eval/cases.jsonl`, `reports/catalog.yaml`, `src/arms/`, `eval/score.py`, `results/runs.jsonl`. Record gold intent, gold typed parameters and gold results separately. Avoid adding UI, retrieval, fine-tuning or agent loops before measuring the baseline.

**Smoke-test anchor:** On fixture A for 4 December, net sales are £63 (£28 North, £35 South), refunds £15, discounts £5; two-day net £87. Fixture B adds a £7 refund to the South order, giving £56 net (£28/£28 tie), £22 refunds, £5 discounts and £80 two-day net. Include a voided order that must never affect totals. These are hand-checked expected values, not model results.

**Reading order:** TeCoD → SLM-SQL → test-suite evaluation and the PVLDB audit → PRACTIQ and AIR → Spider 2.0 and the 2026 enterprise benchmarks. Use the Apple studies to design measurements, not to predict performance.

## Portable citation map for the original review

The number before the decimal point in a Consensus marker identifies the paper below.

- **[1]** Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows (2025). [DOI](https://doi.org/10.48550/arxiv.2411.07763) · [Consensus record](https://consensus.app/papers/lei-chen-spider-20-evaluating-language-models-on-realworld/w:b74b67c9-899c-41bc-a8a1-8f817c4f6d2c/)
- **[2]** Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs (2023). [DOI](https://doi.org/10.52202/075280-1835) · [Consensus record](https://consensus.app/papers/li-hui-can-llm-already-serve-as-a-database-interface-a/w:766db23a-f0ed-496c-9412-4780f6d58f51/)
- **[3]** Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task (2018). [DOI](https://doi.org/10.18653/v1/d18-1425) · [Consensus record](https://consensus.app/papers/yu-zhang-spider-a-largescale-humanlabeled-dataset-for/w:bd9fee7d-b3ff-4ba2-9d89-8ab910ebcbaa/)
- **[4]** Next-Generation Database Interfaces: A Survey of LLM-Based Text-to-SQL (2025). [DOI](https://doi.org/10.1109/tkde.2025.3609486) · [Consensus record](https://consensus.app/papers/hong-yuan-nextgeneration-database-interfaces-a-survey-of/w:97de63e8-f4e7-4218-9af4-df74ef508438/)
- **[5]** A survey on deep learning approaches for text-to-SQL (2023). [DOI](https://doi.org/10.1007/s00778-022-00776-8) · [Consensus record](https://consensus.app/papers/katsogiannismeimarakis-koutrika-a-survey-on-deep-learning-approaches-for-texttosql/w:5235b831-b8ed-45b8-a011-2d53190bb678/)
- **[6]** LinkAlign: Scalable Schema Linking for Real-World Large-Scale Multi-Database Text-to-SQL (2025). [DOI](https://doi.org/10.48550/arxiv.2503.18596) · [Consensus record](https://consensus.app/papers/wang-liu-linkalign-scalable-schema-linking-for-realworld/w:ef3af839-5b4c-49f2-b456-278532f85282/)
- **[7]** SynSQL: Synthesizing Relational Databases for Robust Evaluation of Text-to-SQL Systems (2026). [DOI](https://doi.org/10.48550/arxiv.2604.27261) · [Consensus record](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/)
- **[8]** Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding (2025). [DOI](https://doi.org/10.1145/3769822) · [Consensus record](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/)
- **[9]** A Reproducible and Adaptive Metadata-Aware Text-to-SQL System Using Small Language Models for Resource-Constrained Self-Service BI (2026). [DOI](https://doi.org/10.1109/incosst69426.2026.11709604) · [Consensus record](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/)
- **[10]** Reliable Text-to-SQL with Adaptive Abstention (2025). [DOI](https://doi.org/10.1145/3709719) · [Consensus record](https://consensus.app/papers/chen-chen-reliable-texttosql-with-adaptive-abstention/w:fcc0c7cd-64ad-4801-9849-fb444eed8d0e/)
- **[11]** GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions (2026). [DOI](https://doi.org/10.2139/ssrn.7235359) · [Consensus record](https://consensus.app/papers/pillai-ground-reducing-hallucinations-in-llmbased/w:57b8f7e0-91cb-4ca2-83de-a12ffc1fd5f8/)
- **[12]** When JSON Is Not Enough: Semantic Reliability of Schema-Constrained LLM Ordering Agents (2026). [DOI](https://doi.org/10.48550/arxiv.2607.18261) · [Consensus record](https://consensus.app/papers/li-when-json-is-not-enough-semantic-reliability-of/w:f8871ec4-d4a8-4aaa-9549-e289800ce8aa/)
- **[13]** Semantic Layers for Reliable LLM-Powered Data Analytics: A Paired Benchmark of Accuracy and Hallucination Across Three Frontier Models (2026). [DOI](https://doi.org/10.48550/arxiv.2604.25149) · [Consensus record](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/)
- **[14]** Evaluating NL2SQL via SQL2NL (2025). [DOI](https://doi.org/10.18653/v1/2025.findings-emnlp.1031) · [Consensus record](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/)
- **[15]** GBV-SQL: Guided Generation and SQL2Text Back-Translation Validation for Multi-Agent Text2SQL (2026). [DOI](https://doi.org/10.18653/v1/2026.acl-long.837) · [Consensus record](https://consensus.app/papers/chen-wang-gbvsql-guided-generation-and-sql2text/w:a22d62ae-43cd-4b5c-a042-c459d7c3f1e3/)
- **[16]** Benchmarking System Dynamics AI Assistants: Cloud Versus Local LLMs on CLD Extraction and Discussion (2026). [DOI](https://doi.org/10.48550/arxiv.2604.18566) · [Consensus record](https://consensus.app/papers/leitch-benchmarking-system-dynamics-ai-assistants-cloud/w:89be6748-2a58-4cee-b55d-c8bc098931c9/)
- **[17]** Leveraging Large Language Models for Context Aware Text-to-SQL Generation (2026). [DOI](https://doi.org/10.1109/icitsif69060.2026.11608966) · [Consensus record](https://consensus.app/papers/kaur-batth-leveraging-large-language-models-for-context-aware/w:60145cf8-fa40-493a-9ad7-ae46b83ceb25/)

---

## Original Consensus document

# Produce a literature review in standalone Markdown for an AI engineering…

**Question:** Produce a literature review in standalone Markdown for an AI engineering research project, current through December 5, 2026: local natural-language restaurant reporting on an Apple M4 MacBook with 16 GB unified memory, no training initially, synthetic multi-venue SQLite POS sales only. Research question: can small quantized local models match a deterministic report baseline for constrained recurring sales questions, comparing templates/rules, model-generated read-only text-to-SQL, and the same model selecting typed parameters for approved reports (or clarifying/abstaining)? Find and synthesize current 2025–2026 state-of-the-art (not just popular older papers) and foundational findings. Cover Spider 2.0/BIRD and any newer relevant benchmarks, efficient/open small models (especially <=3B and optionally 7–8B comparison; do not conflate leaderboard winners with local models), schema linking and retrieval, constrained decoding and semantic-layer/intent/APIs, ambiguity and abstention, semantic/test-suite execution accuracy including benchmark annotation reliability, robustness over paraphrases and changed fixtures, quantization/Apple Silicon evidence, and trustworthy read-only restaurant reporting. Include recent empirical papers even if preprints but label status and boundary of evidence. Compare quantitative claims only when exact benchmark split/version, metric and system settings are known; distinguish headline protocol from local pilot, and mark uncertainty or no evidence. Cite original publications with stable DOI/ACL/OpenReview/arXiv links, ideally include concise evidence matrix with year/status/dataset/findings/limitations. End with an actionable benchmark protocol, research gap, prioritized reading list, and IDE-ready implementation decisions, clearly marked as proposals not findings. Keep inline Consensus citation markers, and add a complete numbered bibliography with ordinary portable Markdown hyperlinks for every cited paper so citations remain usable outside Consensus. Do not claim GDPR compliance; local data flow is an architecture assumption. Do not send data or modify library collections.

# Local Small-Model Restaurant Reporting on Apple Silicon: A 2025–2026 Evidence Review

# **No direct evidence** exists that a ≤3B quantized model on a 16 GB M4 matches a deterministic report baseline; adjacent evidence favors **templates plus constrained decoding** over free-form text-to-SQL.

The question splits into three testable claims: whether small local models can generate correct SQL at all, whether constraining them (templates, typed parameters, semantic layers) closes the gap to a rules baseline, and whether they can be trusted to abstain rather than answer wrongly. The retrieved literature addresses each separately, but almost entirely on public benchmarks rather than restaurant POS workloads.

## Benchmark Landscape and Its Limits

Spider 2.0 reframes the task as enterprise workflow: 632 problems over databases often exceeding 1,000 columns, where an o1-preview agent solved only 21.3% versus 91.2% on Spider 1.0 and 73.0% on BIRD [[1.1]](https://consensus.app/papers/lei-chen-spider-20-evaluating-language-models-on-realworld/w:b74b67c9-899c-41bc-a8a1-8f817c4f6d2c/) [[1.2]](https://consensus.app/papers/lei-chen-spider-20-evaluating-language-models-on-realworld/w:b74b67c9-899c-41bc-a8a1-8f817c4f6d2c/). BIRD itself was built to expose database *values* rather than schema alone, and its original ChatGPT baseline reached 40.08% execution accuracy against 92.96% human [[2.1]](https://consensus.app/papers/li-hui-can-llm-already-serve-as-a-database-interface-a/w:766db23a-f0ed-496c-9412-4780f6d58f51/) [[2.2]](https://consensus.app/papers/li-hui-can-llm-already-serve-as-a-database-interface-a/w:766db23a-f0ed-496c-9412-4780f6d58f51/). Spider established the cross-database split that makes generalization measurable, with the best early model at 9.7% exact match [[3.1]](https://consensus.app/papers/yu-zhang-spider-a-largescale-humanlabeled-dataset-for/w:bd9fee7d-b3ff-4ba2-9d89-8ab910ebcbaa/) [[3.2]](https://consensus.app/papers/yu-zhang-spider-a-largescale-humanlabeled-dataset-for/w:bd9fee7d-b3ff-4ba2-9d89-8ab910ebcbaa/).

These headline numbers are not transferable to a small fixed SQLite schema. Spider 2.0's difficulty is driven by long context, dialect documentation, and project codebases [[1.3]](https://consensus.app/papers/lei-chen-spider-20-evaluating-language-models-on-realworld/w:b74b67c9-899c-41bc-a8a1-8f817c4f6d2c/) [[4.1]](https://consensus.app/papers/hong-yuan-nextgeneration-database-interfaces-a-survey-of/w:97de63e8-f4e7-4218-9af4-df74ef508438/), none of which a single-venue POS schema presents. A survey of LLM-based text-to-SQL confirms the field's datasets and metrics are organized around schema comprehension and question understanding at scale [[4.2]](https://consensus.app/papers/hong-yuan-nextgeneration-database-interfaces-a-survey-of/w:97de63e8-f4e7-4218-9af4-df74ef508438/) [[4.3]](https://consensus.app/papers/hong-yuan-nextgeneration-database-interfaces-a-survey-of/w:97de63e8-f4e7-4218-9af4-df74ef508438/), and an earlier taxonomy survey notes that benchmark quality and evaluation methodology vary widely across datasets [[5.1]](https://consensus.app/papers/katsogiannismeimarakis-koutrika-a-survey-on-deep-learning-approaches-for-texttosql/w:5235b831-b8ed-45b8-a011-2d53190bb678/) [[5.2]](https://consensus.app/papers/katsogiannismeimarakis-koutrika-a-survey-on-deep-learning-approaches-for-texttosql/w:5235b831-b8ed-45b8-a011-2d53190bb678/).

| Benchmark | Scale / setting | Reported result | Relevance to local POS reporting |
|---|---|---|---|
| Spider 1.0 | 10,181 questions, 200 DBs, cross-domain split | 9.7% exact match, early models [[3.1]](https://consensus.app/papers/yu-zhang-spider-a-largescale-humanlabeled-dataset-for/w:bd9fee7d-b3ff-4ba2-9d89-8ab910ebcbaa/) | Low: single-schema task is far easier |
| BIRD | 12,751 pairs, 95 DBs, 33.4 GB, value-grounded | ChatGPT 40.08% EX vs 92.96% human [[2.1]](https://consensus.app/papers/li-hui-can-llm-already-serve-as-a-database-interface-a/w:766db23a-f0ed-496c-9412-4780f6d58f51/) | Moderate: value grounding mirrors real POS data |
| Spider 2.0 | 632 enterprise workflows, 1,000+ columns | o1-preview agent 21.3% [[1.1]](https://consensus.app/papers/lei-chen-spider-20-evaluating-language-models-on-realworld/w:b74b67c9-899c-41bc-a8a1-8f817c4f6d2c/) | Low: complexity far exceeds a POS schema |
| Spider 2.0-Lite | Open-source-LLM subset | 33.09% with LinkAlign + DIN-SQL [[6.1]](https://consensus.app/papers/wang-liu-linkalign-scalable-schema-linking-for-realworld/w:ef3af839-5b4c-49f2-b456-278532f85282/) | Moderate: closest open-model datapoint |
| SynSQL (synthetic DBs) | Spider, BIRD, Spider 2.0-SQLite | 3–14% EX drop vs static evaluation [[7.1]](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/) | High: fixture sensitivity is the core risk |

**Figure 1:** Comparison of benchmark scale and reported execution accuracy

## Small Models, Constraint Mechanisms, and Abstention

The strongest evidence for the project's central hypothesis comes from template-constrained decoding. TeCoD converts historical NL–SQL pairs into reusable templates, selects them with a fine-tuned NLI model, and enforces the chosen template through grammar-constrained decoding, yielding up to 36% higher execution accuracy than in-context learning and 2.2× lower latency on matched queries [[8.1]](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/) [[8.2]](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/) [[8.3]](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/). This is the closest published analogue to "approved reports with typed parameters," and it is a December 2025 journal publication rather than a preprint.

A metadata-aware system built specifically for resource-constrained self-service BI reports 93.75% validity, 81.25% execution accuracy, and 81.25% test-suite accuracy using locally deployed Qwen 2.5 3B and 7B variants, with weaker performance on multi-table queries [[9.1]](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/) [[9.2]](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/). That is the single most directly relevant datapoint for a local small-model deployment, though it is a conference paper with zero citations and no independent replication.

- **Schema linking is the bottleneck**, not SQL syntax: LinkAlign targets database retrieval and schema-item grounding for thousand-column schemas [[6.2]](https://consensus.app/papers/wang-liu-linkalign-scalable-schema-linking-for-realworld/w:ef3af839-5b4c-49f2-b456-278532f85282/) [[6.3]](https://consensus.app/papers/wang-liu-linkalign-scalable-schema-linking-for-realworld/w:ef3af839-5b4c-49f2-b456-278532f85282/).
- **Abstention can be made probabilistic**: RTS uses conformal prediction on hidden layers at the schema-linking branching point to trigger abstention or human handoff [[10.1]](https://consensus.app/papers/chen-chen-reliable-texttosql-with-adaptive-abstention/w:fcc0c7cd-64ad-4801-9849-fb444eed8d0e/) [[10.2]](https://consensus.app/papers/chen-chen-reliable-texttosql-with-adaptive-abstention/w:fcc0c7cd-64ad-4801-9849-fb444eed8d0e/).
- **Governed semantics suppress hallucination**: GROUND binds intent to approved metrics and abstains on unanswerable requests [[11.1]](https://consensus.app/papers/pillai-ground-reducing-hallucinations-in-llmbased/w:57b8f7e0-91cb-4ca2-83de-a12ffc1fd5f8/).
- **Structured output is not semantic safety**: schema-valid JSON still carried near-20% semantic error in the strongest model [[12.1]](https://consensus.app/papers/li-when-json-is-not-enough-semantic-reliability-of/w:f8871ec4-d4a8-4aaa-9549-e289800ce8aa/) [[12.2]](https://consensus.app/papers/li-when-json-is-not-enough-semantic-reliability-of/w:f8871ec4-d4a8-4aaa-9549-e289800ce8aa/).

Request flow. A natural-language question is resolved by an LLM with access to both the warehouse schema (DDL) and the semantic-layer document. The model produces SQL that is executed against the warehouse; results are returned to the user. [[13]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/)

*How to read: Read left to right: a natural-language question enters the model alongside both the warehouse schema and the semantic-layer document, and the model emits SQL that is executed against the warehouse before results return to the user.*
**Figure 2:** Request flow for semantic-layer-grounded natural-language analytics

## Semantic Layers, Robustness, and Annotation Reliability

Adding a 4 KB hand-authored semantic-layer document improved accuracy by 17–23 percentage points across three frontier models, and model choice within tier accounted for essentially none of the variance [[13.1]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/) [[13.2]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/). The same paper situates this within a band of independent effects: BIRD's +20 pp from one sentence of external knowledge evidence [[13.3]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/), and a +70 pp gain from a business-context document in a pharmacovigilance setting [[13.4]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/). Critically, semantic-layer failures tend to be refusals while text-to-SQL failures are confident wrong numbers [[13.5]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/).

Robustness is the weakest link for free-form generation. Schema-aligned paraphrasing of Spider queries dropped LLaMa3.3-70B from 77.11% to 66.9% and LLaMa3.1-8B from 62.9% to 42.5%, with smaller models disproportionately affected [[14.1]](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/) [[14.2]](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/). SynSQL's synthetic-database stress test produced 3–14% execution-accuracy drops across ten models, exposing errors masked by fixed benchmark fixtures [[7.1]](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/) [[7.2]](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/). Benchmark annotation itself is unreliable: GBV-SQL documents pervasive "Gold Errors" in ground truth and reports 96.5% dev / 97.6% test Spider accuracy only after removing flawed examples [[15.1]](https://consensus.app/papers/chen-wang-gbvsql-guided-generation-and-sql2text/w:a22d62ae-43cd-4b5c-a042-c459d7c3f1e3/) [[15.2]](https://consensus.app/papers/chen-wang-gbvsql-guided-generation-and-sql2text/w:a22d62ae-43cd-4b5c-a042-c459d7c3f1e3/).

We begin by extracting the gold SQL query and its associated schema from a benchmark NL2SQL test set. A SQL2NL model is then used to generate k paraphrased natural language queries. Each paraphrase is semantically validated against the original query to ensure meaning preservation. The validated paraphrases are subsequently fed into the NL2SQL model to produce predicted SQL queries. Robustness is measured using execution-match accuracy across the paraphrases. While SQL2NL and NL2SQL can in principle be treated as separate modeling tasks, in this study we employ a single unified model for both directions. [[14]](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/)

*How to read: Read top to bottom: gold SQL and schema are extracted, a SQL2NL model generates k paraphrases, each is semantically validated against the original, then fed back to the NL2SQL model and scored by execution-match accuracy.*
**Figure 3:** Paraphrase-based robustness evaluation pipeline for NL2SQL models

## Evidence Coverage Across the Research Question

| | Execution accuracy | Robustness | Latency | Apple Silicon |
|---|---|---|---|---|
| Template decoding |  |  |  |  |
| Typed parameters |  |  |  |  |
| Free text-to-SQL |  |  |  |  |
| Abstention |  |  |  |  |
| Local quantization |  |  |  |  |

The most striking gap is the bottom row: no retrieved paper measures quantized model performance on Apple Silicon for text-to-SQL. The only Apple Silicon evidence is a System Dynamics benchmark on an M3 Ultra with 512 GB, which found backend choice (llama.cpp vs MLX) mattered more than quantization level, and that MLX does not enforce JSON schema constraints while llama.cpp grammar-constrained sampling does [[16.1]](https://consensus.app/papers/leitch-benchmarking-system-dynamics-ai-assistants-cloud/w:89be6748-2a58-4cee-b55d-c8bc098931c9/) [[16.2]](https://consensus.app/papers/leitch-benchmarking-system-dynamics-ai-assistants-cloud/w:89be6748-2a58-4cee-b55d-c8bc098931c9/). That machine has 32× the memory of the target M4, so even this evidence does not transfer. The second gap is typed-parameter selection: no paper isolates "model picks parameters for an approved report" as a condition, though TeCoD's template enforcement is the nearest mechanism [[8.4]](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/). Third, abstention is studied at the schema-linking stage [[10.3]](https://consensus.app/papers/chen-chen-reliable-texttosql-with-adaptive-abstention/w:fcc0c7cd-64ad-4801-9849-fb444eed8d0e/) and at the governance layer [[11.2]](https://consensus.app/papers/pillai-ground-reducing-hallucinations-in-llmbased/w:57b8f7e0-91cb-4ca2-83de-a12ffc1fd5f8/), but never for recurring restaurant questions where the correct behavior is often "this is a known report, fill these three slots."

## Proposed Benchmark Protocol and Implementation Decisions

*The following are proposals derived from the evidence, not findings.*

**Protocol.** Build a 200–400 item gold set of recurring POS questions across ≥3 synthetic venues, each with a canonical SQL and a fixture-varied twin (shifted dates, added venues, renamed items). Score four arms: (1) deterministic templates, (2) free-form read-only text-to-SQL, (3) typed-parameter selection over approved reports, (4) arm 3 plus abstention. Report execution accuracy, test-suite accuracy, unsafe-answer rate, and p50/p95 latency per arm. Include a paraphrase arm mirroring the SQL2NL protocol [[14.3]](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/) and a fixture-swap arm mirroring SynSQL [[7.3]](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/).

**Implementation decisions.** Enforce read-only execution with a deterministic validation layer that rejects any DDL/DML, as the schema-first retrieval-augmented system does [[17.1]](https://consensus.app/papers/kaur-batth-leveraging-large-language-models-for-context-aware/w:60145cf8-fa40-493a-9ad7-ae46b83ceb25/). Prefer grammar-constrained decoding over prompt-level JSON instructions given the backend finding [[16.1]](https://consensus.app/papers/leitch-benchmarking-system-dynamics-ai-assistants-cloud/w:89be6748-2a58-4cee-b55d-c8bc098931c9/). Treat structured output as an interface layer only and add domain verification with fail-closed execution [[12.1]](https://consensus.app/papers/li-when-json-is-not-enough-semantic-reliability-of/w:f8871ec4-d4a8-4aaa-9549-e289800ce8aa/). Route simple recurring questions to the smallest model and reserve larger models for complex joins [[9.3]](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/). Expect the semantic-layer document, not model scale, to carry most of the accuracy gain [[13.2]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/).

**Prioritized reading.** (1) TeCoD [[8.1]](https://consensus.app/papers/jivani-maheshwari-reliable-answers-for-recurring-questions-boosting/w:ef6e5685-da83-449e-9968-d24495b9d67e/); (2) the metadata-aware SLM BI system [[9.1]](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/); (3) the semantic-layer paired benchmark [[13.1]](https://consensus.app/papers/rumiantsau-fokeev-semantic-layers-for-reliable-llmpowered-data/w:a8caadcb-828c-46f7-b4d3-324b0b1b2228/); (4) GROUND [[11.1]](https://consensus.app/papers/pillai-ground-reducing-hallucinations-in-llmbased/w:57b8f7e0-91cb-4ca2-83de-a12ffc1fd5f8/); (5) SQL2NL robustness [[14.1]](https://consensus.app/papers/safarzadeh-oroojlooy-evaluating-nl2sql-via-sql2nl/w:3f654649-e9c1-490f-970e-e61b6b431495/); (6) SynSQL [[7.1]](https://consensus.app/papers/habibollah-rafiei-synsql-synthesizing-relational-databases-for/w:1a9f3181-8e47-4719-9052-9289804a4418/); (7) RTS abstention [[10.1]](https://consensus.app/papers/chen-chen-reliable-texttosql-with-adaptive-abstention/w:fcc0c7cd-64ad-4801-9849-fb444eed8d0e/); (8) the Apple Silicon backend study [[16.1]](https://consensus.app/papers/leitch-benchmarking-system-dynamics-ai-assistants-cloud/w:89be6748-2a58-4cee-b55d-c8bc098931c9/).

**Uncertainty.** No retrieved study tests a ≤3B quantized model on 16 GB unified memory for SQL generation; the 3B result at 81.25% execution accuracy [[9.1]](https://consensus.app/papers/wiranata-girsang-a-reproducible-and-adaptive-metadataaware/w:4ca27838-55d7-4581-9d64-79395904599f/) used unspecified hardware. Whether that number survives 4-bit quantization on an M4 is unknown. Local data flow is an architecture assumption of this design, not a compliance claim.

## Bibliography

1. Chen, K., Chen, Y., Koudas, N., & Yu, X. (2025). Reliable Text-to-SQL with Adaptive Abstention. *PACMMOD*. https://doi.org/10.1145/3709719
2. Lei, F., et al. (2025). Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows. *ICLR*. https://doi.org/10.48550/arxiv.2411.07763
3. Ma, P., et al. (2025). SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning. *arXiv*. https://doi.org/10.48550/arxiv.2504.08600
4. Katsogiannis-Meimarakis, G., & Koutrika, G. (2023). A survey on deep learning approaches for text-to-SQL. *The VLDB Journal*. https://doi.org/10.1007/s00778-022-00776-8
5. Leitch, T. (2026). Benchmarking System Dynamics AI Assistants: Cloud Versus Local LLMs on CLD Extraction and Discussion. *arXiv*. https://doi.org/10.48550/arxiv.2604.18566
6. Li, J., et al. (2023). Can LLM Already Serve as A Database Interface? BIRD. *NeurIPS*. https://doi.org/10.52202/075280-1835
7. Jivani, S., Maheshwari, S., & Sarawagi, S. (2025). Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding. *PACMMOD*. https://doi.org/10.1145/3769822
8. Sharma, R., & Mehta, M. (2025). Small Language Models for Agentic Systems: A Survey. *arXiv*. https://doi.org/10.48550/arxiv.2510.03847
9. Yu, T., et al. (2018). Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL. *EMNLP*. https://doi.org/10.18653/v1/d18-1425
10. Rumiantsau, M., & Fokeev, I. (2026). Semantic Layers for Reliable LLM-Powered Data Analytics. *arXiv*. https://doi.org/10.48550/arxiv.2604.25149
11. Habibollah, M., & Rafiei, D. (2026). SynSQL: Synthesizing Relational Databases for Robust Evaluation of Text-to-SQL Systems. *arXiv*. https://doi.org/10.48550/arxiv.2604.27261
12. Hong, Z., et al. (2025). Next-Generation Database Interfaces: A Survey of LLM-Based Text-to-SQL. *IEEE TKDE*. https://doi.org/10.1109/tkde.2025.3609486
13. Wang, Y., Liu, P., & Yang, X. (2025). LinkAlign: Scalable Schema Linking for Real-World Large-Scale Multi-Database Text-to-SQL. *arXiv*. https://doi.org/10.48550/arxiv.2503.18596
14. Chen, D., et al. (2026). GBV-SQL: Guided Generation and SQL2Text Back-Translation Validation for Multi-Agent Text2SQL. *ACL*. https://doi.org/10.18653/v1/2026.acl-long.837
15. Wiranata, J. A., & Girsang, A. S. (2026). A Reproducible and Adaptive Metadata-Aware Text-to-SQL System Using Small Language Models for Resource-Constrained Self-Service BI. *IncoSST*. https://doi.org/10.1109/incosst69426.2026.11709604
16. Li, Y. (2026). When JSON Is Not Enough: Semantic Reliability of Schema-Constrained LLM Ordering Agents. *arXiv*. https://doi.org/10.48550/arxiv.2607.18261
17. Dai, Y., et al. (2026). ReEx-SQL: Reasoning with Execution-Aware Reinforcement Learning for Text-to-SQL. *ACL*. https://doi.org/10.18653/v1/2026.acl-long.35
18. Kaur, L., Batth, J. S., & Pundir, M. (2026). Leveraging Large Language Models for Context Aware Text-to-SQL Generation. *ICITSIF*. https://doi.org/10.1109/icitsif69060.2026.11608966
19. Sasidharan Pillai, A. (2026). GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions. *SSRN*. https://doi.org/10.2139/ssrn.7235359
20. Safarzadeh, M., Oroojlooy, A., & Roth, D. (2025). Evaluating NL2SQL via SQL2NL. *Findings of EMNLP*. https://doi.org/10.18653/v1/2025.findings-emnlp.1031
 
_These search results were found and analyzed using Consensus, an AI-powered search engine for research. Try it at https://consensus.app. © 2026 Consensus NLP, Inc. Personal, non-commercial use only; redistribution requires copyright holders’ consent._
 
## References
 
`1.` Lei F, Chen J, Ye Y, et al. Spider 2.0: Evaluating Language Models on Real-World Enterprise Text-to-SQL Workflows. *International Conference on Learning Representations.* 2025;abs/2411.07763. doi:10.48550/arxiv.2411.07763
 
> [1.1] Our evaluations indicate that based on o1-preview, our code agent framework successfully solves only 21.3% of the tasks, compared with 91.2% on Spider 1.0 and 73.0% on BIRD. (Abstract)
 
> [1.2] We introduce Spider 2.0, an evaluation framework comprising 632 real-world text-to-SQL workflow problems derived from enterprise-level database use cases. (Abstract)
 
> [1.3] We show that solving problems in Spider 2.0 frequently requires understanding and searching through database metadata, dialect documentation, and even project-level codebases. (Abstract)
 
`2.` Li J, Hui B, Qu G, et al. Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs. *neural information processing systems.* 2023;abs/2305.03111:42330-42357. doi:10.52202/075280-1835
 
> [2.1] Furthermore, even the most effective text-to-SQL models, i.e. ChatGPT, only achieves 40.08% in execution accuracy, which is still far from the human result of 92.96%, proving that challenges still stand. (Abstract)
 
> [2.2] Our emphasis on database values highlights the new challenges of dirty database contents, external knowledge between NL questions and database contents, and SQL efficiency, particularly in the context of massive databases. (Abstract)
 
`3.` Yu T, Zhang R, Yang K, et al. Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task. *Conference on Empirical Methods in Natural Language Processing (EMNLP).* 2018;abs/1809.08887:3911-3921. doi:10.18653/v1/d18-1425
 
> [3.1] We experiment with various state-of-the-art models and the best model achieves only 9.7% exact matching accuracy on a database split setting. (Abstract)
 
> [3.2] We define a new complex and cross-domain semantic parsing and text-to-SQL task so that different complicated SQL queries and databases appear in train and test sets. (Abstract)
 
`4.` Hong Z, Yuan Z, Zhang Q, et al. Next-Generation Database Interfaces: A Survey of LLM-Based Text-to-SQL. *IEEE Transactions on Knowledge and Data Engineering.* 2025;37:7328-7345. doi:10.1109/tkde.2025.3609486
 
> [4.1] Gold-standard queries in this benchmark average close to 150 tokens, far surpassing previous datasets in both length and complexity. (Body)
 
> [4.2] Generating accurate SQL from users’ natural language questions (text-to-SQL) remains a long-standing challenge due to the complexities involved in user question understanding, database schema comprehension, and SQL generation. (Abstract)
 
> [4.3] Next, we introduce the datasets and metrics designed to evaluate text-to-SQL systems. (Abstract)
 
`5.` Katsogiannis-Meimarakis G, Koutrika G. A survey on deep learning approaches for text-to-SQL. *The VLDB Journal.* 2023;32:905-936. doi:10.1007/s00778-022-00776-8
 
> [5.1] This section provides an overview of various text-to-SQL datasets (summarised in Table 2), covering either a single or multiple domains, as well as the evaluation methodologies for comparing the system predictions to the ground truth. (Body)
 
> [5.2] These are the first large-scale, multi-domain benchmarks that made it possible to train and evaluate neural text-to-SQL systems and provided a common tool to compare different systems easily. (Body)
 
`6.` Wang Y, Liu P, Yang X. LinkAlign: Scalable Schema Linking for Real-World Large-Scale Multi-Database Text-to-SQL. *arXiv.* 2025. doi:10.48550/arxiv.2503.18596
 
> [6.1] Notably, it improves the overall Text-to-SQL pipeline and achieves a new state-of-the-art score of 33.09% on the Spider 2.0-Lite benchmark using only open-source LLMs, ranking first on the leaderboard at the time of submission. (Abstract)
 
> [6.2] Through error analysis, we identify two major challenges in schema linking: (1) Database Retrieval: accurately selecting the target database from a large schema pool, while effectively filtering out irrelevant ones; and (2) Schema Item Grounding: precisely identifying the relevant tables and columns within complex and often redundant schemas for SQL generation. (Abstract)
 
> [6.3] Based on these, we introduce LinkAlign, a novel framework tailored for large-scale databases with thousands of fields. (Abstract)
 
`7.` Habibollah M, Rafiei D. SynSQL: Synthesizing Relational Databases for Robust Evaluation of Text-to-SQL Systems. *arXiv.* 2026;abs/2604.27261. doi:10.48550/arxiv.2604.27261
 
> [7.1] Across ten text-to-SQL models on Spider, BIRD, and Spider 2.0, SynSQL-generated databases reveal performance drops of 3-14% compared to static evaluation, exposing errors masked by benchmark artifacts. (Abstract)
 
> [7.2] In practice, this assumption is fragile, and execution outcomes can depend heavily on the specific database instance (Mitsopoulou & Koutrika, 2025; Renggli et al., 2025). (Introduction)
 
> [7.3] We introduce SynSQL, a framework that synthesizes test databases conditioned on question-schema alignment rather than gold SQL queries. (Abstract)
 
`8.` Jivani S, Maheshwari S, Sarawagi S. Reliable Answers for Recurring Questions: Boosting Text-to-SQL Accuracy with Template Constrained Decoding. *Proceedings of the ACM on Management of Data.* 2025;3:1-26. doi:10.1145/3769822
 
> [8.1] Together, these components yield up to 36% higher execution accuracy than in-context learning (ICL) and 2.2× lower latency on matched queries. (Abstract)
 
> [8.2] TeCoD converts historical NL-SQL pairs into reusable templates and introduces a robust template selection module that uses a fine-tuned natural language inference model to match or reject queries efficiently. (Abstract)
 
> [8.3] Once the template is selected, TeCoD enforces it during SQL generation through grammar-constrained decoding, implemented via a novel partitioned strategy that ensures both syntactic validity and efficiency. (Abstract)
 
> [8.4] We introduce Template Constrained Decoding (TeCoD), a system that addresses these limitations by harnessing the recurrence of query patterns in labeled workloads. (Abstract)
 
`9.` Wiranata JA, Girsang AS. A Reproducible and Adaptive Metadata-Aware Text-to-SQL System Using Small Language Models for Resource-Constrained Self-Service BI. *International Conference on Smart Science and Technology (IncoSST).* 2026. doi:10.1109/incosst69426.2026.11709604
 
> [9.1] Using Qwen 2.5-Instruct with 3B and 7B parameter variants, the system achieves 93.75% validity accuracy, 81.25% execution accuracy, and 81.25% test-suite accuracy. (Abstract)
 
> [9.2] The system performs well on simple and moderately complex single-table queries but is less consistent on advanced multi-table queries. (Abstract)
 
> [9.3] The architecture also uses the Model Context Protocol (MCP) as a standardized interface between the model and the database access layer, while an automatic router directs simpler questions to a model with fewer parameters and more complex questions to one with more parameters. (Abstract)
 
`10.` Chen K, Chen Y, Koudas N, Yu X. Reliable Text-to-SQL with Adaptive Abstention. *Proceedings of the ACM on Management of Data.* 2025;3:1-30. doi:10.1145/3709719
 
> [10.1] A vital component of RTS is the Branching Point Prediction (BPP) which utilizes statistical conformal techniques on the hidden layers of the LLM model for schema linking, providing probabilistic guarantees on schema linking accuracy. (Abstract)
 
> [10.2] We present Reliable Text-to-SQL (RTS), a novel framework that enhances query generation reliability by incorporating abstention and human-in-the-loop mechanisms. (Abstract)
 
> [10.3] It autonomously detects potential errors during the answer generation process and responds by either abstaining or engaging in user interaction. (Abstract)
 
`11.` Pillai AS. GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions. *SSRN Electronic Journal.* 2026;abs/2608.26157. doi:10.2139/ssrn.7235359
 
> [11.1] This paper introduces GROUND (Governed Retrieval Over Unified Normalized Definitions), which constrains LLM-generated analytics to a governed semantic layer-supplying approved definitions, binding intent to approved metrics and dimensions under grain and join constraints, and validating every query against schema, metric, join, grain, filter, security, and cost rules before execution, retrying on violations and abstaining when a request is unanswerable. (Abstract)
 
> [11.2] GROUND's enforced guarantees (filters, row-level security) hold with zero violations on every model-the benefit is not model-specific-while judgment-dependent behaviors (refusing an undefined metric, choosing to clarify) remain fallible even on the strongest model. (Abstract)
 
`12.` Li Y. When JSON Is Not Enough: Semantic Reliability of Schema-Constrained LLM Ordering Agents. *arXiv.* 2026;abs/2607.18261. doi:10.48550/arxiv.2607.18261
 
> [12.1] In the strongest model, both modes achieve 100% schema validity, yet semantic success remains near 80%; in weaker models, schema-valid unsafe acceptances occur in double digits. (Abstract)
 
> [12.2] JSON Schema and provider-level structured-output modes are useful because they remove a large class of parse failures, but they do not by themselves decide whether the object is a safe, faithful transaction. (Abstract)
 
`13.` Rumiantsau M, Fokeev I. Semantic Layers for Reliable LLM-Powered Data Analytics: A Paired Benchmark of Accuracy and Hallucination Across Three Frontier Models. *arXiv.* 2026;abs/2604.25149. doi:10.48550/arxiv.2604.25149
 
> [13.1] Adding the document improves accuracy by +17 to +23 percentage points across all three models. (Abstract)
 
> [13.2] The presence of the semantic-layer document accounts for essentially all of the significant variance; model choice within tier does not. (Abstract)
 
> [13.3] BIRD reports a +20-percentage-point gain from providing one sentence of 'external knowledge evidence,' consistent across every tested model class (Li et al., 2023). (Body)
 
> [13.4] On 60 pharmacovigilance NL queries against Bayer's internal data, GPT-4 achieves 8.3% accuracy with schema alone and 78.3% with a business-context document - a +70 pp gain. (Body)
 
> [13.5] The most consequential qualitative observation is that semantic-layer failures are typically refusals ('can't answer that'), while text-to-SQL failures are confident wrong numbers - the direct analog of our silent-vs-explicit-failure framing. (Body)
 
`14.` Safarzadeh M, Oroojlooy A, Roth D. Evaluating NL2SQL via SQL2NL. *Findings of the Association for Computational Linguistics: EMNLP (Findings of EMNLP).* 2025;abs/2509.04657:18954-18968. doi:10.18653/v1/2025.findings-emnlp.1031
 
> [14.1] For example, LLaMa3.3-70B exhibits a 10.23% drop in execution accuracy (from 77.11% to 66.9%) on paraphrased Spider queries, while LLaMa3.1-8B suffers an even larger drop of nearly 20% (from 62.9% to 42.5%). (Abstract)
 
> [14.2] Smaller models (e.g., GPT-4o mini) are disproportionately affected. (Abstract)
 
> [14.3] We propose a novel schema-aligned paraphrasing framework that leverages SQL-to-NL (SQL2NL) to automatically generate semantically equivalent, lexically diverse queries while maintaining alignment with the original schema and intent. (Abstract)
 
`15.` Chen D, Wang X, Ren S,  Q, Zhao P, Liu A. GBV-SQL: Guided Generation and SQL2Text Back-Translation Validation for Multi-Agent Text2SQL. *Proceedings of the conference - Association for Computational Linguistics. Meeting.* 2026. doi:10.18653/v1/2026.acl-long.837
 
> [15.1] We introduce a formal typology for"Gold Errors", which are pervasive flaws in the ground-truth data, and demonstrate how they obscure true model performance. (Abstract)
 
> [15.2] After removing flawed examples, GBV-SQL achieves 96.5% (dev) and 97.6% (test) execution accuracy on the Spider benchmark. (Abstract)
 
`16.` Leitch T. Benchmarking System Dynamics AI Assistants: Cloud Versus Local LLMs on CLD Extraction and Discussion. *arXiv.* 2026;abs/2604.18566. doi:10.48550/arxiv.2604.18566
 
> [16.1] We find that backend choice has larger practical impact than quantization level: mlx\_lm does not enforce JSON schema constraints, requiring explicit prompt-level JSON instructions, while llama.cpp grammar-constrained sampling handles JSON reliably but causes indefinite generation on long-context prompts for dense models. (Abstract)
 
> [16.2] \ MLX (mlx\_lm) backends, and quantization levels (Q3 / Q4\_K\_M / MLX-3bit / MLX-4bit / MLX-6bit) across the same underlying model families. (Abstract)
 
`17.` Kaur L, Batth JS, Pundir M. Leveraging Large Language Models for Context Aware Text-to-SQL Generation. *IEEE International Conference on Intelligent Technologies for a Sustainable and Inclusive Future (ICITSIF).* 2026. doi:10.1109/icitsif69060.2026.11608966
 
> [17.1] Large language models, which are Gemini 2.5 Flash and Mistral-7B-Instruct, are used to create SQL queries, which are flexible enough to be deployed both in cloud-based and local systems.An important asset of this work is that it will provide a deterministic SQL validation layer, which ensures that it is strictly compliant with the schema, and the execution of the commands is read-only by prohibiting commands that alter the database (DELETE, DROP, UPDATE, ALTER, TRUNCATE, etc.). (Abstract)
