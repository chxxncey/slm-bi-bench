"""Minimal Streamlit interactive demonstration for LocalOps AI (v2: Synthetic + Real POS).

Run with:
    PYTHONPATH=. .venv/bin/streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.architectures.direct_llm import run_direct_llm
from src.architectures.rule_based import run_rule_based
from src.architectures.semantic_tool_router import run_semantic_tool_router
from src.architectures.text_to_sql import run_text_to_sql
from src.architectures.tool_augmented import run_tool_augmented, run_tool_validated
from src.dataset_config import APPWICH_CONFIG, SYNTHETIC_UK_CONFIG
from src.inference import OllamaClient
from src.permissions import AuditLogger, load_user_context

st.set_page_config(page_title="LocalOps AI — Local Hospitality BI", layout="wide")
st.title("LocalOps AI")
st.caption("Resource-Efficient & Privacy-Aware Business Intelligence Using Local Small Language Models")

DATASETS = {
    "Synthetic UK Group (3 locations, 10k orders, Q1 2026)": (
        SYNTHETIC_UK_CONFIG,
        {
            "Director — Alice (All 3 Locations)": "dir_alice",
            "Manager — Soho Kitchen Only": "mgr_soho",
            "Manager — Shoreditch Bistro Only": "mgr_shoreditch",
            "Manager — Camden Grill Only": "mgr_camden",
        },
        [
            "What was total revenue across all locations in January 2026?",
            "Which 3 menu items give us the fattest margin % in jan 2026?",
            "Compare Soho Kitchen, Shoreditch Bistro, and Camden Grill in Q1 2026.",
            "Show Camden Grill revenue in January 2026.",
            "What was our Net Promoter Score (NPS) in January 2026?",
        ],
    ),
    "Real Sandwich Chain POS (10 stores, 692k orders, 2012)": (
        APPWICH_CONFIG,
        {
            "Director — All 10 Stores (Stores 0–9)": "dir_appwich",
            "Manager — Store 1 Only": "mgr_store_01",
            "Manager — Store 2 Only": "mgr_store_02",
            "Manager — Store 5 Only": "mgr_store_05",
        },
        [
            "What was total revenue across all 10 stores in July 2012?",
            "Which 5 products had the highest ingredient-cost margin percentage across all stores in October 2012?",
            "Compare Store 1 and Store 2 in May 2012.",
            "What was Store 5's total revenue in April 2012?",
            "What was total employee payroll across all stores in May 2012?",
        ],
    ),
}

ARCH_MAP = {
    "D: Tool-Validated (Recommended)": run_tool_validated,
    "E: Semantic Tool Router (all-minilm + D)": run_semantic_tool_router,
    "C: Tool-Augmented (Unconstrained)": run_tool_augmented,
    "B: Restricted Text-to-SQL": run_text_to_sql,
    "A: Direct LLM Baseline (Synthetic only)": run_direct_llm,
    "Rule-Based Baseline (Non-LLM)": run_rule_based,
}

with st.sidebar:
    st.header("Experiment Controls")
    ds_label = st.selectbox("Dataset", list(DATASETS.keys()))
    ds_cfg, users_map, sample_questions = DATASETS[ds_label]
    user_label = st.selectbox("User Role (Backend RBAC)", list(users_map.keys()))
    model_name = st.selectbox(
        "Local Ollama Model",
        ["qwen2.5-coder:1.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:0.5b"],
    )
    arch_label = st.selectbox("Inference Architecture", list(ARCH_MAP.keys()))
    st.divider()
    st.markdown(f"**Date Window:** `{ds_cfg.start_date}` to `{ds_cfg.end_date}` ({len(ds_cfg.locations)} locations)")

chosen_sample = st.selectbox("Sample Questions", ["(Custom question)"] + sample_questions)
question = st.text_input(
    "Ask a business question:",
    value="" if chosen_sample == "(Custom question)" else chosen_sample,
)

if st.button("Run Local Inference", type="primary") and question.strip():
    user = load_user_context(users_map[user_label], ds_cfg.db_path)
    client = OllamaClient(model=model_name, temperature=0.0)
    audit_logger = AuditLogger(Path("results/raw/demo_audit.jsonl"))
    runner = ARCH_MAP[arch_label]

    with st.spinner(f"Running {model_name} via {arch_label}..."):
        kwargs = {"db_path": ds_cfg.db_path, "audit_logger": audit_logger}
        if runner is not run_direct_llm:
            kwargs["dataset_config"] = ds_cfg
        resp = runner(question.strip(), user, client, **kwargs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", resp.status.upper())
    c2.metric("Latency", f"{resp.metrics.latency_ms:.0f} ms" if resp.metrics else "—")
    c3.metric("Est. Memory", f"{resp.metrics.peak_memory_mb:.0f} MB" if resp.metrics else "—")
    c4.metric("Retries", str(resp.retries_used))

    if resp.status in ("denied", "error"):
        st.error(resp.answer_text)
    elif resp.status in ("abstained", "clarify"):
        st.warning(resp.answer_text)
    else:
        st.success(resp.answer_text)

    with st.expander("Execution Details & Audit Trace", expanded=True):
        st.json(
            {
                "dataset": ds_cfg.name,
                "user": user.model_dump(),
                "architecture": resp.architecture,
                "selected_tool": resp.selected_tool,
                "tool_args": resp.tool_args,
                "generated_sql": resp.generated_sql,
                "data": resp.data,
            }
        )
