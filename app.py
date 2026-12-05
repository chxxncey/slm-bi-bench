"""Minimal Streamlit interactive demonstration for LocalOps AI.

Run with:
    PYTHONPATH=. .venv/bin/streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from src.architectures.direct_llm import run_direct_llm
from src.architectures.text_to_sql import run_text_to_sql
from src.architectures.tool_augmented import run_tool_augmented, run_tool_validated
from src.database import DEFAULT_DB_PATH
from src.inference import OllamaClient
from src.permissions import AuditLogger, load_user_context

st.set_page_config(page_title="LocalOps AI — Local Hospitality BI", layout="wide")
st.title("LocalOps AI")
st.caption("Resource-Efficient & Privacy-Aware Business Intelligence Using Local Small Language Models")

ARCH_MAP = {
    "D: Tool-Validated (Recommended)": run_tool_validated,
    "C: Tool-Augmented (Unconstrained)": run_tool_augmented,
    "B: Restricted Text-to-SQL": run_text_to_sql,
    "A: Direct LLM Baseline": run_direct_llm,
}

USERS = {
    "Director — Alice (All 3 Locations)": "dir_alice",
    "Manager — Soho Kitchen Only": "mgr_soho",
    "Manager — Shoreditch Bistro Only": "mgr_shoreditch",
    "Manager — Camden Grill Only": "mgr_camden",
}

with st.sidebar:
    st.header("Experiment Controls")
    user_label = st.selectbox("User Role (Backend RBAC)", list(USERS.keys()))
    model_name = st.selectbox(
        "Local Ollama Model",
        ["qwen2.5-coder:1.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:0.5b"],
    )
    arch_label = st.selectbox("Inference Architecture", list(ARCH_MAP.keys()))
    st.divider()
    st.markdown("**Dataset Window:** `2026-01-01` to `2026-03-31` (10,000 orders, 3 UK locations)")

sample_questions = [
    "What was total revenue across all locations in January 2026?",
    "Which 5 products had the highest ingredient-cost margin percentage in January 2026?",
    "Compare Soho Kitchen, Shoreditch Bistro, and Camden Grill in Q1 2026.",
    "What were the top 3 peak hours at Soho Kitchen in February 2026?",
    "Show Camden Grill revenue in January 2026.",
    "What was our Net Promoter Score (NPS) in January 2026?",
]

chosen_sample = st.selectbox("Sample HospitalityBench Prompts", ["(Custom question)"] + sample_questions)
question = st.text_input(
    "Ask a business question:",
    value="" if chosen_sample == "(Custom question)" else chosen_sample,
    placeholder="e.g., What were the top 3 products by revenue in March 2026?",
)

if st.button("Run Local Inference", type="primary") and question.strip():
    user = load_user_context(USERS[user_label], DEFAULT_DB_PATH)
    client = OllamaClient(model=model_name, temperature=0.0)
    audit_logger = AuditLogger(Path("results/raw/demo_audit.jsonl"))

    with st.spinner(f"Running {model_name} via {arch_label}..."):
        resp = ARCH_MAP[arch_label](
            question.strip(),
            user,
            client,
            db_path=DEFAULT_DB_PATH,
            audit_logger=audit_logger,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", resp.status.upper())
    c2.metric("Latency", f"{resp.metrics.latency_ms:.0f} ms" if resp.metrics else "—")
    c3.metric("Peak Memory", f"{resp.metrics.peak_memory_mb:.0f} MB" if resp.metrics else "—")
    c4.metric("Retries", str(resp.retries_used))

    if resp.status == "denied":
        st.error(resp.answer_text)
    elif resp.status in ("abstained", "clarify"):
        st.warning(resp.answer_text)
    elif resp.status == "error":
        st.error(resp.answer_text)
    else:
        st.success(resp.answer_text)

    with st.expander("Execution Details & Audit Trace", expanded=True):
        st.json(
            {
                "user": user.model_dump(),
                "architecture": resp.architecture,
                "selected_tool": resp.selected_tool,
                "tool_args": resp.tool_args,
                "generated_sql": resp.generated_sql,
                "data": resp.data,
            }
        )
