"""slm-bi-bench — User-Friendly Local Hospitality BI Frontend (Streamlit).

Design system (following ui-taste / anti-slop-craft):
- Palette: warm-slate dark neutrals (#111214 ground, #191B1F surface, #2A2D34 borders),
  one locked interaction accent (#10B981 emerald), semantic status colors only
  (red #EF4444 denied/error, amber #F59E0B abstain/clarify).
- Shape lock: 8px inputs/buttons, 10px containers/tables. Zero chrome emojis, zero gradients.
- Typography: system sans-serif with tabular-nums on all financial KPIs and tables.
- Structured rendering: every analytical tool renders KPI summaries, formatted tables,
  and charts first; technical audit/SQL trace stays collapsed below.

Run with:
    PYTHONPATH=. .venv/bin/streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import altair as alt
import pandas as pd
import streamlit as st

from src.architectures.direct_llm import run_direct_llm
from src.architectures.rule_based import run_rule_based
from src.architectures.semantic_tool_router import run_semantic_tool_router
from src.architectures.text_to_sql import run_text_to_sql
from src.architectures.tool_augmented import run_tool_augmented, run_tool_validated
from src.dataset_config import APPWICH_CONFIG, DatasetConfig, SYNTHETIC_UK_CONFIG
from src.inference import OllamaClient
from src.permissions import AuditLogger, UserContext, load_user_context
from src.validation import ArchitectureResponse

st.set_page_config(
    page_title="slm-bi-bench — Local Hospitality BI",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, disciplined CSS: tabular numerals, consistent 8px/10px radii, clean spacing
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }
    [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.02em;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #9CA3AF;
    }
    .header-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
        margin-top: -6px;
        margin-bottom: 1.25rem;
    }
    .meta-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
        background: #191B1F;
        border: 1px solid #2A2D34;
        color: #D1D5DB;
    }
    .meta-pill-accent {
        border-color: rgba(16, 185, 129, 0.45);
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.08);
    }
    .meta-pill-restricted {
        border-color: rgba(245, 158, 11, 0.45);
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.08);
    }
    .status-card {
        padding: 1rem 1.2rem;
        border-radius: 10px;
        border: 1px solid #2A2D34;
        background: #191B1F;
        margin-bottom: 1rem;
    }
    .status-denied {
        border-color: rgba(239, 68, 68, 0.45);
        background: rgba(239, 68, 68, 0.08);
    }
    .status-abstained {
        border-color: rgba(245, 158, 11, 0.45);
        background: rgba(245, 158, 11, 0.08);
    }
    .status-title {
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .status-body {
        font-size: 0.88rem;
        color: #D1D5DB;
        line-height: 1.5;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATASETS: dict[str, tuple[DatasetConfig, dict[str, str], list[tuple[str, str]]]] = {
    "Real Sandwich Chain (10 stores · 692k orders · 2012)": (
        APPWICH_CONFIG,
        {
            "Director — All 10 Stores": "dir_appwich",
            "Manager — Store 1 Only": "mgr_store_01",
            "Manager — Store 2 Only": "mgr_store_02",
            "Manager — Store 5 Only": "mgr_store_05",
            "Manager — Store 8 Only": "mgr_store_08",
        },
        [
            ("Compare stores", "Compare all 10 store locations by revenue and operating profit in 2012 (2012-01-01 to 2012-12-31)."),
            ("Top items", "What were the top 5 menu items by revenue across all stores in July 2012?"),
            ("Profit margins", "Which 5 products had the highest ingredient-cost margin percentage across all stores in October 2012?"),
            ("Peak hours", "What were the top 3 peak hours across all stores in July 2012?"),
            ("RBAC test", "What was Store 8's total revenue in July 2012?"),
            ("Unsupported", "What was total employee payroll across all stores in May 2012?"),
        ],
    ),
    "Synthetic UK Group (3 locations · 10k orders · Q1 2026)": (
        SYNTHETIC_UK_CONFIG,
        {
            "Director — All 3 Locations": "dir_alice",
            "Manager — Soho Kitchen Only": "mgr_soho",
            "Manager — Shoreditch Bistro Only": "mgr_shoreditch",
            "Manager — Camden Grill Only": "mgr_camden",
        },
        [
            ("Total revenue", "What was total revenue across all locations in January 2026?"),
            ("Compare sites", "Compare Soho Kitchen, Shoreditch Bistro, and Camden Grill in Q1 2026 (2026-01-01 to 2026-03-31)."),
            ("Profit margins", "Which 5 products had the highest ingredient-cost margin percentage in January 2026?"),
            ("Peak hours", "What were the top 3 peak hours across all locations in February 2026?"),
            ("RBAC test", "Show Camden Grill revenue in January 2026."),
            ("Unsupported", "What was our Net Promoter Score (NPS) in January 2026?"),
        ],
    ),
}

ARCH_MAP = {
    "D: Tool-Validated (Recommended)": run_tool_validated,
    "E: Semantic Tool Router (all-minilm + D)": run_semantic_tool_router,
    "C: Tool-Augmented (Unconstrained)": run_tool_augmented,
    "B: Restricted Text-to-SQL": run_text_to_sql,
    "Rule-Based Baseline (Non-LLM)": run_rule_based,
    "A: Direct LLM Baseline (Synthetic only)": run_direct_llm,
}


def _fmt_currency(val: float, sym: str) -> str:
    return f"{sym}{val:,.2f}"


def _render_horizontal_bar(df: pd.DataFrame, label_col: str, value_col: str, value_title: str) -> None:
    """Render a descending-sorted emerald horizontal bar chart via Altair."""
    chart = (
        alt.Chart(df)
        .mark_bar(color="#10B981", cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{value_col}:Q", title=value_title),
            y=alt.Y(f"{label_col}:N", sort="-x", title=None),
            tooltip=[label_col, alt.Tooltip(f"{value_col}:Q", format=",.2f", title=value_title)],
        )
        .properties(height=max(180, len(df) * 32))
    )
    st.altair_chart(chart, use_container_width=True)


def _render_structured_result(resp: ArchitectureResponse, ds_cfg: DatasetConfig) -> None:
    """Render clean KPI tiles, formatted tables, and charts tailored to the executed tool."""
    sym = ds_cfg.currency_symbol
    data = resp.data or {}
    tool = resp.selected_tool

    if tool == "get_revenue" and "total_revenue" in data:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Revenue", _fmt_currency(data["total_revenue"], sym))
        c2.metric("Orders", f"{data['order_count']:,}")
        c3.metric("Average Order Value", _fmt_currency(data["avg_order_value"], sym))
        st.caption(
            f"Period: {data['start_date']} to {data['end_date']} · Locations: {', '.join(data['locations'])}"
        )
        return

    if tool == "compare_locations" and data.get("locations"):
        df = pd.DataFrame(data["locations"])
        top = df.iloc[0]
        bottom = df.iloc[-1]
        total_rev = float(df["revenue"].sum())
        total_net = float(df["net_operating_profit"].sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Combined Revenue", _fmt_currency(total_rev, sym))
        c2.metric("Net Operating Profit", _fmt_currency(total_net, sym))
        c3.metric("Top Store", top["name"].split(" (")[0])
        c4.metric("Lowest Store", bottom["name"].split(" (")[0])
        st.caption(
            f"Item-matched orders: {int(df['order_count'].sum()):,} · "
            f"Top: {_fmt_currency(top['revenue'], sym)} rev / {_fmt_currency(top['net_operating_profit'], sym)} net · "
            f"Lowest: {_fmt_currency(bottom['revenue'], sym)} rev / {_fmt_currency(bottom['net_operating_profit'], sym)} net"
        )

        _render_horizontal_bar(df, "name", "revenue", f"Revenue ({sym})")

        display_df = df[["name", "order_count", "revenue", "expenses", "net_operating_profit"]].rename(
            columns={
                "name": "Location",
                "order_count": "Orders",
                "revenue": f"Revenue ({sym})",
                "expenses": f"Expenses ({sym})",
                "net_operating_profit": f"Net Operating Profit ({sym})",
            }
        )
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Orders": st.column_config.NumberColumn(format="%d"),
                f"Revenue ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                f"Expenses ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                f"Net Operating Profit ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
            },
        )
        return

    if tool == "get_top_products" and data.get("items"):
        df = pd.DataFrame(data["items"])
        metric_col = "revenue" if data.get("metric") == "revenue" else "units_sold"
        metric_title = f"Revenue ({sym})" if metric_col == "revenue" else "Units Sold"
        _render_horizontal_bar(df, "name", metric_col, metric_title)
        display_df = df[["name", "category", "units_sold", "revenue"]].rename(
            columns={
                "name": "Product",
                "category": "Category",
                "units_sold": "Units Sold",
                "revenue": f"Revenue ({sym})",
            }
        )
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Units Sold": st.column_config.NumberColumn(format="%d"),
                f"Revenue ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
            },
        )
        return

    if tool == "get_product_margins" and data.get("items"):
        df = pd.DataFrame(data["items"])
        sort_col = data.get("sort_by", "margin_pct")
        sort_title = "Margin %" if sort_col == "margin_pct" else f"Gross Profit ({sym})"
        _render_horizontal_bar(df, "name", sort_col, sort_title)
        display_df = df[["name", "category", "units_sold", "revenue", "ingredient_cost", "gross_profit", "margin_pct"]].rename(
            columns={
                "name": "Product",
                "category": "Category",
                "units_sold": "Units",
                "revenue": f"Revenue ({sym})",
                "ingredient_cost": f"Ingredient Cost ({sym})",
                "gross_profit": f"Gross Profit ({sym})",
                "margin_pct": "Margin %",
            }
        )
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Units": st.column_config.NumberColumn(format="%d"),
                f"Revenue ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                f"Ingredient Cost ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                f"Gross Profit ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
                "Margin %": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )
        return

    if tool == "get_peak_hours" and data.get("hours"):
        df = pd.DataFrame(data["hours"])
        df["hour_label"] = df["hour"].map(lambda h: f"{int(h):02d}:00")
        st.bar_chart(df[["hour_label", "order_count"]].set_index("hour_label"), color="#10B981")
        display_df = df[["hour_label", "order_count", "revenue"]].rename(
            columns={"hour_label": "Hour", "order_count": "Orders", "revenue": f"Revenue ({sym})"}
        )
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Orders": st.column_config.NumberColumn(format="%d"),
                f"Revenue ({sym})": st.column_config.NumberColumn(format=f"{sym}%.2f"),
            },
        )
        return

    if resp.architecture == "text_to_sql" and data.get("rows"):
        st.dataframe(pd.DataFrame(data["rows"]), use_container_width=True, hide_index=True)
        return

    # Fallback for Direct LLM prose
    st.markdown(f"<div class='status-card'><div class='status-body'>{resp.answer_text}</div></div>", unsafe_allow_html=True)


# --- Session State ---
if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""
if "pending_question" not in st.session_state:
    st.session_state["pending_question"] = None
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "history" not in st.session_state:
    st.session_state["history"] = []

# --- Sidebar: Workspace & Engine Controls ---
with st.sidebar:
    st.subheader("Workspace")
    ds_label = st.selectbox("Dataset", list(DATASETS.keys()))
    ds_cfg, users_map, quick_prompts = DATASETS[ds_label]
    user_label = st.selectbox("Signed-in Role (RBAC)", list(users_map.keys()))

    st.divider()
    st.subheader("Inference Engine")
    model_name = st.selectbox(
        "Local Model (Ollama)",
        ["qwen2.5-coder:1.5b", "qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:0.5b"],
    )
    arch_label = st.selectbox("Architecture", list(ARCH_MAP.keys()))

    st.divider()
    st.caption(f"Date range: `{ds_cfg.start_date}` to `{ds_cfg.end_date}`")
    st.caption("All inference runs locally via Ollama (£0 API calls). RBAC is enforced in Python and read-only DuckDB.")

user: UserContext = load_user_context(users_map[user_label], ds_cfg.db_path)

# --- Main Canvas Header ---
st.title("slm-bi-bench")
role_class = "meta-pill-accent" if user.role == "director" else "meta-pill-restricted"
scope_text = f"All {len(user.authorised_locations)} locations" if user.role == "director" else f"Restricted: {user.authorised_locations[0]}"
st.markdown(
    f"""
    <div class="header-meta">
        <span class="meta-pill {role_class}">Role: {user.role.title()} · {scope_text}</span>
        <span class="meta-pill">Model: {model_name}</span>
        <span class="meta-pill">Window: {ds_cfg.start_date} – {ds_cfg.end_date}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Primary Task: Ask Bar (Enter-to-submit form) ---
with st.form("ask_form", clear_on_submit=False):
    col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
    with col_input:
        question_val = st.text_input(
            "Ask a business question",
            value=st.session_state["question_input"],
            placeholder="e.g., Compare all stores by revenue in July 2012",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

# Quick-try prompt chips (1 click syncs Ask bar and executes immediately via rerun)
st.caption("Quick examples")
chip_cols = st.columns(len(quick_prompts))
for col, (chip_label, chip_q) in zip(chip_cols, quick_prompts):
    if col.button(chip_label, use_container_width=True, key=f"chip_{ds_cfg.name}_{chip_label}"):
        st.session_state["question_input"] = chip_q
        st.session_state["pending_question"] = chip_q
        st.rerun()

active_question: str | None = None
if st.session_state["pending_question"]:
    active_question = st.session_state["pending_question"]
    st.session_state["pending_question"] = None
elif submitted and question_val.strip():
    st.session_state["question_input"] = question_val.strip()
    active_question = question_val.strip()

if active_question:
    runner = ARCH_MAP[arch_label]
    if runner is run_direct_llm and ds_cfg.name != "synthetic_uk":
        st.warning("Direct LLM baseline is only configured for the Synthetic UK dataset. Switch to Architecture B, C, D, or E for the 692k-order real dataset.")
    else:
        client = OllamaClient(model=model_name, temperature=0.0)
        audit_logger = AuditLogger(Path("results/raw/demo_audit.jsonl"))
        with st.spinner(f"Running {model_name} locally..."):
            kwargs: dict[str, Any] = {"db_path": ds_cfg.db_path, "audit_logger": audit_logger}
            if runner is not run_direct_llm:
                kwargs["dataset_config"] = ds_cfg
            resp = runner(active_question, user, client, **kwargs)
        st.session_state["last_result"] = {
            "question": active_question,
            "response": resp,
            "user": user,
            "dataset": ds_cfg,
            "model": model_name,
        }
        st.session_state["history"].insert(0, {"question": active_question, "status": resp.status, "tool": resp.selected_tool or resp.architecture})
        st.session_state["history"] = st.session_state["history"][:6]

# --- Results Canvas ---
st.divider()
result_bundle = st.session_state["last_result"]

if result_bundle is None:
    st.markdown(
        """
        <div class="status-card">
            <div class="status-title">Ready for local analysis</div>
            <div class="status-body">
                Type a question above or select one of the quick examples to query DuckDB locally.
                Switch roles in the sidebar to test backend-enforced RBAC across locations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    resp: ArchitectureResponse = result_bundle["response"]
    res_user: UserContext = result_bundle["user"]
    res_ds: DatasetConfig = result_bundle["dataset"]

    st.markdown(f"**Question:** {result_bundle['question']}")

    if resp.status == "answered":
        _render_structured_result(resp, res_ds)
    elif resp.status == "denied":
        st.markdown(
            f"""
            <div class="status-card status-denied">
                <div class="status-title">Access Denied by Backend RBAC</div>
                <div class="status-body">
                    {resp.answer_text}<br/>
                    <strong>Recovery:</strong> Ask about your authorised location ({", ".join(res_user.authorised_locations)}) or switch to a Director role in the sidebar.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif resp.status in ("abstained", "clarify"):
        label = "Unsupported Request (Abstained)" if resp.status == "abstained" else "Clarification Needed"
        st.markdown(
            f"""
            <div class="status-card status-abstained">
                <div class="status-title">{label}</div>
                <div class="status-body">
                    {resp.answer_text}<br/>
                    <strong>Supported metrics:</strong> revenue, top menu items, product ingredient margins, peak hours, and location comparisons within {res_ds.start_date} to {res_ds.end_date}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="status-card status-denied">
                <div class="status-title">Execution Error</div>
                <div class="status-body">{resp.answer_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Compact telemetry bar (subordinate to the business insight)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Status", resp.status.upper())
    m2.metric("Latency", f"{resp.metrics.latency_ms:.0f} ms" if resp.metrics else "—")
    m3.metric("Est. Memory", f"{resp.metrics.peak_memory_mb:.0f} MB" if resp.metrics else "—")
    m4.metric("Tool / Arm", resp.selected_tool or resp.architecture)

    # Technical audit & SQL inspector (collapsed by default)
    with st.expander("Technical Details & Audit Trace", expanded=False):
        tab_call, tab_raw = st.tabs(["Selected Tool / SQL", "Raw Audit JSON"])
        with tab_call:
            if resp.generated_sql:
                st.code(resp.generated_sql, language="sql")
            elif resp.selected_tool:
                st.json({"tool": resp.selected_tool, "arguments": resp.tool_args, "retries": resp.retries_used})
            else:
                st.caption("No tool or SQL executed.")
        with tab_raw:
            st.json(
                {
                    "dataset": res_ds.name,
                    "user": res_user.model_dump(),
                    "architecture": resp.architecture,
                    "status": resp.status,
                    "error_detail": resp.error_detail,
                }
            )
