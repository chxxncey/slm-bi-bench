"""Generate publication-ready Matplotlib charts with 95% CIs across all evaluated models."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_RAW = Path("results/raw")
FIGURES_DIR = Path("results/figures")

ARCH_ORDER = ["direct_llm", "text_to_sql", "tool_augmented", "tool_validated"]
ARCH_LABELS = {
    "direct_llm": "A: Direct LLM",
    "text_to_sql": "B: Text-to-SQL",
    "tool_augmented": "C: Tool-Augmented",
    "tool_validated": "D: Tool-Validated",
}
MODELS_FULL = [
    ("qwen2.5_0.5b", "Qwen2.5-0.5B", "#2563EB"),
    ("qwen2.5_1.5b", "Qwen2.5-1.5B", "#0D9488"),
    ("qwen2.5_3b", "Qwen2.5-3B", "#7C3AED"),
]


def _load_data(split: str = "test") -> tuple[dict[str, dict[str, dict]], dict]:
    summaries: dict[str, dict[str, dict]] = {}
    for slug in ("qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_3b", "qwen2.5-coder_1.5b", "llama3.2_3b"):
        p = RESULTS_RAW / f"{split}_{slug}_summary.json"
        if p.exists():
            payload = json.loads(p.read_text(encoding="utf-8"))
            summaries[slug] = {s["architecture"]: s for s in payload["summaries"]}
    stats = json.loads((RESULTS_RAW / f"{split}_statistics.json").read_text(encoding="utf-8"))
    return summaries, stats


def plot_accuracy_by_architecture(summaries: dict[str, dict[str, dict]], stats: dict, out_path: Path) -> None:
    x = np.arange(len(ARCH_ORDER))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=180)
    for idx, (slug, label, color) in enumerate(MODELS_FULL):
        vals, err_lo, err_hi = [], [], []
        for a in ARCH_ORDER:
            v = summaries[slug][a]["answer_accuracy_pct"]
            ci = stats["confidence_intervals"][slug][a]
            vals.append(v)
            err_lo.append(max(0.0, v - ci["ci95_low_pct"]))
            err_hi.append(max(0.0, ci["ci95_high_pct"] - v))

        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            yerr=[err_lo, err_hi],
            capsize=3,
            label=f"{label} (Q4_K_M)",
            color=color,
            edgecolor="#1E293B",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        for bar, v, hi in zip(bars, vals, err_hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + hi + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    # Overlay Qwen2.5-Coder-1.5B stars on B & D with 95% CIs (offset above 0.5B bar)
    if "qwen2.5-coder_1.5b" in summaries:
        coder_xs = [1 - 0.24, 3 - 0.24]
        coder_ys, coder_lo, coder_hi = [], [], []
        for a in ("text_to_sql", "tool_validated"):
            v = summaries["qwen2.5-coder_1.5b"][a]["answer_accuracy_pct"]
            ci = stats["confidence_intervals"]["qwen2.5-coder_1.5b"][a]
            coder_ys.append(v)
            coder_lo.append(max(0.0, v - ci["ci95_low_pct"]))
            coder_hi.append(max(0.0, ci["ci95_high_pct"] - v))
        ax.errorbar(
            coder_xs,
            coder_ys,
            yerr=[coder_lo, coder_hi],
            fmt="*",
            markersize=14,
            color="#EA580C",
            markeredgecolor="#0F172A",
            markeredgewidth=0.7,
            ecolor="#9A3412",
            elinewidth=1.1,
            capsize=3,
            zorder=7,
            label=f"Qwen2.5-Coder-1.5B (B: {coder_ys[0]:.1f}%, D: {coder_ys[1]:.1f}%)",
        )

    # Overlay Llama-3.2-3B cross-family control markers on B & D with 95% CIs (offset right of 3B bar)
    if "llama3.2_3b" in summaries:
        llama_xs = [1 + 0.36, 3 + 0.36]
        llama_ys, llama_lo, llama_hi = [], [], []
        for a in ("text_to_sql", "tool_validated"):
            v = summaries["llama3.2_3b"][a]["answer_accuracy_pct"]
            ci = stats["confidence_intervals"]["llama3.2_3b"][a]
            llama_ys.append(v)
            llama_lo.append(max(0.0, v - ci["ci95_low_pct"]))
            llama_hi.append(max(0.0, ci["ci95_high_pct"] - v))
        ax.errorbar(
            llama_xs,
            llama_ys,
            yerr=[llama_lo, llama_hi],
            fmt="P",
            markersize=9.5,
            color="#BE185D",
            markeredgecolor="#0F172A",
            markeredgewidth=0.7,
            ecolor="#9D174D",
            elinewidth=1.1,
            capsize=3,
            zorder=7,
            label=f"Llama-3.2-3B [Non-Qwen] (B: {llama_ys[0]:.1f}%, D: {llama_ys[1]:.1f}%)",
        )

    ax.set_ylabel("Supported Question Accuracy (% ± 95% Bootstrap CI)", fontsize=10.5)
    ax.set_title("HospitalityBench (80 Supported of 100 Held-Out) — Accuracy by Architecture & Model", fontsize=12.2, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], fontsize=10)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_accuracy_vs_memory(summaries: dict[str, dict[str, dict]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 6.2), dpi=180)
    arch_styles = {
        "direct_llm": ("o", "#DC2626"),
        "text_to_sql": ("s", "#D97706"),
        "tool_augmented": ("^", "#2563EB"),
        "tool_validated": ("D", "#059669"),
    }

    # Explicit per-(arch, tag) label offsets (dx, dy) to guarantee zero label collisions
    label_offsets: dict[tuple[str, str], tuple[float, float]] = {
        ("direct_llm", "0.5B"): (7, 3),
        ("direct_llm", "1.5B"): (7, -10),
        ("direct_llm", "3B"): (7, 4),
        ("text_to_sql", "0.5B"): (7, -3),
        ("text_to_sql", "1.5B"): (7, 4),
        ("text_to_sql", "3B"): (7, -4),
        ("tool_augmented", "0.5B"): (7, -3),
        ("tool_augmented", "1.5B"): (7, -4),
        ("tool_augmented", "3B"): (7, -4),
        ("tool_validated", "0.5B"): (7, 4),
        ("tool_validated", "1.5B"): (-54, 8),
        ("tool_validated", "3B"): (-36, 9),
    }

    for arch in ARCH_ORDER:
        marker, color = arch_styles[arch]
        xs, ys, tags = [], [], []
        for slug, label, _ in MODELS_FULL:
            s = summaries[slug][arch]
            xs.append(s["peak_memory_mb"])
            ys.append(s["answer_accuracy_pct"])
            tags.append(label.replace("Qwen2.5-", ""))
        ax.plot(xs, ys, linestyle="--", color=color, alpha=0.45, linewidth=1.3)
        ax.scatter(
            xs, ys, s=90, marker=marker, color=color, label=ARCH_LABELS[arch],
            zorder=4, edgecolors="#0F172A", linewidth=0.7,
        )
        for tag, mx, my in zip(tags, xs, ys):
            dx, dy = label_offsets.get((arch, tag), (6, 3))
            ax.annotate(f"{tag} ({my:.1f}%)", (mx, my), xytext=(dx, dy), textcoords="offset points", fontsize=8.1)

    if "qwen2.5-coder_1.5b" in summaries:
        for arch, mkr, lbl, offset in [
            ("tool_validated", "*", "Coder-1.5B D (92.5%)", (8, 3)),
            ("text_to_sql", "P", "Coder-1.5B B (53.8%)", (-110, 4)),
        ]:
            s = summaries["qwen2.5-coder_1.5b"][arch]
            ax.scatter(
                [s["peak_memory_mb"]],
                [s["answer_accuracy_pct"]],
                s=185 if mkr == "*" else 110,
                marker=mkr,
                color="#EA580C",
                edgecolors="#0F172A",
                linewidth=0.8,
                zorder=6,
                label=lbl,
            )
            ax.annotate(
                lbl,
                (s["peak_memory_mb"], s["answer_accuracy_pct"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold",
                color="#9A3412",
            )

    if "llama3.2_3b" in summaries:
        for arch, mkr, lbl, offset in [
            ("tool_validated", "h", "Llama-3.2-3B D (81.2%)", (-112, -14)),
            ("text_to_sql", "X", "Llama-3.2-3B B (27.5%)", (-112, -14)),
        ]:
            s = summaries["llama3.2_3b"][arch]
            ax.scatter(
                [s["peak_memory_mb"]],
                [s["answer_accuracy_pct"]],
                s=125,
                marker=mkr,
                color="#BE185D",
                edgecolors="#0F172A",
                linewidth=0.8,
                zorder=6,
                label=lbl,
            )
            ax.annotate(
                lbl,
                (s["peak_memory_mb"], s["answer_accuracy_pct"]),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.1,
                fontweight="bold",
                color="#9D174D",
            )

    # Place Pareto Frontier callout in open whitespace around x=1480-2180, y=42-56 (zero overlap)
    ax.annotate(
        "Pareto Frontier (Tested LLM Configs, H3):\n"
        "• 0.5B-D (67.5% @ ~595 MB) beats 6× larger 3B Direct/SQL\n"
        "• Coder-1.5B-D (92.5% @ ~1.3 GB) beats 3B-D & Llama-3.2-3B-D",
        xy=(1309, 92.5),
        xytext=(1460, 41),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3, "connectionstyle": "arc3,rad=-0.16"},
        fontsize=8.0,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#ECFDF5", "edgecolor": "#059669", "alpha": 0.96},
        zorder=7,
    )

    ax.set_xlabel("Estimated Memory Footprint (MB, Ollama /api/ps + client RSS)", fontsize=10.5)
    ax.set_ylabel("Supported Question Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy vs. Estimated Memory Footprint (Tested LLM Configurations, Apple M4)", fontsize=11.8, fontweight="bold", pad=12)
    ax.set_xlim(480, 2720)
    ax.set_ylim(-2, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    # Place legend cleanly outside the plot area below x-axis so nothing is occluded
    ax.legend(
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
        fontsize=8.0,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_path)
    plt.close(fig)


def plot_safety_and_hallucination(summaries: dict[str, dict[str, dict]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=180)
    x = np.arange(len(ARCH_ORDER))
    width = 0.25

    for idx, (slug, label, color) in enumerate(MODELS_FULL):
        halluc = [summaries[slug][a]["hallucination_rate_pct"] for a in ARCH_ORDER]
        lat = [summaries[slug][a]["warm_latency_p50_ms"] for a in ARCH_ORDER]
        offset = (idx - 1) * width

        b1 = ax1.bar(x + offset, halluc, width, label=label, color=color, edgecolor="#1E293B", linewidth=0.6)
        for bar, v in zip(b1, halluc):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)

        b2 = ax2.bar(x + offset, lat, width, label=label, color=color, edgecolor="#1E293B", linewidth=0.6)
        for bar, v in zip(b2, lat):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 40, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_title("Hallucination Rate (%) — Lower Is Better\n(Zero Observed Access Violations Across All Runs)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Hallucination Rate among Answered Queries (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], rotation=12, fontsize=9)
    ax1.set_ylim(0, 96)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, loc="upper right", fontsize=8.5)

    ax2.set_title("Warm Inference Latency p50 (ms) — Lower Is Better", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Median Warm Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], rotation=12, fontsize=9)
    ax2.set_ylim(0, 2850)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_v2_real_world_and_2x2(out_path: Path) -> None:
    """Two-panel v2 figure: (Left) Real 1.45M-row POS validation; (Right) 2x2 wording-shift crossover."""
    aw_stats = json.loads((RESULTS_RAW / "appwich_test_statistics.json").read_text(encoding="utf-8"))
    rob_2x2 = json.loads((RESULTS_RAW / "robustness_2x2_qwen2.5-coder_1.5b.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=180)

    # Panel 1: Real-World AppWich (692,809 orders, 1.45M items)
    aw_models = [("qwen2.5_0.5b", "0.5B"), ("qwen2.5_1.5b", "1.5B"), ("qwen2.5-coder_1.5b", "Coder-1.5B")]
    x1 = np.arange(len(aw_models))
    w = 0.34
    for idx, (arch, lbl, col) in enumerate([("text_to_sql", "B: Text-to-SQL", "#D97706"), ("tool_validated", "D: Tool-Validated", "#059669")]):
        vals, elo, ehi = [], [], []
        for slug, _ in aw_models:
            ci = aw_stats["confidence_intervals"][slug][arch]
            v = ci["accuracy_pct"]
            vals.append(v)
            elo.append(max(0.0, v - ci["ci95_low_pct"]))
            ehi.append(max(0.0, ci["ci95_high_pct"] - v))
        bars = ax1.bar(
            x1 + (idx - 0.5) * w, vals, w, yerr=[elo, ehi], capsize=3,
            label=lbl, color=col, edgecolor="#1E293B", linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        for bar, v, hi in zip(bars, vals, ehi):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + hi + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_title("Real POS External Validation (692k Orders, 10 Stores)\nAccuracy (% ± 95% Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Supported Question Accuracy (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([m[1] for m in aw_models], fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, loc="upper left", fontsize=8.5)

    # Panel 2: 2x2 Wording-Shift Crossover (Formal vs Colloquial Paraphrase) with 95% CIs & k/n counts
    n_supp = rob_2x2.get("n_supported_per_cell", 50)
    conds = [("formal_seed101", "Formal\n(seed=101)"), ("paraphrase_seed101", "Colloquial Slang\n(seed=101)")]
    x2 = np.arange(len(conds))
    w2 = 0.25
    for idx, (arm, lbl, col) in enumerate([
        ("rule_based", "Rule-Based (Non-LLM)", "#64748B"),
        ("tool_validated", "Arm D: Tool-Validated", "#059669"),
        ("semantic_tool_router", "Arm E: Semantic Router", "#2563EB"),
    ]):
        vals, elo, ehi, counts = [], [], [], []
        for c_key, _ in conds:
            cell = rob_2x2["cells"][c_key][arm]
            v = float(cell["accuracy_pct"])
            lo = float(cell.get("ci95_low_pct", v))
            hi = float(cell.get("ci95_high_pct", v))
            k = int(cell.get("correct", round(v * n_supp / 100.0)))
            n = int(cell.get("n_supported", n_supp))
            vals.append(v)
            elo.append(max(0.0, v - lo))
            ehi.append(max(0.0, hi - v))
            counts.append(f"{k}/{n}")
        bars = ax2.bar(
            x2 + (idx - 1) * w2, vals, w2, yerr=[elo, ehi], capsize=3,
            label=lbl, color=col, edgecolor="#1E293B", linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        for bar, v, hi, kn in zip(bars, vals, ehi, counts):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + hi + 1.8,
                f"{v:.1f}%\n({kn})",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax2.set_title(
        f"2×2 Wording-Shift Crossover (Coder-1.5B, n={n_supp}/cell)\n"
        "Accuracy (% ± 95% Bootstrap CI; seed=42 & seed=101 identical)",
        fontsize=10.2,
        fontweight="bold",
    )
    ax2.set_ylabel("Supported Question Accuracy (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[1] for c in conds], fontsize=9.5)
    ax2.set_ylim(0, 126)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summaries, stats = _load_data("test")
    plot_accuracy_by_architecture(summaries, stats, FIGURES_DIR / "accuracy_by_architecture.png")
    plot_accuracy_vs_memory(summaries, FIGURES_DIR / "accuracy_vs_memory.png")
    plot_safety_and_hallucination(summaries, FIGURES_DIR / "hallucination_and_latency.png")
    if (RESULTS_RAW / "appwich_test_statistics.json").exists() and (RESULTS_RAW / "robustness_2x2_qwen2.5-coder_1.5b.json").exists():
        plot_v2_real_world_and_2x2(FIGURES_DIR / "v2_real_world_and_2x2.png")
    print("Regenerated figures:")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
