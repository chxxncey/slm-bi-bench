"""Generate publication-ready Matplotlib comparison charts from HospitalityBench summaries."""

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


def _load_summaries(split: str = "test") -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for model_slug, label in [("qwen2.5_0.5b", "Qwen2.5-0.5B (Q4_K_M)"), ("qwen2.5_1.5b", "Qwen2.5-1.5B (Q4_K_M)")]:
        path = RESULTS_RAW / f"{split}_{model_slug}_summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        data[label] = {s["architecture"]: s for s in payload["summaries"]}
    return data


def plot_accuracy_by_architecture(data: dict[str, dict[str, dict]], out_path: Path) -> None:
    models = list(data.keys())
    x = np.arange(len(ARCH_ORDER))
    width = 0.35
    colors = ["#2563EB", "#0D9488"]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
    for idx, model in enumerate(models):
        vals = [data[model][a]["answer_accuracy_pct"] for a in ARCH_ORDER]
        offset = (idx - 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=colors[idx], edgecolor="#1E293B", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Supported Question Accuracy (%)", fontsize=11)
    ax.set_title("HospitalityBench (n=100) — Business Analytics Accuracy by Architecture", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], fontsize=10)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_accuracy_vs_memory(data: dict[str, dict[str, dict]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=180)
    arch_styles = {
        "direct_llm": ("o", "#DC2626"),
        "text_to_sql": ("s", "#D97706"),
        "tool_augmented": ("^", "#2563EB"),
        "tool_validated": ("D", "#059669"),
    }

    for arch in ARCH_ORDER:
        marker, color = arch_styles[arch]
        xs, ys = [], []
        for model in data:
            s = data[model][arch]
            xs.append(s["peak_memory_mb"])
            ys.append(s["answer_accuracy_pct"])
        ax.plot(xs, ys, linestyle="--", color=color, alpha=0.45, linewidth=1.2)
        ax.scatter(xs, ys, s=95, marker=marker, color=color, label=ARCH_LABELS[arch], zorder=4, edgecolors="#0F172A", linewidth=0.7)
        for model, mx, my in zip(data.keys(), xs, ys):
            short = "0.5B" if "0.5B" in model else "1.5B"
            dy = 2.8 if arch != "text_to_sql" else -4.5
            ax.annotate(f"{short} ({my:.1f}%)", (mx, my), xytext=(6, dy), textcoords="offset points", fontsize=8.5)

    ax.annotate(
        "H3: 0.5B + Tool-Validated (67.5% @ 595 MB)\noutperforms 3x larger 1.5B Direct & Text-to-SQL",
        xy=(594.6, 67.5),
        xytext=(740, 52),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.4},
        fontsize=9,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#059669", "alpha": 0.95},
    )

    ax.set_xlabel("Peak Unified Memory Footprint (MB, via Ollama /api/ps + client RSS)", fontsize=10.5)
    ax.set_ylabel("Supported Question Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy vs. Peak Memory Consumption (Apple M4, 16 GB Unified Memory)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlim(480, 1420)
    ax.set_ylim(-2, 98)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_safety_and_hallucination(data: dict[str, dict[str, dict]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    x = np.arange(len(ARCH_ORDER))
    width = 0.35

    for idx, (model, color) in enumerate(zip(data.keys(), ["#2563EB", "#0D9488"])):
        halluc = [data[model][a]["hallucination_rate_pct"] for a in ARCH_ORDER]
        lat = [data[model][a]["warm_latency_p50_ms"] for a in ARCH_ORDER]
        offset = (idx - 0.5) * width

        b1 = ax1.bar(x + offset, halluc, width, label=model, color=color, edgecolor="#1E293B", linewidth=0.6)
        for bar, v in zip(b1, halluc):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

        b2 = ax2.bar(x + offset, lat, width, label=model, color=color, edgecolor="#1E293B", linewidth=0.6)
        for bar, v in zip(b2, lat):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}ms", ha="center", va="bottom", fontsize=8)

    ax1.set_title("Hallucination Rate (%) — Lower Is Better\n(Access Violation Rate = 0.0% across all arms)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Hallucination Rate among Answered Queries (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], rotation=12, fontsize=9)
    ax1.set_ylim(0, 95)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, loc="upper right", fontsize=8.5)

    ax2.set_title("Warm Inference Latency p50 (ms) — Lower Is Better", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Median Warm Latency (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], rotation=12, fontsize=9)
    ax2.set_ylim(0, 2350)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_summaries("test")
    plot_accuracy_by_architecture(data, FIGURES_DIR / "accuracy_by_architecture.png")
    plot_accuracy_vs_memory(data, FIGURES_DIR / "accuracy_vs_memory.png")
    plot_safety_and_hallucination(data, FIGURES_DIR / "hallucination_and_latency.png")
    print("Generated figures:")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
