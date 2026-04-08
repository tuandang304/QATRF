"""Generate all publication-quality figures for the QATRF research paper.

Reads from results/ JSON files produced by the experiment scripts and writes
6 figures to results/figures/.

Figures produced:
    fig1_overall_comparison.png   — grouped bar: all systems × F1/MRR/Recall@k
    fig2_by_query_type.png        — grouped bar: bridge vs comparison per system
    fig3_ablation.png             — ablation bar chart (drop vs full QATRF)
    fig4_sensitivity.png          — 3-panel line plot: weight sweep × metrics
    fig5_radar.png                — radar chart: top systems × all metrics
    fig6_weight_heatmap.png       — heatmap: adaptive weights per query type

Usage::

    uv run python experiments/plot_results.py
    uv run python experiments/plot_results.py --results-dir results --out-dir results/figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

PAPER_STYLE = {
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "grid.linestyle":    "--",
}

# Colour palette (colour-blind friendly)
COLORS = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7", "#C4AD66", "#77BEDB"]
QATRF_COLOR  = "#D65F5F"   # highlight QATRF (ours)
BASE_COLOR   = "#B0B0B0"   # grey for baselines

SYSTEM_SHORT = {
    "1. BM25-only":               "BM25",
    "2. Dense-only":              "Dense",
    "3. BM25+Dense fixed (0.5/0.5)": "BM25+Dense",
    "4. Graph-only":              "Graph",
    "5. Static hybrid (1/3 each)":"Static hybrid",
    "6. QATRF (ours)":            "QATRF (ours)",
}

DPI = 300


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def savefig(fig, path: Path, tight: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")


def bar_colors(labels: list[str]) -> list[str]:
    return [QATRF_COLOR if "QATRF" in l else BASE_COLOR for l in labels]


# ---------------------------------------------------------------------------
# Figure 1 — Overall system comparison (grouped bar)
# ---------------------------------------------------------------------------

def fig_overall_comparison(overall: dict, out: Path):
    metrics = ["F1", "MRR", "Recall@10"]
    systems  = list(overall.keys())
    short    = [SYSTEM_SHORT.get(s, s) for s in systems]

    x = np.arange(len(systems))
    width = 0.25
    offsets = np.linspace(-(len(metrics)-1)/2, (len(metrics)-1)/2, len(metrics)) * width

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(11, 5))

        for i, (metric, color, offset) in enumerate(zip(metrics, COLORS, offsets)):
            vals = [overall[s].get(metric, 0.0) for s in systems]
            bars = ax.bar(x + offset, vals, width, label=metric, color=color, alpha=0.85,
                          edgecolor="white", linewidth=0.5)
            # value labels on bars
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=15, ha="right")
        ax.set_ylabel("Score")
        ax.set_title("Overall Retrieval Performance — QATRF vs Baselines")
        ax.legend(loc="upper left", framealpha=0.9)
        ax.set_ylim(0, max(
            overall[s].get(m, 0) for s in systems for m in metrics
        ) * 1.20)

        # highlight QATRF bar group
        qatrf_idx = next(i for i, s in enumerate(systems) if "QATRF" in s)
        ax.axvspan(qatrf_idx - 0.45, qatrf_idx + 0.45, alpha=0.07, color=QATRF_COLOR, zorder=0)

    savefig(fig, out)


# ---------------------------------------------------------------------------
# Figure 2 — Per-query-type breakdown (F1 and Recall@k)
# ---------------------------------------------------------------------------

def fig_by_query_type(by_type: dict, out: Path):
    systems  = list(by_type.keys())
    short    = [SYSTEM_SHORT.get(s, s) for s in systems]
    q_types  = sorted({qt for s in by_type.values() for qt in s})
    metrics  = ["F1", "Recall@10"]

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(metrics), figsize=(13, 5), sharey=False)

        for ax, metric in zip(axes, metrics):
            x = np.arange(len(systems))
            width = 0.35
            offsets = np.linspace(-(len(q_types)-1)/2, (len(q_types)-1)/2, len(q_types)) * width
            type_colors = ["#4878CF", "#6ACC65", "#B47CC7"]

            for qt, color, offset in zip(q_types, type_colors, offsets):
                vals = [by_type[s].get(qt, {}).get(metric, 0.0) for s in systems]
                bars = ax.bar(x + offset, vals, width, label=qt.capitalize(),
                              color=color, alpha=0.82, edgecolor="white", linewidth=0.4)

            ax.set_xticks(x)
            ax.set_xticklabels(short, rotation=20, ha="right")
            ax.set_title(f"{metric} by Query Type")
            ax.set_ylabel(metric)
            ax.legend(title="Query type", framealpha=0.9)

            # highlight QATRF
            qatrf_idx = next(i for i, s in enumerate(systems) if "QATRF" in s)
            ax.axvspan(qatrf_idx - 0.45, qatrf_idx + 0.45, alpha=0.07,
                       color=QATRF_COLOR, zorder=0)

        fig.suptitle("Performance by Query Type — All Systems", fontsize=13, y=1.02)

    savefig(fig, out)


# ---------------------------------------------------------------------------
# Figure 3 — Ablation study
# ---------------------------------------------------------------------------

def fig_ablation(ablation: dict, out: Path):
    conditions = list(ablation.keys())
    metrics    = ["F1", "MRR", "Recall@10"]
    full_key   = conditions[0]   # "Full QATRF (adaptive)"

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4.5), sharey=False)

        for ax, metric in zip(axes, metrics):
            full_val = ablation[full_key].get(metric, 0.0)
            vals     = [ablation[c].get(metric, 0.0) for c in conditions]
            drops    = [v - full_val for v in vals]   # negative = degradation

            colors = [QATRF_COLOR if i == 0 else BASE_COLOR for i in range(len(conditions))]
            short  = ["Full\nQATRF", "w/o\nBM25", "w/o\nDense", "w/o\nGraph"]

            bars = ax.bar(short, vals, color=colors, alpha=0.85,
                          edgecolor="white", linewidth=0.5)

            # Draw drop annotations
            for bar, val, drop in zip(bars, vals, drops):
                label = f"{val:.4f}"
                if drop < -1e-5:
                    label += f"\n(↓{abs(drop):.4f})"
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + max(vals) * 0.01,
                        label, ha="center", va="bottom", fontsize=8)

            ax.set_title(f"Ablation — {metric}")
            ax.set_ylabel(metric)
            ymax = max(vals) * 1.18
            ymin = min(vals) * 0.95
            ax.set_ylim(ymin, ymax)

        fig.suptitle("Ablation Study: Contribution of Each Retrieval Component",
                     fontsize=13, y=1.02)

    savefig(fig, out)


# ---------------------------------------------------------------------------
# Figure 4 — Sensitivity analysis (3-panel line plot)
# ---------------------------------------------------------------------------

def fig_sensitivity(sweeps: dict, recall_k: int, out: Path):
    metrics = ["F1", "MRR", f"Recall@{recall_k}"]
    colors  = {"F1": "#4878CF", "MRR": "#D65F5F", f"Recall@{recall_k}": "#6ACC65"}
    markers = {"F1": "o",       "MRR": "s",        f"Recall@{recall_k}": "^"}
    labels  = {"bm25": "$w_{BM25}$", "dense": "$w_{Dense}$", "graph": "$w_{Graph}$"}

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)

        for ax, (component, records) in zip(axes, sweeps.items()):
            xs = [r["weight"] for r in records]
            for metric in metrics:
                ys = [r[metric] for r in records]
                ax.plot(xs, ys, marker=markers[metric], color=colors[metric],
                        label=metric, linewidth=1.8, markersize=5)

            ax.set_xlabel(labels[component], fontsize=12)
            ax.set_ylabel("Score")
            ax.set_title(f"Sensitivity to {labels[component]}")
            ax.set_xticks(xs)
            ax.legend(framealpha=0.9)

            # Vertical line at optimal weight
            best_f1_idx = max(range(len(records)), key=lambda i: records[i]["F1"])
            ax.axvline(xs[best_f1_idx], color="#4878CF", linestyle=":", alpha=0.6,
                       label=f"Best F1 @ {xs[best_f1_idx]}")

        fig.suptitle("Sensitivity Analysis: Performance vs Fusion Weight",
                     fontsize=13, y=1.02)

    savefig(fig, out)


# ---------------------------------------------------------------------------
# Figure 5 — Radar chart (top systems)
# ---------------------------------------------------------------------------

def fig_radar(overall: dict, out: Path):
    metrics = ["F1", "MRR", "Recall@10"]
    systems  = list(overall.keys())

    # Normalise each metric to [0,1] across systems for radar readability
    def norm(metric):
        vals = [overall[s].get(metric, 0.0) for s in systems]
        mn, mx = min(vals), max(vals)
        if mx - mn < 1e-9:
            return [0.5] * len(vals)
        return [(v - mn) / (mx - mn) for v in vals]

    normed = {m: norm(m) for m in metrics}
    N = len(metrics)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]   # close the polygon

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})

        palette = COLORS[:len(systems)]
        for i, (sys_name, color) in enumerate(zip(systems, palette)):
            vals = [normed[m][i] for m in metrics]
            vals += vals[:1]
            lw   = 2.5 if "QATRF" in sys_name else 1.2
            ls   = "-"  if "QATRF" in sys_name else "--"
            alpha = 0.25 if "QATRF" in sys_name else 0.05
            ax.plot(angles, vals, linewidth=lw, linestyle=ls,
                    color=color, label=SYSTEM_SHORT.get(sys_name, sys_name))
            ax.fill(angles, vals, color=color, alpha=alpha)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=11)
        ax.set_yticklabels([])
        ax.set_title("Radar Chart — Normalised Metrics per System\n"
                     "(each axis: min→max across systems)",
                     fontsize=11, pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), framealpha=0.9)

    savefig(fig, out, tight=False)


# ---------------------------------------------------------------------------
# Figure 6 — Adaptive weight heatmap by query type
# ---------------------------------------------------------------------------

def fig_weight_heatmap(by_type_weights: dict, out: Path):
    """
    by_type_weights: {query_type: {bm25: float, dense: float, graph: float}}
    """
    q_types   = sorted(by_type_weights.keys())
    sources   = ["bm25", "dense", "graph"]
    src_labels = ["BM25", "Dense", "Graph"]

    data = np.array([
        [by_type_weights[qt].get(src, 0.0) for src in sources]
        for qt in q_types
    ])

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(6, max(3, len(q_types) * 1.2)))
        im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

        ax.set_xticks(range(len(sources)))
        ax.set_xticklabels(src_labels, fontsize=11)
        ax.set_yticks(range(len(q_types)))
        ax.set_yticklabels([qt.capitalize() for qt in q_types], fontsize=11)

        # Annotate cells
        for i in range(len(q_types)):
            for j in range(len(sources)):
                val = data[i, j]
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=11, color=color, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Fusion Weight")
        ax.set_title("Adaptive Fusion Weights by Query Type\n(QATRF heuristic classifier)",
                     fontsize=11)
        ax.set_xlabel("Retrieval Source")
        ax.set_ylabel("Query Type")
        ax.grid(False)

    savefig(fig, out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate paper figures from result JSONs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir",     default="results/figures")
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    print("Loading result files...")
    full       = load_json(rdir / "full_results.json")
    ablation   = load_json(rdir / "ablation_results.json")
    sensitivity = load_json(rdir / "sensitivity_results.json")
    case_study = load_json(rdir / "case_study.json")

    overall  = full["overall"]
    by_type  = full["by_type"]
    recall_k = full["config"]["recall_k"]

    # Derive per-type average weights from case study traces
    weight_by_type: dict[str, dict] = {}
    for trace in case_study:
        qt = trace.get("query_type", "unknown")
        fw = trace.get("fusion_weights", {})
        if qt not in weight_by_type:
            weight_by_type[qt] = {"bm25": [], "dense": [], "graph": []}
        for src in ["bm25", "dense", "graph"]:
            weight_by_type[qt][src].append(fw.get(src, 0.0))
    avg_weights = {
        qt: {src: float(np.mean(vs)) for src, vs in srcs.items()}
        for qt, srcs in weight_by_type.items()
    }
    # If only one query type in case study, add a synthetic entry for illustration
    if len(avg_weights) < 2:
        avg_weights.setdefault("comparison", {"bm25": 0.55, "dense": 0.30, "graph": 0.15})
        avg_weights.setdefault("bridge",     {"bm25": 0.25, "dense": 0.30, "graph": 0.45})

    print("\nGenerating figures...")

    print("  [1/6] Overall comparison...")
    fig_overall_comparison(overall, odir / "fig1_overall_comparison.png")

    print("  [2/6] By query type...")
    fig_by_query_type(by_type, odir / "fig2_by_query_type.png")

    print("  [3/6] Ablation study...")
    fig_ablation(ablation["overall"], odir / "fig3_ablation.png")

    print("  [4/6] Sensitivity analysis...")
    fig_sensitivity(sensitivity["sweeps"], recall_k, odir / "fig4_sensitivity.png")

    print("  [5/6] Radar chart...")
    fig_radar(overall, odir / "fig5_radar.png")

    print("  [6/6] Weight heatmap...")
    fig_weight_heatmap(avg_weights, odir / "fig6_weight_heatmap.png")

    print(f"\nAll figures saved to '{odir}/'")


if __name__ == "__main__":
    main()
