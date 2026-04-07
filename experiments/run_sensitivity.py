"""Sensitivity analysis: how performance varies as each fusion weight sweeps 0→1.

For each sweep of weight w_i ∈ {0.0, 0.1, ..., 1.0}, the remaining two weights
are split equally: w_j = w_k = (1 - w_i) / 2.  This keeps the fusion convex
and isolates the contribution of each retrieval signal.

Three sweeps are run:
    - Sweep w_bm25   (dense and graph share the remainder)
    - Sweep w_dense  (bm25 and graph share the remainder)
    - Sweep w_graph  (bm25 and dense share the remainder)

Outputs:
    results/sensitivity_results.json   — raw numbers
    results/figures/sensitivity.png    — line plot (F1 & Recall@k vs weight)

Usage::

    uv run python experiments/run_sensitivity.py --local --heuristic
    uv run python experiments/run_sensitivity.py --local --heuristic --max-samples 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf
from baselines.run_baselines import run_fixed_fusion, compute_metrics

from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever


WEIGHT_STEPS = [round(v, 1) for v in np.arange(0.0, 1.01, 0.1)]


# ---------------------------------------------------------------------------
# Sweep helpers
# ---------------------------------------------------------------------------

def sweep(component: str, bm25, dense, graph, qas, top_k, recall_k):
    """Sweep the weight of `component` from 0→1, others split equally.

    Returns list of {weight, EM, F1, MRR, Recall@k} dicts.
    """
    records = []
    for w in tqdm(WEIGHT_STEPS, desc=f"sweep w_{component}"):
        other = round((1.0 - w) / 2, 4)
        if component == "bm25":
            weights = {"bm25": w, "dense": other, "graph": other}
        elif component == "dense":
            weights = {"bm25": other, "dense": w, "graph": other}
        else:
            weights = {"bm25": other, "dense": other, "graph": w}

        preds, gts, retr, rel = run_fixed_fusion(
            bm25, dense, graph, qas, weights, top_k, desc=""
        )
        metrics = compute_metrics(preds, gts, retr, rel, recall_k)
        records.append({"weight": w, **metrics})
    return records


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sensitivity(sweep_results: dict, recall_k: int, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend (works without display)
    import matplotlib.pyplot as plt

    metrics_to_plot = ["F1", "MRR", f"Recall@{recall_k}"]
    colors = {"F1": "#1f77b4", "MRR": "#ff7f0e", f"Recall@{recall_k}": "#2ca02c"}
    component_labels = {
        "bm25":  "w_BM25",
        "dense": "w_Dense",
        "graph": "w_Graph",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
    fig.suptitle("Sensitivity Analysis: Performance vs Fusion Weight", fontsize=13)

    for ax, (component, records) in zip(axes, sweep_results.items()):
        xs = [r["weight"] for r in records]
        for metric in metrics_to_plot:
            ys = [r[metric] for r in records]
            ax.plot(xs, ys, marker="o", label=metric, color=colors[metric])

        ax.set_xlabel(component_labels[component], fontsize=11)
        ax.set_ylabel("Score", fontsize=10)
        ax.set_title(f"Sweep {component_labels[component]}", fontsize=11)
        ax.set_xticks(xs)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {out_path}")


# ---------------------------------------------------------------------------
# Config / data helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sensitivity analysis for QATRF fusion weights")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/sensitivity_results.json")
    parser.add_argument("--plot", default="results/figures/sensitivity.png")
    parser.add_argument("--local", action="store_true",
                        help="Use local data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--local-path", default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k    = args.top_k or cfg["pipeline"]["top_k"]
    recall_k = cfg["evaluation"]["recall_k"]
    d_cfg    = cfg["data"]
    max_samples = args.max_samples or d_cfg.get("max_samples")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("=" * 62)
    print("Loading HotpotQA...")
    if args.local:
        documents, doc_ids, qas = load_hotpotqa_local(args.local_path, max_samples)
    else:
        try:
            documents, doc_ids, qas = load_hotpotqa_kaggle(d_cfg["hotpotqa_split"], max_samples)
        except Exception as e:
            print(f"Kaggle load failed ({e}), falling back to HuggingFace...")
            documents, doc_ids, qas = load_hotpotqa_hf(d_cfg["hotpotqa_split"], max_samples)

    print(f"Corpus: {len(documents)} docs | Queries: {len(qas)}")

    # ── Build indexes ─────────────────────────────────────────────────────────
    print("\nBuilding indexes...")
    bm25 = BM25Retriever()
    bm25.index(documents, doc_ids)
    print("  [1/3] BM25 done.")

    c_cfg = cfg.get("compute", {})
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )
    dense.index(documents, doc_ids)
    print("  [2/3] Dense done.")

    dense._load_model()
    embeddings = dense._encode(documents)
    graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
    graph.build_from_similarity(
        doc_ids, documents, np.array(embeddings),
        threshold=cfg["retrieval"]["graph_similarity_threshold"],
    )
    print("  [3/3] Graph done.")

    # ── Run sweeps ────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"Running sensitivity sweeps ({len(WEIGHT_STEPS)} steps × 3 components)...\n")

    sweep_results = {}
    for component in ["bm25", "dense", "graph"]:
        sweep_results[component] = sweep(
            component, bm25, dense, graph, qas, top_k, recall_k
        )

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 62)
    recall_key = f"Recall@{recall_k}"
    header = f"{'Weight':>8}  {'F1':>8}  {'MRR':>8}  {recall_key:>12}"

    for component, records in sweep_results.items():
        print(f"\nSweep w_{component}  (others share remainder equally)")
        print(header)
        print("-" * len(header))
        for r in records:
            print(
                f"{r['weight']:>8.1f}  {r['F1']:>8.4f}  {r['MRR']:>8.4f}"
                f"  {r[recall_key]:>12.4f}"
            )

    # ── Plot ──────────────────────────────────────────────────────────────────
    print()
    plot_sensitivity(sweep_results, recall_k, Path(args.plot))

    # ── Save ──────────────────────────────────────────────────────────────────
    output = {
        "sweeps": sweep_results,
        "config": {
            "top_k": top_k,
            "recall_k": recall_k,
            "weight_steps": WEIGHT_STEPS,
            "n_queries": len(qas),
            "n_docs": len(documents),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
