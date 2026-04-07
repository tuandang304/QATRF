"""Ablation study: effect of removing each retrieval component from QATRF.

For each ablation, the removed component's weight is set to 0 and the
remaining two weights are split equally (0.5 / 0.5), keeping the fusion
convex. The adaptive classifier still runs — only the retrieval signal is
removed, isolating its contribution.

Ablations (§6.2 of IDEA.md):
    - Full QATRF          (BM25 + Dense + Graph, adaptive weights)
    - w/o BM25            (Dense 0.5 + Graph 0.5)
    - w/o Dense           (BM25  0.5 + Graph 0.5)
    - w/o Graph           (BM25  0.5 + Dense 0.5)

Usage::

    uv run python experiments/run_ablation.py --local --heuristic
    uv run python experiments/run_ablation.py --local --heuristic --max-samples 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf
from baselines.run_baselines import compute_metrics, print_table, run_fixed_fusion

from qatrf.evaluation.metrics import evaluate_retrieval, evaluate_qa
from qatrf.fusion.adaptive_fusion import fuse_scores
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------

def run_ablation_fixed_weights(bm25, dense, graph, qas, weights, top_k, desc):
    """Run fusion with fixed weights (used for ablation variants)."""
    return run_fixed_fusion(bm25, dense, graph, qas, weights, top_k, desc)


def run_full_qatrf(pipeline, qas):
    """Run full QATRF with adaptive weights."""
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="Full QATRF"):
        result = pipeline.retrieve(qa["query"])
        pred = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        preds.append(pred)
        gts.append(qa["answer"])
        retrieved.append([d["doc_id"] for d in result.retrieved_docs])
        relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


# ---------------------------------------------------------------------------
# Per-type breakdown
# ---------------------------------------------------------------------------

def compute_type_metrics(qas, preds, gts, retrieved, relevant, recall_k):
    buckets: dict[str, list] = {}
    for qa, pred, gt, retr, rel in zip(qas, preds, gts, retrieved, relevant):
        qtype = qa.get("type", "unknown")
        buckets.setdefault(qtype, []).append((pred, gt, retr, rel))

    result = {}
    for qtype, samples in buckets.items():
        result[qtype] = {
            "n": len(samples),
            **evaluate_qa([s[0] for s in samples], [s[1] for s in samples]),
            **evaluate_retrieval(
                [s[2] for s in samples], [s[3] for s in samples], k=recall_k
            ),
        }
    return result


def print_type_breakdown(ablation_name: str, type_metrics: dict, recall_k: int):
    metric_keys = ["EM", "F1", "MRR", f"Recall@{recall_k}"]
    print(f"\n  {ablation_name}")
    header = f"    {'Query Type':<22} {'N':>5}" + "".join(f"{m:>10}" for m in metric_keys)
    print(header)
    print("    " + "-" * (len(header) - 4))
    for qtype, scores in sorted(type_metrics.items()):
        row = f"    {qtype:<22} {scores['n']:>5}" + "".join(
            f"{scores.get(m, 0.0):>10.4f}" for m in metric_keys
        )
        print(row)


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
    parser = argparse.ArgumentParser(description="Ablation study for QATRF")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/ablation_results.json")
    parser.add_argument("--local", action="store_true",
                        help="Use local data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--local-path", default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--heuristic", action="store_true",
                        help="Use heuristic classifier (faster, no BERT)")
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

    # ── Full QATRF ────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("Running ablations...\n")

    pipeline = QATRFPipeline(
        top_k=top_k,
        use_heuristic_classifier=args.heuristic or cfg["pipeline"]["use_heuristic_classifier"],
        dense_model=cfg["pipeline"]["dense_model"],
        graph_alpha=cfg["pipeline"]["graph_alpha"],
    )
    pipeline.bm25 = bm25
    pipeline.dense = dense
    pipeline.graph = graph
    pipeline._indexed = True

    ablations: dict[str, tuple] = {}

    preds, gts, retr, rel = run_full_qatrf(pipeline, qas)
    ablations["Full QATRF (adaptive)"] = (preds, gts, retr, rel)

    # ── w/o BM25 ─────────────────────────────────────────────────────────────
    preds, gts, retr, rel = run_ablation_fixed_weights(
        bm25, dense, graph, qas,
        weights={"bm25": 0.0, "dense": 0.5, "graph": 0.5},
        top_k=top_k, desc="w/o BM25",
    )
    ablations["w/o BM25  (Dense 0.5 + Graph 0.5)"] = (preds, gts, retr, rel)

    # ── w/o Dense ────────────────────────────────────────────────────────────
    preds, gts, retr, rel = run_ablation_fixed_weights(
        bm25, dense, graph, qas,
        weights={"bm25": 0.5, "dense": 0.0, "graph": 0.5},
        top_k=top_k, desc="w/o Dense",
    )
    ablations["w/o Dense (BM25  0.5 + Graph 0.5)"] = (preds, gts, retr, rel)

    # ── w/o Graph ────────────────────────────────────────────────────────────
    preds, gts, retr, rel = run_ablation_fixed_weights(
        bm25, dense, graph, qas,
        weights={"bm25": 0.5, "dense": 0.5, "graph": 0.0},
        top_k=top_k, desc="w/o Graph",
    )
    ablations["w/o Graph (BM25  0.5 + Dense 0.5)"] = (preds, gts, retr, rel)

    # ── Overall results ───────────────────────────────────────────────────────
    overall = {
        name: compute_metrics(p, g, r, rel, recall_k)
        for name, (p, g, r, rel) in ablations.items()
    }

    print("\n" + "=" * 62)
    print("ABLATION — Overall")
    print_table(overall)

    # ── Per-type breakdown ────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("ABLATION — By Query Type")

    by_type = {}
    for name, (preds, gts, retr, rel) in ablations.items():
        by_type[name] = compute_type_metrics(qas, preds, gts, retr, rel, recall_k)
        print_type_breakdown(name, by_type[name], recall_k)

    # ── Save ──────────────────────────────────────────────────────────────────
    output = {
        "overall": overall,
        "by_type": by_type,
        "config": {
            "top_k": top_k,
            "recall_k": recall_k,
            "n_queries": len(qas),
            "n_docs": len(documents),
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nAblation results saved to {args.output}")


if __name__ == "__main__":
    main()
