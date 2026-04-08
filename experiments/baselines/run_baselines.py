"""Run all 5 baseline retrieval systems on HotpotQA and print a comparison table.

Baselines (§4.2 of IDEA.md):
    1. BM25-only
    2. Dense-only
    3. BM25 + Dense fixed  (w1=0.5, w2=0.5, w3=0)
    4. Graph-only
    5. Static hybrid       (w1=w2=w3=1/3)

Usage::

    # Fastest: use local mini dataset (1000 samples)
    uv run python experiments/baselines/run_baselines.py --local

    # Full dataset from Kaggle
    uv run python experiments/baselines/run_baselines.py

    # Limit samples
    uv run python experiments/baselines/run_baselines.py --local --max-samples 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from qatrf.evaluation.metrics import evaluate_retrieval, evaluate_qa
from qatrf.fusion.adaptive_fusion import fuse_scores
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever

# Add experiments/ to path for data_loader
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf


# ---------------------------------------------------------------------------
# Baseline runners
# ---------------------------------------------------------------------------

def run_bm25_only(bm25, qas, top_k):
    all_retrieved, all_relevant, predictions, ground_truths = [], [], [], []
    for qa in tqdm(qas, desc="BM25-only"):
        results = bm25.retrieve(qa["query"], top_k=top_k)
        pred = results[0].text if results else ""
        predictions.append(pred)
        ground_truths.append(qa["answer"])
        all_retrieved.append([r.doc_id for r in results])
        all_relevant.append(qa["relevant_ids"])
    return predictions, ground_truths, all_retrieved, all_relevant


def run_dense_only(dense, qas, top_k):
    all_retrieved, all_relevant, predictions, ground_truths = [], [], [], []
    for qa in tqdm(qas, desc="Dense-only"):
        results = dense.retrieve(qa["query"], top_k=top_k)
        pred = results[0].text if results else ""
        predictions.append(pred)
        ground_truths.append(qa["answer"])
        all_retrieved.append([r.doc_id for r in results])
        all_relevant.append(qa["relevant_ids"])
    return predictions, ground_truths, all_retrieved, all_relevant


def run_graph_only(graph, qas, bm25, top_k):
    """Graph-only: seed from BM25 top-1 to get an entry point."""
    all_retrieved, all_relevant, predictions, ground_truths = [], [], [], []
    for qa in tqdm(qas, desc="Graph-only"):
        seeds = bm25.retrieve(qa["query"], top_k=1)
        seed_ids = [r.doc_id for r in seeds]
        results = graph.retrieve(seed_ids, top_k=top_k)
        pred = results[0].text if results else ""
        predictions.append(pred)
        ground_truths.append(qa["answer"])
        all_retrieved.append([r.doc_id for r in results])
        all_relevant.append(qa["relevant_ids"])
    return predictions, ground_truths, all_retrieved, all_relevant


def run_fixed_fusion(bm25, dense, graph, qas, weights, top_k, desc):
    """Generic fixed-weight fusion baseline."""
    all_retrieved, all_relevant, predictions, ground_truths = [], [], [], []
    for qa in tqdm(qas, desc=desc):
        bm25_res = bm25.retrieve(qa["query"], top_k=top_k)
        dense_res = dense.retrieve(qa["query"], top_k=top_k)
        seed_ids = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
        graph_res = graph.retrieve(seed_ids, top_k=top_k)

        bm25_scores = {r.doc_id: r.score for r in bm25_res}
        dense_scores = {r.doc_id: r.score for r in dense_res}
        graph_scores = {r.doc_id: r.score for r in graph_res}

        fused = fuse_scores(bm25_scores, dense_scores, graph_scores, weights)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

        # Collect texts
        all_texts = {r.doc_id: r.text for r in bm25_res + dense_res + graph_res}
        pred = all_texts.get(ranked[0][0], "") if ranked else ""

        predictions.append(pred)
        ground_truths.append(qa["answer"])
        all_retrieved.append([doc_id for doc_id, _ in ranked])
        all_relevant.append(qa["relevant_ids"])
    return predictions, ground_truths, all_retrieved, all_relevant


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def compute_metrics(predictions, ground_truths, all_retrieved, all_relevant, recall_k):
    qa = evaluate_qa(predictions, ground_truths)
    ret = evaluate_retrieval(all_retrieved, all_relevant, k=recall_k)
    return {**qa, **ret}


def print_table(results: dict):
    metrics = ["EM", "F1", "MRR", next(k for k in list(results.values())[0] if k.startswith("Recall"))]
    header = f"{'Baseline':<30}" + "".join(f"{m:>12}" for m in metrics)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, scores in results.items():
        row = f"{name:<30}" + "".join(f"{scores.get(m, 0.0):>12.4f}" for m in metrics)
        print(row)
    print("=" * len(header))


def main():
    parser = argparse.ArgumentParser(description="Run all baselines on HotpotQA")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/baselines_results.json")
    parser.add_argument("--local", action="store_true",
                        help="Use local data/hotpot_train_mini.json instead of downloading")
    parser.add_argument("--local-path", default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None,
                        help="Override top_k from config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k = args.top_k or cfg["pipeline"]["top_k"]
    recall_k = cfg["evaluation"]["recall_k"]
    d_cfg = cfg["data"]
    max_samples = args.max_samples or d_cfg.get("max_samples")

    # --- Load data ---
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

    # --- Build indexes (once, shared across all baselines) ---
    print("\nBuilding BM25 index...")
    bm25 = BM25Retriever()
    bm25.index(documents, doc_ids)

    print("Building Dense index...")
    c_cfg = cfg.get("compute", {})
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )
    dense.index(documents, doc_ids)

    print("Building Graph index...")
    dense._load_model()
    embeddings = dense._encode(documents)
    graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
    threshold = cfg["retrieval"]["graph_similarity_threshold"]
    graph.build_from_similarity(doc_ids, documents, np.array(embeddings), threshold=threshold)

    print("\nRunning baselines...\n")
    all_results = {}

    # 1. BM25-only
    preds, gts, retrieved, relevant = run_bm25_only(bm25, qas, top_k)
    all_results["1. BM25-only"] = compute_metrics(preds, gts, retrieved, relevant, recall_k)

    # 2. Dense-only
    preds, gts, retrieved, relevant = run_dense_only(dense, qas, top_k)
    all_results["2. Dense-only"] = compute_metrics(preds, gts, retrieved, relevant, recall_k)

    # 3. BM25 + Dense fixed (0.5 / 0.5 / 0.0)
    preds, gts, retrieved, relevant = run_fixed_fusion(
        bm25, dense, graph, qas,
        weights={"bm25": 0.5, "dense": 0.5, "graph": 0.0},
        top_k=top_k, desc="BM25+Dense fixed"
    )
    all_results["3. BM25+Dense fixed (0.5/0.5)"] = compute_metrics(preds, gts, retrieved, relevant, recall_k)

    # 4. Graph-only
    preds, gts, retrieved, relevant = run_graph_only(graph, qas, bm25, top_k)
    all_results["4. Graph-only"] = compute_metrics(preds, gts, retrieved, relevant, recall_k)

    # 5. Static hybrid (1/3 / 1/3 / 1/3)
    preds, gts, retrieved, relevant = run_fixed_fusion(
        bm25, dense, graph, qas,
        weights={"bm25": 1/3, "dense": 1/3, "graph": 1/3},
        top_k=top_k, desc="Static hybrid"
    )
    all_results["5. Static hybrid (1/3 each)"] = compute_metrics(preds, gts, retrieved, relevant, recall_k)

    # --- Print and save ---
    print_table(all_results)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
