"""Sweep graph similarity thresholds on HotpotQA to find optimal value.

For each threshold, rebuilds the graph edges from document embeddings,
runs graph-only retrieval + full QATRF fusion, and measures Recall@k / MRR.

Usage:
    uv run python experiments/sweep_graph_threshold.py --max-samples 200
    uv run python experiments/sweep_graph_threshold.py --dataset mini
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qatrf.classifier.query_classifier import QueryClassifier
from qatrf.evaluation.metrics import evaluate_retrieval
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.entity_graph import EntityGraphRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever

DATA_FILES = {
    "mini":          "data/hotpotqa/hotpot_train_mini.json",
    "dev-fullwiki":  "data/hotpotqa/hotpot_dev_fullwiki_v1.json",
    "train":         "data/hotpotqa/hotpot_train_v1.1.json",
}

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def load_dataset(path, max_samples=None):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        data = raw[:max_samples] if max_samples else raw
    else:
        indices = sorted(raw["question"].keys(), key=lambda x: int(x))
        if max_samples:
            indices = indices[:max_samples]
        data = [
            {
                "_id":      raw["_id"][i],
                "question": raw["question"][i],
                "answer":   raw["answer"][i],
                "context":  raw["context"][i],
                "type":     raw.get("type", {}).get(i, "bridge"),
            }
            for i in indices
        ]

    documents, doc_ids, qas = [], [], []
    for sample in data:
        relevant_ids = []
        for title, sentences in sample["context"]:
            doc_id = f"{sample['_id']}_{title}"
            documents.append(" ".join(sentences))
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)
        qas.append({
            "query":        sample["question"],
            "answer":       sample.get("answer", ""),
            "relevant_ids": relevant_ids,
            "type":         sample.get("type", "bridge"),
        })
    return documents, doc_ids, qas


def load_config(path="configs/default.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run_graph_only(graph, bm25, qas, top_k, is_entity=False):
    """Graph-only retrieval."""
    retrieved, relevant = [], []
    for qa in tqdm(qas, desc="    Graph-only", leave=False):
        if is_entity:
            seeds = [r.doc_id for r in bm25.retrieve(qa["query"], top_k=1)]
            res = graph.retrieve(qa["query"], top_k=top_k, seed_doc_ids=seeds)
        else:
            seeds = [r.doc_id for r in bm25.retrieve(qa["query"], top_k=1)]
            res = graph.retrieve(seeds, top_k=top_k)
        retrieved.append([r.doc_id for r in res])
        relevant.append(qa["relevant_ids"])
    return retrieved, relevant


def run_qatrf_fusion(bm25, dense, graph, qas, top_k, is_entity=False):
    """QATRF with heuristic classifier + AdaptiveFusion (untrained)."""
    fusion = AdaptiveFusion()
    retrieved, relevant = [], []
    for qa in tqdm(qas, desc="    QATRF fusion", leave=False):
        query = qa["query"]
        type_probs = QueryClassifier.heuristic_classify(query)
        weights = fusion.get_weights(type_probs)

        bm25_res = bm25.retrieve(query, top_k=top_k)
        dense_res = dense.retrieve(query, top_k=top_k)
        seeds = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
        
        if is_entity:
            graph_res = graph.retrieve(query, top_k=top_k, seed_doc_ids=seeds)
        else:
            graph_res = graph.retrieve(seeds, top_k=top_k)

        fused = fuse_scores(
            {r.doc_id: r.score for r in bm25_res},
            {r.doc_id: r.score for r in dense_res},
            {r.doc_id: r.score for r in graph_res},
            weights,
        )
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        retrieved.append([d for d, _ in ranked])
        relevant.append(qa["relevant_ids"])
    return retrieved, relevant


def main():
    parser = argparse.ArgumentParser(description="Sweep graph similarity thresholds")
    parser.add_argument("--dataset", default="mini", choices=list(DATA_FILES))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k = cfg["pipeline"]["top_k"]
    recall_k = cfg["evaluation"]["recall_k"]

    print("=" * 70)
    print("  Graph Threshold Sweep — HotpotQA")
    print(f"  Dataset   : {args.dataset}")
    print(f"  Thresholds: {THRESHOLDS}")
    print(f"  top_k={top_k}  recall_k={recall_k}")
    print("=" * 70)

    # Load data
    print("\n[1] Loading dataset...")
    documents, doc_ids, qas = load_dataset(DATA_FILES[args.dataset], args.max_samples)
    print(f"    {len(documents):,} docs | {len(qas):,} queries")

    # Build BM25 + Dense (shared across all thresholds)
    cache_base = f"cache/sweep_{args.dataset}"
    os.makedirs(cache_base, exist_ok=True)

    c_cfg = cfg.get("compute", {})
    bm25 = BM25Retriever()
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )

    bm25_path = f"{cache_base}/bm25.pkl"
    dense_path = f"{cache_base}/dense.faiss"

    if os.path.exists(bm25_path):
        print("[2] Loading cached BM25...")
        bm25.load(bm25_path)
    else:
        print("[2] Building BM25...")
        bm25.index(documents, doc_ids)
        bm25.save(bm25_path)

    if os.path.exists(dense_path):
        print("[3] Loading cached Dense...")
        dense.load(f"{cache_base}/dense")
    else:
        print("[3] Building Dense...")
        dense.index(documents, doc_ids)
        dense.save(f"{cache_base}/dense")

    # Pre-compute embeddings for graph building (reused across thresholds)
    print("[4] Computing document embeddings for graph...")
    dense._load_model()
    embeddings = np.array(dense._encode(documents), dtype=np.float32)

    # Also run BM25-only and Dense-only as baselines
    print("\n[5] Running baselines (BM25-only, Dense-only)...")
    bm25_retrieved, bm25_relevant = [], []
    dense_retrieved, dense_relevant = [], []
    for qa in tqdm(qas, desc="    Baselines", leave=False):
        bm25_res = bm25.retrieve(qa["query"], top_k=top_k)
        dense_res = dense.retrieve(qa["query"], top_k=top_k)
        bm25_retrieved.append([r.doc_id for r in bm25_res])
        bm25_relevant.append(qa["relevant_ids"])
        dense_retrieved.append([r.doc_id for r in dense_res])
        dense_relevant.append(qa["relevant_ids"])

    bm25_metrics = evaluate_retrieval(bm25_retrieved, bm25_relevant, k=recall_k)
    dense_metrics = evaluate_retrieval(dense_retrieved, dense_relevant, k=recall_k)

    rk = f"Recall@{recall_k}"

    # Run Entity Graph once to compare
    print("\n[6] Running Entity Graph Retriever...")
    t0 = time.time()
    entity_graph = EntityGraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
    titles = [doc_id.split('_', 1)[-1] if '_' in doc_id else '' for doc_id in doc_ids]
    entity_graph.build_from_entities(doc_ids, documents, titles=titles)
    
    n_edges_ent = entity_graph._graph.number_of_edges()
    n_nodes_ent = entity_graph._graph.number_of_nodes()
    build_time_ent = time.time() - t0
    
    print(f"    Entity Graph: {n_nodes_ent} nodes, {n_edges_ent:,} edges ({build_time_ent:.1f}s)")
    
    ent_graph_ret, ent_graph_rel = run_graph_only(entity_graph, bm25, qas, top_k, is_entity=True)
    ent_graph_metrics = evaluate_retrieval(ent_graph_ret, ent_graph_rel, k=recall_k)

    ent_qatrf_ret, ent_qatrf_rel = run_qatrf_fusion(bm25, dense, entity_graph, qas, top_k, is_entity=True)
    ent_qatrf_metrics = evaluate_retrieval(ent_qatrf_ret, ent_qatrf_rel, k=recall_k)
    
    print(f"    Entity Graph-only : Recall@{recall_k}={ent_graph_metrics.get(rk, 0):.4f}  MRR={ent_graph_metrics.get('MRR', 0):.4f}")
    print(f"    Entity QATRF      : Recall@{recall_k}={ent_qatrf_metrics.get(rk, 0):.4f}  MRR={ent_qatrf_metrics.get('MRR', 0):.4f}")

    # Sweep thresholds for similarity graph
    results = []
    print(f"\n[7] Sweeping {len(THRESHOLDS)} thresholds for Similarity Graph...\n")

    for threshold in THRESHOLDS:
        print(f"  --- Threshold = {threshold} ---")
        t0 = time.time()

        # Rebuild graph with this threshold
        graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
        graph.build_from_similarity(doc_ids, documents, embeddings, threshold=threshold)
        n_edges = graph._graph.number_of_edges()
        n_nodes = graph._graph.number_of_nodes()
        n_isolated = sum(1 for n in graph._graph.nodes if graph._graph.degree(n) == 0)
        build_time = time.time() - t0

        print(f"    Graph: {n_nodes} nodes, {n_edges:,} edges, {n_isolated} isolated ({build_time:.1f}s)")

        # Graph-only
        graph_ret, graph_rel = run_graph_only(graph, bm25, qas, top_k, is_entity=False)
        graph_metrics = evaluate_retrieval(graph_ret, graph_rel, k=recall_k)

        # QATRF fusion with this graph
        qatrf_ret, qatrf_rel = run_qatrf_fusion(bm25, dense, graph, qas, top_k, is_entity=False)
        qatrf_metrics = evaluate_retrieval(qatrf_ret, qatrf_rel, k=recall_k)

        row = {
            "threshold": threshold,
            "n_edges": n_edges,
            "n_isolated": n_isolated,
            "pct_isolated": round(n_isolated / max(n_nodes, 1) * 100, 1),
            "graph_only": graph_metrics,
            "qatrf_fusion": qatrf_metrics,
            "build_time_s": round(build_time, 1),
        }
        results.append(row)

        rk = f"Recall@{recall_k}"
        print(f"    Graph-only : Recall@{recall_k}={graph_metrics.get(rk, 0):.4f}  MRR={graph_metrics.get('MRR', 0):.4f}")
        print(f"    QATRF      : Recall@{recall_k}={qatrf_metrics.get(rk, 0):.4f}  MRR={qatrf_metrics.get('MRR', 0):.4f}")
        print()

    # Summary table
    rk = f"Recall@{recall_k}"
    print("\n" + "=" * 90)
    print(f"{'Threshold':>10} {'Edges':>10} {'Isolated%':>10} | "
          f"{'Graph R@k':>10} {'Graph MRR':>10} | "
          f"{'QATRF R@k':>10} {'QATRF MRR':>10}")
    print("-" * 90)
    print(f"{'BM25-only':>10} {'—':>10} {'—':>10} | "
          f"{'—':>10} {'—':>10} | "
          f"{bm25_metrics.get(rk, 0):>10.4f} {bm25_metrics.get('MRR', 0):>10.4f}")
    print(f"{'Dense-only':>10} {'—':>10} {'—':>10} | "
          f"{'—':>10} {'—':>10} | "
          f"{dense_metrics.get(rk, 0):>10.4f} {dense_metrics.get('MRR', 0):>10.4f}")
    print("-" * 90)
    print(f"{'Entity Graph':>10} {'—':>10} {'—':>10} | "
          f"{ent_graph_metrics.get(rk, 0):>10.4f} {ent_graph_metrics.get('MRR', 0):>10.4f} | "
          f"{ent_qatrf_metrics.get(rk, 0):>10.4f} {ent_qatrf_metrics.get('MRR', 0):>10.4f}")
    print("-" * 90)

    best_graph_recall = 0
    best_qatrf_recall = 0
    best_graph_t = None
    best_qatrf_t = None

    for row in results:
        gr = row["graph_only"].get(rk, 0)
        qr = row["qatrf_fusion"].get(rk, 0)
        if gr > best_graph_recall:
            best_graph_recall = gr
            best_graph_t = row["threshold"]
        if qr > best_qatrf_recall:
            best_qatrf_recall = qr
            best_qatrf_t = row["threshold"]

        marker = ""
        if row["threshold"] == best_qatrf_t:
            marker = " ◄"
        print(f"{row['threshold']:>10.2f} {row['n_edges']:>10,} {row['pct_isolated']:>9.1f}% | "
              f"{gr:>10.4f} {row['graph_only'].get('MRR', 0):>10.4f} | "
              f"{qr:>10.4f} {row['qatrf_fusion'].get('MRR', 0):>10.4f}{marker}")

    print("=" * 90)
    print(f"\n  Best graph-only threshold : {best_graph_t} (Recall@{recall_k}={best_graph_recall:.4f})")
    print(f"  Best QATRF threshold      : {best_qatrf_t} (Recall@{recall_k}={best_qatrf_recall:.4f})")
    print(f"  BM25-only baseline        : Recall@{recall_k}={bm25_metrics.get(rk, 0):.4f}")
    print(f"  Dense-only baseline        : Recall@{recall_k}={dense_metrics.get(rk, 0):.4f}")

    # Save results
    out_path = Path("results/graph_threshold_sweep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "dataset": args.dataset,
        "n_queries": len(qas),
        "n_docs": len(documents),
        "top_k": top_k,
        "recall_k": recall_k,
        "baselines": {
            "bm25_only": bm25_metrics,
            "dense_only": dense_metrics,
            "entity_graph_only": ent_graph_metrics,
            "entity_qatrf_fusion": ent_qatrf_metrics,
        },
        "sweep": results,
        "best_graph_threshold": best_graph_t,
        "best_qatrf_threshold": best_qatrf_t,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved → {out_path}")


if __name__ == "__main__":
    main()
