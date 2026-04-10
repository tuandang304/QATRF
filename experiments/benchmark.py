"""
Benchmark script comparing QATRF against standard baselines on the mixed dataset.
Computes Recall@10, MRR@10, and latency per query.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(r"d:\paper\QATRF\src")))

from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.evaluation.metrics import compute_recall_at_k, compute_mrr, compute_ndcg_at_k, compute_rrf

def minmax_scale(scores_dict):
    if not scores_dict: return {}
    vals = list(scores_dict.values())
    mn, mx = min(vals), max(vals)
    if mx == mn: return {k: 0.0 for k in scores_dict}
    return {k: (v - mn) / (mx - mn) for k, v in scores_dict.items()}

import argparse

def run_benchmark(data_dir, out_file):
    
    with open(f"{data_dir}/corpus.json", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(f"{data_dir}/queries.json", encoding="utf-8") as f:
        queries = json.load(f)
        
    documents = [d["text"] for d in corpus]
    doc_ids = [d["doc_id"] for d in corpus]
    
    print(f"Loaded {len(documents)} documents and {len(queries)} queries.")
    print("Initializing Retrievers (BM25, Dense, Graph, QATRF)...")
    
    qatrf = QATRFPipeline() # Uses trained QueryClassifier and trained AdaptiveFusion
    
    # Try to load from oracle label cache to save 10+ minutes per run
    ds_name = Path(data_dir).name.replace("benchmark_", "")
    cache_dir = f"cache/oracle_{ds_name}"
    
    if os.path.exists(f"{cache_dir}/graph.pkl"):
        print(f"Loading cached indexes from {cache_dir}...")
        qatrf.bm25.load(f"{cache_dir}/bm25.pkl")
        qatrf.dense.load(f"{cache_dir}/dense")
        qatrf.graph.load(f"{cache_dir}/graph.pkl")
        qatrf._indexed = True
    else:
        print("No cache found, indexing from scratch...")
        qatrf.index(documents, doc_ids)
    
    # Direct access to the internal initialized retrievers for baseline testing
    bm25 = qatrf.bm25
    dense = qatrf.dense
    graph = qatrf.graph
    
    results = []
    
    print("Running evaluations...")
    for q in tqdm(queries):
        query_text = q["query"]
        relevant_ids = set(q["relevant_ids"])
        q_type = q["type"]
        
        # 1. BM25 Only
        start = time.perf_counter()
        bm25_res = bm25.retrieve(query_text, top_k=10)
        t_bm25 = time.perf_counter() - start
        scores_bm25 = [r.doc_id for r in bm25_res]
        
        # 2. Dense Vector Only
        start = time.perf_counter()
        dense_res = dense.retrieve(query_text, top_k=10)
        t_dense = time.perf_counter() - start
        scores_dense = [r.doc_id for r in dense_res]
        
        # 3. Fixed 50/50 Hybrid (BM25 + Dense) — Linear Interpolation
        start = time.perf_counter()
        scaled_b = minmax_scale({r.doc_id: r.score for r in bm25_res})
        scaled_d = minmax_scale({r.doc_id: r.score for r in dense_res})
        hybrid_scores = {}
        for d_id in set(list(scaled_b.keys()) + list(scaled_d.keys())):
            hybrid_scores[d_id] = 0.5 * scaled_b.get(d_id, 0.0) + 0.5 * scaled_d.get(d_id, 0.0)
        hybrid_ids = sorted(hybrid_scores.keys(), key=lambda x: hybrid_scores[x], reverse=True)[:10]
        t_hybrid = time.perf_counter() - start + t_bm25 + t_dense
        
        # 4. RRF Hybrid (Reciprocal Rank Fusion, k=60) — Standard strong baseline
        start = time.perf_counter()
        rrf_ids = compute_rrf(
            [[r.doc_id for r in bm25_res], [r.doc_id for r in dense_res]],
            k_param=60, top_k=10
        )
        t_rrf = time.perf_counter() - start + t_bm25 + t_dense
        
        # 5. Graph Only (Using top 3 BM25 as seeds)
        start = time.perf_counter()
        seeds = scores_bm25[:3]
        graph_res = graph.retrieve(query_text, seed_doc_ids=seeds, top_k=10, fast=True) if seeds else []
        t_graph = time.perf_counter() - start
        scores_graph = [r.doc_id for r in graph_res]
        
        # 6. QATRF (Adaptive)
        start = time.perf_counter()
        qatrf_res = qatrf.retrieve(query_text)
        t_qatrf = time.perf_counter() - start
        scores_qatrf = [r["doc_id"] for r in qatrf_res.retrieved_docs[:10]]
        
        # Evaluate
        for method, ids, lat in [
            ("BM25", scores_bm25, t_bm25),
            ("Dense", scores_dense, t_dense),
            ("Hybrid_50_50", hybrid_ids, t_hybrid),
            ("RRF_Hybrid", rrf_ids, t_rrf),
            ("Graph", scores_graph, t_graph),
            ("QATRF", scores_qatrf, t_qatrf)
        ]:
            recall = compute_recall_at_k(ids, list(relevant_ids), k=10)
            mrr = compute_mrr(ids, list(relevant_ids))
            ndcg = compute_ndcg_at_k(ids, list(relevant_ids), k=10)
            
            results.append({
                "query_id": q["query_id"],
                "query_type": q_type,
                "method": method,
                "recall_10": recall,
                "mrr_10": mrr,
                "ndcg_10": ndcg,
                "latency_ms": lat * 1000
            })
            
    df = pd.DataFrame(results)
    
    print("\n--- PERFORMANCE BY METHOD AND QUERY TYPE ---")
    agg_df = df.groupby(["method", "query_type"])[["recall_10", "mrr_10", "ndcg_10", "latency_ms"]].mean().reset_index()
    print(agg_df.to_string(index=False))
    
    print("\n--- OVERALL PERFORMANCE ---")
    overall_df = df.groupby("method")[["recall_10", "mrr_10", "ndcg_10", "latency_ms"]].mean().reset_index()
    overall_df = overall_df.sort_values("ndcg_10", ascending=False)
    print(overall_df.to_string(index=False))
    
    df.to_csv(out_file, index=False)
    print(f"\nSaved raw results to {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/benchmark")
    parser.add_argument("--out-file", default="benchmark_results.csv")
    args = parser.parse_args()
    
    run_benchmark(args.data_dir, args.out_file)
