"""Full experiment runner: QATRF vs all 5 baselines on HotpotQA.

Builds indexes once, then evaluates every system and prints:
  - Overall comparison table (all systems)
  - Per-query-type breakdown (all systems × lexical / semantic / comparison)

Results are saved to a single JSON file.

Usage::

    # Quick run on mini dataset
    uv run python experiments/run_experiments.py --local --heuristic

    # Limit samples for a fast sanity check
    uv run python experiments/run_experiments.py --local --heuristic --max-samples 50

    # Full dataset
    uv run python experiments/run_experiments.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf
from baselines.run_baselines import (
    run_bm25_only,
    run_dense_only,
    run_graph_only,
    run_fixed_fusion,
    compute_metrics,
    print_table,
)

from qatrf.evaluation.metrics import evaluate_retrieval, evaluate_qa
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever


# ---------------------------------------------------------------------------
# Type-bucket helpers  (shared by all systems)
# ---------------------------------------------------------------------------

RunOutput = Tuple[List[str], List[str], List[List[str]], List[List[str]]]


def bucket_by_type(
    qas: list,
    preds: List[str],
    gts: List[str],
    retrieved: List[List[str]],
    relevant: List[List[str]],
) -> Dict[str, list]:
    """Group (pred, gt, retrieved, relevant) tuples by query type."""
    buckets: Dict[str, list] = {}
    for qa, pred, gt, retr, rel in zip(qas, preds, gts, retrieved, relevant):
        qtype = qa.get("type", "unknown")
        buckets.setdefault(qtype, []).append((pred, gt, retr, rel))
    return buckets


def compute_type_metrics(buckets: dict, recall_k: int) -> dict:
    result = {}
    for qtype, samples in buckets.items():
        preds    = [s[0] for s in samples]
        gts      = [s[1] for s in samples]
        retrieved = [s[2] for s in samples]
        relevant  = [s[3] for s in samples]
        result[qtype] = {
            "n": len(samples),
            **evaluate_qa(preds, gts),
            **evaluate_retrieval(retrieved, relevant, k=recall_k),
        }
    return result


# ---------------------------------------------------------------------------
# QATRF runner
# ---------------------------------------------------------------------------

def run_qatrf(pipeline, qas, top_k) -> RunOutput:
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="QATRF"):
        result = pipeline.retrieve(qa["query"])
        pred = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        preds.append(pred)
        gts.append(qa["answer"])
        retrieved.append([d["doc_id"] for d in result.retrieved_docs])
        relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_type_table(systems: dict[str, dict], recall_k: int):
    """Print a per-query-type breakdown for every system.

    systems: {system_name: {qtype: {metric: value}}}
    """
    all_types = sorted({qt for s in systems.values() for qt in s})
    metric_keys = ["EM", "F1", "MRR", f"Recall@{recall_k}"]

    for qtype in all_types:
        n = list(systems.values())[0].get(qtype, {}).get("n", "?")
        print(f"\n  Query type: {qtype}  (n={n})")
        header = f"    {'System':<35}" + "".join(f"{m:>10}" for m in metric_keys)
        print(header)
        print("    " + "-" * (len(header) - 4))
        for sname, type_metrics in systems.items():
            scores = type_metrics.get(qtype, {})
            row = f"    {sname:<35}" + "".join(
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
    parser = argparse.ArgumentParser(description="Run QATRF vs baselines on HotpotQA")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/full_results.json")
    parser.add_argument("--local", action="store_true",
                        help="Use local data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--local-path", default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--heuristic", action="store_true",
                        help="Use heuristic classifier (faster, no BERT)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k   = args.top_k or cfg["pipeline"]["top_k"]
    recall_k = cfg["evaluation"]["recall_k"]
    d_cfg   = cfg["data"]
    max_samples = args.max_samples or d_cfg.get("max_samples")

    # ── Load data ────────────────────────────────────────────────────────────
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

    # ── Build shared indexes ──────────────────────────────────────────────────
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

    # ── Run all systems ───────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("Running systems...\n")

    runs: dict[str, RunOutput] = {}

    preds, gts, retr, rel = run_bm25_only(bm25, qas, top_k)
    runs["1. BM25-only"] = (preds, gts, retr, rel)

    preds, gts, retr, rel = run_dense_only(dense, qas, top_k)
    runs["2. Dense-only"] = (preds, gts, retr, rel)

    preds, gts, retr, rel = run_fixed_fusion(
        bm25, dense, graph, qas,
        weights={"bm25": 0.5, "dense": 0.5, "graph": 0.0},
        top_k=top_k, desc="BM25+Dense fixed",
    )
    runs["3. BM25+Dense fixed (0.5/0.5)"] = (preds, gts, retr, rel)

    preds, gts, retr, rel = run_graph_only(graph, qas, bm25, top_k)
    runs["4. Graph-only"] = (preds, gts, retr, rel)

    preds, gts, retr, rel = run_fixed_fusion(
        bm25, dense, graph, qas,
        weights={"bm25": 1/3, "dense": 1/3, "graph": 1/3},
        top_k=top_k, desc="Static hybrid",
    )
    runs["5. Static hybrid (1/3 each)"] = (preds, gts, retr, rel)

    # QATRF — reuse already-built indexes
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

    preds, gts, retr, rel = run_qatrf(pipeline, qas, top_k)
    runs["6. QATRF (ours)"] = (preds, gts, retr, rel)

    # ── Compute metrics ───────────────────────────────────────────────────────
    overall: dict[str, dict] = {}
    by_type: dict[str, dict] = {}   # {system: {qtype: {metric: value}}}

    for name, (preds, gts, retr, rel) in runs.items():
        overall[name] = compute_metrics(preds, gts, retr, rel, recall_k)
        by_type[name] = compute_type_metrics(
            bucket_by_type(qas, preds, gts, retr, rel), recall_k
        )

    # ── Print ─────────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("RESULTS — Overall")
    print_table(overall)

    print("\n" + "=" * 62)
    print("RESULTS — By Query Type (all systems)")
    print_type_table(by_type, recall_k)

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
    print(f"\nFull results saved to {args.output}")


if __name__ == "__main__":
    main()
