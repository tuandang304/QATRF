"""Evaluate trained QATRF checkpoints on any HotpotQA split.

Loads the fine-tuned QueryClassifier and AdaptiveFusion weights produced by
``train.py``, builds (or reuses) retrieval indexes, and reports EM / F1 /
MRR / Recall@k per query type and overall.

Usage::

    # Evaluate on test set with trained checkpoints
    uv run python experiments/eval.py \\
        --data data/hotpotqa/hotpot_test_fullwiki_v1.json \\
        --classifier-ckpt checkpoints/classifier \\
        --fusion-ckpt     checkpoints/adaptive_fusion.pt

    # Quick sanity check (50 samples, heuristic classifier)
    uv run python experiments/eval.py \\
        --data data/hotpotqa/hotpot_test_fullwiki_v1.json \\
        --heuristic --max-samples 50

    # Evaluate on dev split, reuse existing index cache
    uv run python experiments/eval.py \\
        --data       data/hotpotqa/hotpot_dev_fullwiki_v1.json \\
        --cache-dir  cache/dev-fullwiki \\
        --classifier-ckpt checkpoints/classifier \\
        --fusion-ckpt     checkpoints/adaptive_fusion.pt

    # Evaluate on the original train split (sanity / train metrics)
    uv run python experiments/eval.py \\
        --data data/hotpotqa/hotpot_train_v1.1.json \\
        --classifier-ckpt checkpoints/classifier \\
        --fusion-ckpt     checkpoints/adaptive_fusion.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_hotpotqa_local

from qatrf.evaluation.metrics import evaluate_qa, evaluate_retrieval
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RunOutput = Tuple[List[str], List[str], List[List[str]], List[List[str]]]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_pipeline(pipeline: QATRFPipeline, qas: list) -> RunOutput:
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="Evaluating"):
        result = pipeline.retrieve(qa["query"])
        pred = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        preds.append(pred)
        gts.append(qa.get("answer", ""))
        retrieved.append([d["doc_id"] for d in result.retrieved_docs])
        relevant.append(qa.get("relevant_ids", []))
    return preds, gts, retrieved, relevant


def print_results(overall: dict, by_type: Dict[str, dict], recall_k: int) -> None:
    metric_keys = ["EM", "F1", "MRR", f"Recall@{recall_k}"]
    col = 12

    print("\n" + "=" * 62)
    print("  Overall")
    print("  " + "  ".join(f"{m:>{col}}" for m in metric_keys))
    print("  " + "  ".join(f"{overall.get(m, 0.0):>{col}.4f}" for m in metric_keys))

    if by_type:
        print("\n  Per query type")
        header = f"  {'Type':<18}" + "".join(f"{m:>{col}}" for m in metric_keys)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for qtype, metrics in sorted(by_type.items()):
            n = metrics.get("n", "?")
            row = f"  {qtype:<18}" + "".join(
                f"{metrics.get(m, 0.0):>{col}.4f}" for m in metric_keys
            )
            print(row + f"   (n={n})")
    print("=" * 62 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained QATRF on any HotpotQA split")
    parser.add_argument("--data",             required=True,
                        help="Path to a HotpotQA JSON file (any split)")
    parser.add_argument("--config",           default="configs/default.yaml")
    parser.add_argument("--output",           default=None,
                        help="Write metrics JSON here (default: auto-named under results/)")
    parser.add_argument("--cache-dir",        default=None,
                        help="Index cache dir — auto-derived from --data if not set")
    parser.add_argument("--classifier-ckpt",  default=None,
                        help="Path to trained classifier checkpoint dir (e.g. checkpoints/classifier)")
    parser.add_argument("--fusion-ckpt",      default=None,
                        help="Path to trained fusion checkpoint (e.g. checkpoints/adaptive_fusion.pt)")
    parser.add_argument("--heuristic",        action="store_true",
                        help="Use heuristic classifier instead of BERT (ignores --classifier-ckpt)")
    parser.add_argument("--max-samples",      type=int, default=None)
    args = parser.parse_args()

    cfg      = load_config(args.config)
    p_cfg    = cfg["pipeline"]
    recall_k = cfg["evaluation"]["recall_k"]

    # Auto-derive cache dir and output path from the data file name
    data_stem = Path(args.data).stem
    cache_dir = args.cache_dir or f"cache/{data_stem}"
    output    = args.output    or f"results/eval_{data_stem}.json"

    print("=" * 62)
    print("  QATRF — Evaluation")
    print(f"  Data        : {args.data}")
    print(f"  Cache dir   : {cache_dir}")
    print(f"  Classifier  : {'heuristic' if args.heuristic else (args.classifier_ckpt or 'random init')}")
    print(f"  Fusion ckpt : {args.fusion_ckpt or 'random init'}")
    print("=" * 62)

    # Load data
    print("\n[1] Loading dataset...")
    documents, doc_ids, qas = load_hotpotqa_local(args.data, args.max_samples)
    print(f"    {len(documents):,} docs | {len(qas):,} queries")

    # Build pipeline
    c_cfg = cfg.get("compute", {})
    pipeline = QATRFPipeline(
        top_k=p_cfg["top_k"],
        use_heuristic_classifier=args.heuristic,
        encoder_model=p_cfg.get("encoder_model", "bert-base-uncased"),
        dense_model=p_cfg.get("dense_model", "sentence-transformers/all-MiniLM-L6-v2"),
        graph_alpha=p_cfg.get("graph_alpha", 0.85),
        use_reranker=p_cfg.get("use_reranker", False),
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )

    # Load trained checkpoints
    if not args.heuristic and args.classifier_ckpt:
        print(f"\n[2] Loading classifier checkpoint: {args.classifier_ckpt}")
        pipeline.classifier.load(args.classifier_ckpt)

    if args.fusion_ckpt:
        print(f"\n[3] Loading fusion checkpoint: {args.fusion_ckpt}")
        pipeline.fusion.load(args.fusion_ckpt)

    # Build or load retrieval indexes
    print(f"\n[4] Building / loading indexes from '{cache_dir}'...")
    pipeline.index_or_load(documents, doc_ids, cache_dir=cache_dir)

    # Run evaluation
    print("\n[5] Running evaluation...")
    preds, gts, retrieved, relevant = run_pipeline(pipeline, qas)

    # Compute metrics
    overall = {
        **evaluate_qa(preds, gts),
        **evaluate_retrieval(retrieved, relevant, k=recall_k),
    }

    # Per-type breakdown
    by_type: Dict[str, dict] = {}
    buckets: Dict[str, list] = {}
    for qa, pred, gt, retr, rel in zip(qas, preds, gts, retrieved, relevant):
        qtype = qa.get("type", "unknown")
        buckets.setdefault(qtype, []).append((pred, gt, retr, rel))

    for qtype, samples in buckets.items():
        by_type[qtype] = {
            "n": len(samples),
            **evaluate_qa([s[0] for s in samples], [s[1] for s in samples]),
            **evaluate_retrieval([s[2] for s in samples], [s[3] for s in samples], k=recall_k),
        }

    print_results(overall, by_type, recall_k)

    # Save results
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    payload = {"overall": overall, "by_type": by_type, "config": {
        "data": args.data,
        "classifier_ckpt": args.classifier_ckpt,
        "fusion_ckpt": args.fusion_ckpt,
        "heuristic": args.heuristic,
        "max_samples": args.max_samples,
    }}
    with open(output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
