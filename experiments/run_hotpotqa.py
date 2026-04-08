"""Experiment: QATRF on HotpotQA (multi-hop)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

from qatrf.evaluation.metrics import evaluate_qa, evaluate_retrieval
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run QATRF on HotpotQA")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/hotpotqa_results.json")
    parser.add_argument("--local", action="store_true",
                        help="Use local data/hotpot_train_mini.json instead of downloading")
    parser.add_argument("--local-path", default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--source",
        choices=["kaggle", "huggingface"],
        default="kaggle",
        help="Dataset source when not using --local (default: kaggle)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    p_cfg = cfg["pipeline"]
    d_cfg = cfg["data"]
    max_samples = args.max_samples or d_cfg.get("max_samples")

    print("Loading HotpotQA dataset...")
    if args.local:
        documents, doc_ids, qas = load_hotpotqa_local(args.local_path, max_samples)
    elif args.source == "kaggle":
        try:
            documents, doc_ids, qas = load_hotpotqa_kaggle(
                d_cfg["hotpotqa_split"], max_samples
            )
        except Exception as e:
            print(f"Kaggle load failed ({e}), falling back to HuggingFace...")
            documents, doc_ids, qas = load_hotpotqa_hf(
                d_cfg["hotpotqa_split"], max_samples
            )
    else:
        documents, doc_ids, qas = load_hotpotqa_hf(
            d_cfg["hotpotqa_split"], max_samples
        )

    print(f"Corpus size: {len(documents)} | Queries: {len(qas)}")

    pipeline = QATRFPipeline(**p_cfg)
    pipeline.index(documents, doc_ids)

    predictions, ground_truths = [], []
    all_retrieved_ids, all_relevant_ids = [], []

    for qa in tqdm(qas, desc="Evaluating HotpotQA"):
        result = pipeline.retrieve(qa["query"])
        pred = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        predictions.append(pred)
        ground_truths.append(qa["answer"])

        all_retrieved_ids.append([d["doc_id"] for d in result.retrieved_docs])
        all_relevant_ids.append(qa["relevant_ids"])

    qa_metrics = evaluate_qa(predictions, ground_truths)
    ret_metrics = evaluate_retrieval(
        all_retrieved_ids, all_relevant_ids, k=cfg["evaluation"]["recall_k"]
    )
    metrics = {**qa_metrics, **ret_metrics}

    print("HotpotQA Results:", json.dumps(metrics, indent=2))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
