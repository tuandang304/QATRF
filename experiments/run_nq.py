"""Experiment: QATRF on Natural Questions (NQ)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from datasets import load_dataset
from tqdm import tqdm

from qatrf.evaluation.metrics import evaluate_qa, evaluate_retrieval
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run QATRF on Natural Questions")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/nq_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    p_cfg = cfg["pipeline"]
    d_cfg = cfg["data"]

    print("Loading NQ dataset...")
    dataset = load_dataset("natural_questions", split=d_cfg["nq_split"])
    if d_cfg["max_samples"]:
        dataset = dataset.select(range(d_cfg["max_samples"]))

    # Build corpus from long answers
    documents, doc_ids, qas = [], [], []
    for sample in dataset:
        for i, annot in enumerate(sample["annotations"]["long_answer"]):
            text = annot.get("long_answer", "")
            if text:
                doc_id = f"{sample['id']}_{i}"
                documents.append(text)
                doc_ids.append(doc_id)

        short_answers = sample["annotations"]["short_answers"]
        if short_answers:
            qas.append({
                "query": sample["question"]["text"],
                "answer": short_answers[0]["text"][0] if short_answers[0]["text"] else "",
            })

    print(f"Corpus size: {len(documents)} | Queries: {len(qas)}")

    pipeline = QATRFPipeline(**p_cfg)
    pipeline.index(documents, doc_ids)

    predictions, ground_truths = [], []
    for qa in tqdm(qas, desc="Evaluating NQ"):
        result = pipeline.retrieve(qa["query"])
        # Use top-1 retrieved doc text as the answer proxy (replace with generator later)
        pred = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        predictions.append(pred)
        ground_truths.append(qa["answer"])

    metrics = evaluate_qa(predictions, ground_truths)
    print("NQ Results:", json.dumps(metrics, indent=2))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
