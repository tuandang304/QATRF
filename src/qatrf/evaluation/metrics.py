from __future__ import annotations

import re
import string
from typing import List


# ---------------------------------------------------------------------------
# String normalisation (standard QA preprocessing)
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and articles."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in {"a", "an", "the"}]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Single-pair metrics
# ---------------------------------------------------------------------------

def compute_exact_match(prediction: str, ground_truth: str) -> float:
    return float(_normalize_text(prediction) == _normalize_text(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_text(prediction).split()
    gold_tokens = _normalize_text(ground_truth).split()

    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
    recall = len(common) / len(gold_tokens) if gold_tokens else 0.0

    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def compute_recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Fraction of relevant documents found in the top-k retrieved."""
    if not relevant_ids:
        return 0.0
    hits = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(hits) / len(relevant_ids)


def compute_mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """Mean Reciprocal Rank — position of first relevant document."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate_retrieval(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]],
    k: int = 10,
) -> dict[str, float]:
    """Compute Recall@k and MRR averaged over a dataset."""
    recalls, mrrs = [], []
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        recalls.append(compute_recall_at_k(retrieved, relevant, k))
        mrrs.append(compute_mrr(retrieved, relevant))

    return {
        f"Recall@{k}": sum(recalls) / len(recalls),
        "MRR": sum(mrrs) / len(mrrs),
    }


def evaluate_qa(
    predictions: List[str],
    ground_truths: List[str],
) -> dict[str, float]:
    """Compute EM and F1 averaged over a QA dataset."""
    ems, f1s = [], []
    for pred, gold in zip(predictions, ground_truths):
        ems.append(compute_exact_match(pred, gold))
        f1s.append(compute_f1(pred, gold))

    return {
        "EM": sum(ems) / len(ems),
        "F1": sum(f1s) / len(f1s),
    }
