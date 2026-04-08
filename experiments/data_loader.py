"""Shared HotpotQA data loading utilities for all experiment scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


def load_hotpotqa_local(path: str, max_samples: Optional[int] = None):
    """Load HotpotQA from a local JSON file.

    Handles two formats automatically:
    - List format: standard HotpotQA ``[{...}, {...}]``
    - Columnar format: pandas ``orient='columns'`` export produced by
      ``df.to_json()`` — keys are field names, values are {row_idx: value}.

    Args:
        path:        Path to the local JSON file.
        max_samples: If set, truncate to this many samples.

    Returns:
        (documents, doc_ids, qas)
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        if max_samples:
            data = data[:max_samples]
        return _parse_hotpotqa(data)

    # Columnar format: {field: {str_idx: value}}
    return _parse_hotpotqa_columnar(data, max_samples)


def load_hotpotqa_kaggle(split: str, max_samples: Optional[int] = None):
    """Load HotpotQA from Kaggle via kagglehub."""
    import kagglehub

    print("Downloading HotpotQA from Kaggle...")
    dataset_path = kagglehub.dataset_download(
        "jeromeblanchet/hotpotqa-question-answering-dataset"
    )

    split_files = {
        "train": "hotpot_train_v1.1.json",
        "validation": "hotpot_dev_fullwiki_v1.json",
        "dev": "hotpot_dev_fullwiki_v1.json",
    }
    filename = split_files.get(split)
    if filename is None:
        raise ValueError(f"Unknown split '{split}'. Choose from: {list(split_files)}")

    json_path = Path(dataset_path) / filename
    if not json_path.exists():
        candidates = list(Path(dataset_path).rglob(f"*{split}*"))
        if not candidates:
            candidates = list(Path(dataset_path).rglob("*.json"))
        if not candidates:
            raise FileNotFoundError(f"Could not find {filename} under {dataset_path}")
        json_path = candidates[0]
        print(f"Using file: {json_path}")

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    if max_samples:
        data = data[:max_samples]

    return _parse_hotpotqa(data)


def load_hotpotqa_hf(split: str, max_samples: Optional[int] = None):
    """Load HotpotQA from HuggingFace datasets."""
    from datasets import load_dataset

    dataset = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split)
    if max_samples:
        dataset = dataset.select(range(max_samples))

    documents, doc_ids, qas = [], [], []
    for sample in dataset:
        context_titles = sample["context"]["title"]
        context_sentences = sample["context"]["sentences"]
        relevant_ids = []
        for title, sentences in zip(context_titles, context_sentences):
            doc_text = " ".join(sentences)
            doc_id = f"{sample['id']}_{title}"
            documents.append(doc_text)
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)

        qas.append({
            "query": sample["question"],
            "answer": sample["answer"],
            "relevant_ids": relevant_ids,
            "type": sample.get("type", "unknown"),
        })

    return documents, doc_ids, qas


def _parse_hotpotqa_columnar(data: dict, max_samples: Optional[int] = None):
    """Parse pandas columnar JSON (orient='columns') into (documents, doc_ids, qas)."""
    indices = sorted(data["question"].keys(), key=lambda x: int(x))
    if max_samples:
        indices = indices[:max_samples]

    documents, doc_ids, qas = [], [], []
    for idx in indices:
        sample_id = data["_id"][idx]
        question = data["question"][idx]
        answer = data["answer"][idx]
        context = data["context"][idx]       # [[title, [sent, ...]], ...]
        qtype = data.get("type", {}).get(idx, "unknown")

        relevant_ids = []
        for title, sentences in context:
            doc_text = " ".join(sentences)
            doc_id = f"{sample_id}_{title}"
            documents.append(doc_text)
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)

        qas.append({
            "query": question,
            "answer": answer,
            "relevant_ids": relevant_ids,
            "type": qtype,
        })

    return documents, doc_ids, qas


def _parse_hotpotqa(data: list):
    """Parse raw HotpotQA JSON list into (documents, doc_ids, qas)."""
    documents, doc_ids, qas = [], [], []
    for sample in data:
        relevant_ids = []
        for title, sentences in sample["context"]:
            doc_text = " ".join(sentences)
            doc_id = f"{sample['_id']}_{title}"
            documents.append(doc_text)
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)

        qas.append({
            "query": sample["question"],
            "answer": sample["answer"],
            "relevant_ids": relevant_ids,
            "type": sample.get("type", "unknown"),
        })

    return documents, doc_ids, qas
