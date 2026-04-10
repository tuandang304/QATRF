"""QATRF — Training script.

Trains two learnable components and saves checkpoints:

  Stage 1 — QueryClassifier
    Fine-tunes BERT on HotpotQA query types (bridge / comparison → 2 classes
    mapped to lexical / multi_hop). Uses cross-entropy loss.
    Checkpoint: checkpoints/classifier/

  Stage 2 — AdaptiveFusion
    Trains the MLP weight-generator using a retrieval ranking loss (ListNet).
    For each query the target weight vector is the one that maximises Recall@k
    on the training set.  Uses the already-fine-tuned classifier to get
    type_probs, then optimises the MLP to produce weights that rank gold docs
    higher than non-gold docs.
    Checkpoint: checkpoints/adaptive_fusion.pt

Usage::

    # Quick test (50 samples, 1 epoch each stage)
    uv run python train.py --dataset mini --max-samples 50 --epochs-cls 1 --epochs-fusion 1

    # Full training on dev-fullwiki
    uv run python train.py --dataset dev-fullwiki --epochs-cls 3 --epochs-fusion 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from qatrf.classifier.query_classifier import QueryClassifier, QueryType
from qatrf.evaluation.metrics import compute_recall_at_k
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever

DATA_FILES = {
    "mini":           "data/hotpotqa/hotpot_train_mini.json",
    "train":          "data/hotpotqa/hotpot_train_v1.1.json",
    "dev-fullwiki":   "data/hotpotqa/hotpot_dev_fullwiki_v1.json",
    "dev-distractor": "data/hotpotqa/hotpot_dev_distractor_v1.json",
}

# HotpotQA types → our 3-class label index
TYPE_MAP = {
    "comparison": 0,   # lexical
    "bridge":     2,   # multi_hop
}
IDX_TO_PROB = {
    0: {QueryType.LEXICAL: 0.8, QueryType.SEMANTIC: 0.1, QueryType.MULTI_HOP: 0.1},
    2: {QueryType.LEXICAL: 0.1, QueryType.SEMANTIC: 0.2, QueryType.MULTI_HOP: 0.7},
}


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset(path: str, max_samples=None):
    import os
    if os.path.isdir(path):
        # New unified "mixed" dataset format
        corpus_path = os.path.join(path, "corpus.json")
        if os.path.exists(corpus_path):
            with open(corpus_path, encoding="utf-8") as f:
                corpus = json.load(f)
            documents = [d["text"] for d in corpus]
            doc_ids = [d["doc_id"] for d in corpus]
        else:
            documents, doc_ids = [], []

        with open(os.path.join(path, "queries.json"), encoding="utf-8") as f:
            qas_raw = json.load(f)
        
        
        qas_raw = qas_raw[:max_samples] if max_samples else qas_raw
        # TYPE_MAP expects string label.
        # Our generic dataset uses "lexical", "semantic", "multi_hop"
        # We'll map them back to the integer indices directly or bypass TYPE_MAP inside the loader.
        # Actually, TYPE_MAP in train.py maps "comparison" -> 0, "bridge" -> 2.
        # For the generic string types, we'll map them directly:
        generic_map = {"lexical": 0, "semantic": 1, "multi_hop": 2, "uniform": 0}
        
        qas = []
        for q in qas_raw:
            q["generic_type_id"] = generic_map.get(q.get("type", "uniform"), 0)
            qas.append(q)
            
        return documents, doc_ids, qas
    else:    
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


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 1 — QueryClassifier fine-tuning
# ═══════════════════════════════════════════════════════════════════════════════

class QueryTypeDataset(Dataset):
    def __init__(self, qas, tokenizer, max_length=128):
        self.samples = []
        for qa in qas:
            if "oracle_probs" in qa:
                probs = qa["oracle_probs"]
                soft_label = [probs["lexical"], probs["semantic"], probs["multi_hop"]]
                self.samples.append((qa["query"], soft_label, True))
            elif "generic_type_id" in qa:
                self.samples.append((qa["query"], qa["generic_type_id"], False))
            elif qa.get("type") in TYPE_MAP:
                self.samples.append((qa["query"], TYPE_MAP[qa["type"]], False))
                
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        query, label, is_soft = self.samples[idx]
        enc = self.tokenizer(
            query, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        
        # CrossEntropyLoss in PyTorch 2.x supports probability targets natively.
        if is_soft:
            item["label_probs"] = torch.tensor(label, dtype=torch.float32)
            item["label"] = torch.argmax(item["label_probs"])
        else:
            item["label"] = torch.tensor(label, dtype=torch.long)
            probs = torch.zeros(3, dtype=torch.float32)
            probs[label] = 1.0
            item["label_probs"] = probs
            
        return item


def train_classifier(qas, cfg, epochs, batch_size, lr, checkpoint_dir, device):
    print("\n" + "=" * 62)
    print("Stage 1 — Fine-tuning QueryClassifier")
    print("=" * 62)

    classifier = QueryClassifier(model_name=cfg["pipeline"]["encoder_model"])
    classifier._load_encoder()
    classifier = classifier.to(device)

    dataset = QueryTypeDataset(qas, classifier._tokenizer)
    if len(dataset) == 0:
        print("  No labelled samples found — skipping classifier training.")
        return classifier

    # pin_memory + num_workers overlap CPU data prep with GPU compute
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
    )
    optimizer = optim.AdamW(
        list(classifier._encoder.parameters()) + list(classifier.classifier.parameters()),
        lr=lr, weight_decay=1e-2,
    )
    criterion = nn.CrossEntropyLoss()

    # Mixed-precision scaler — fp16 on CUDA roughly doubles BERT throughput
    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        classifier.train()
        total_loss, correct, total = 0.0, 0, 0

        for batch in tqdm(loader, desc=f"  Epoch {epoch}/{epochs}", leave=False):
            input_ids      = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels         = batch["label"].to(device, non_blocking=True)

            label_probs    = batch["label_probs"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = classifier._encoder(input_ids=input_ids, attention_mask=attention_mask)
                cls_emb = outputs.last_hidden_state[:, 0, :]
                logits  = classifier.classifier(cls_emb)
                # Pass soft labels natively to CrossEntropyLoss
                loss    = criterion(logits, label_probs)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            correct    += (logits.argmax(dim=-1) == labels).sum().item()
            total      += labels.size(0)

        avg_loss = total_loss / len(loader)
        acc      = correct / total
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}  acc={acc:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            classifier.save(checkpoint_dir)
            print(f"  ✓ Checkpoint saved (loss improved)")

    return classifier


# ═══════════════════════════════════════════════════════════════════════════════
# Stage 2 — AdaptiveFusion training (ListNet ranking loss)
# ═══════════════════════════════════════════════════════════════════════════════

def build_or_load_indexes(documents, doc_ids, cfg, cache_dir):
    import os
    os.makedirs(cache_dir, exist_ok=True)

    c_cfg = cfg.get("compute", {})
    bm25  = BM25Retriever()
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )
    graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])

    bp = f"{cache_dir}/bm25.pkl"
    dp = f"{cache_dir}/dense.faiss"
    gp = f"{cache_dir}/graph.pkl"

    # Each index is checked and built independently — stopping mid-run only
    # requires rebuilding whichever indexes weren't saved yet.
    if os.path.exists(bp):
        print("  Loading cached BM25..."); bm25.load(bp)
    else:
        print("  Building BM25..."); bm25.index(documents, doc_ids); bm25.save(bp)

    if os.path.exists(dp):
        print("  Loading cached Dense..."); dense.load(f"{cache_dir}/dense")
    else:
        print("  Building Dense..."); dense.index(documents, doc_ids); dense.save(f"{cache_dir}/dense")

    if os.path.exists(gp):
        print("  Loading cached Graph..."); graph.load(gp)
    else:
        print("  Building Graph...")
        dense._load_model()
        emb = dense._encode(documents)
        graph.build_from_similarity(doc_ids, documents, np.array(emb),
                                    threshold=cfg["retrieval"]["graph_similarity_threshold"])
        graph.save(gp)

    return bm25, dense, graph


def retrieve_scores(bm25, dense, graph, query, top_k):
    bm25_res  = bm25.retrieve(query, top_k=top_k)
    dense_res = dense.retrieve(query, top_k=top_k)
    seeds     = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
    graph_res = graph.retrieve(seeds, top_k=top_k)
    return (
        {r.doc_id: r.score for r in bm25_res},
        {r.doc_id: r.score for r in dense_res},
        {r.doc_id: r.score for r in graph_res},
    )


def listnet_loss(scores: torch.Tensor, relevance: torch.Tensor) -> torch.Tensor:
    """ListNet top-1 loss: KL divergence between predicted and target distributions."""
    pred_probs = torch.softmax(scores, dim=0)
    tgt_probs  = torch.softmax(relevance.float(), dim=0)
    return -torch.sum(tgt_probs * torch.log(pred_probs + 1e-9))


def train_fusion(qas, bm25, dense, graph, classifier, cfg, epochs, lr,
                 checkpoint_path, top_k, recall_k, device, train_batch_size=64):
    print("\n" + "=" * 62)
    print("Stage 2 — Training AdaptiveFusion (ListNet ranking loss)")
    print("=" * 62)

    fusion    = AdaptiveFusion().to(device)
    optimizer = optim.Adam(fusion.parameters(), lr=lr)

    # ── Step 1: Batch-encode ALL queries through the dense model (GPU) ───
    # Replaces per-query encoding inside the epoch loop.
    all_queries = [qa["query"] for qa in qas]
    print(f"\n  [1/3] Batch-encoding {len(all_queries):,} queries on {device}...")
    dense._load_model()
    q_embs = dense._model.encode(
        all_queries,
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    q_embs = np.array(q_embs, dtype=np.float32)

    # Batch FAISS search — one matrix op for all queries at once
    dense_scores_batch, dense_indices_batch = dense._index.search(q_embs, top_k)
    del q_embs  # free RAM

    # ── Step 2: Compute type probs for all queries ────────────────────────
    print(f"\n  [2/3] Computing type probabilities...")
    if classifier is not None:
        type_probs_list = []
        for q in tqdm(all_queries, desc="  Classifying", leave=False):
            with torch.no_grad():
                type_probs_list.append(classifier.classify(q))
    else:
        type_probs_list = [QueryClassifier.heuristic_classify(q) for q in all_queries]

    # ── Step 3: Cache BM25 + Graph scores (retrieval done ONCE) ──────────
    print(f"\n  [3/3] Caching BM25 + Graph scores for all queries...")

    def _norm_to_tensor(d, all_ids):
        vals = torch.tensor([d.get(i, 0.0) for i in all_ids], dtype=torch.float32)
        mn, mx = vals.min(), vals.max()
        if (mx - mn).item() < 1e-9:
            return torch.zeros(len(all_ids), dtype=torch.float32)
        return (vals - mn) / (mx - mn)

    # Parallelize BM25 + Graph retrieval across all queries using threads.
    # BM25 and graph neighbor lookup are both read-only and GIL-releasing enough
    # for thread-level concurrency to help on multi-core machines.
    import concurrent.futures

    def _retrieve_one(args):
        idx, qa = args
        query        = qa["query"]
        relevant_set = set(qa["relevant_ids"])
        type_probs   = type_probs_list[idx]

        bm25_res = bm25.retrieve(query, top_k=top_k)
        bm25_s   = {r.doc_id: r.score for r in bm25_res}

        dense_s = {
            dense._doc_ids[i]: float(dense_scores_batch[idx][rank])
            for rank, i in enumerate(dense_indices_batch[idx])
            if i < len(dense._corpus)
        }

        # fast=True: 2-hop neighbor aggregation instead of full PageRank (~1000x faster)
        seeds   = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
        graph_s = {r.doc_id: r.score for r in graph.retrieve(seeds, top_k=top_k, fast=True)}

        all_ids = list(set(bm25_s) | set(dense_s) | set(graph_s))
        if not all_ids:
            return None

        relevance = torch.tensor(
            [1.0 if i in relevant_set else 0.0 for i in all_ids],
            dtype=torch.float32,
        )
        if relevance.sum() == 0:
            return None

        score_matrix = torch.stack([
            _norm_to_tensor(bm25_s,  all_ids),
            _norm_to_tensor(dense_s, all_ids),
            _norm_to_tensor(graph_s, all_ids),
        ])
        probs_tensor = torch.tensor(
            [type_probs["lexical"], type_probs["semantic"], type_probs["multi_hop"]],
            dtype=torch.float32,
        )
        return {"probs": probs_tensor, "scores": score_matrix, "relevance": relevance}

    n_workers = min(8, (len(qas) + 999) // 1000 + 1)  # scale workers with dataset size
    cached_samples = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = list(tqdm(
            pool.map(_retrieve_one, enumerate(qas)),
            total=len(qas),
            desc="  Caching",
            leave=False,
        ))
    cached_samples = [r for r in futures if r is not None]

    n_cached        = len(cached_samples)
    n_skipped_total = len(qas) - n_cached
    print(f"  Cached {n_cached:,} samples ({n_skipped_total:,} skipped — no results or no relevant docs)\n")

    # ── Step 4: Training with gradient accumulation (GPU-friendly) ────────
    # Accumulate gradients over train_batch_size samples before each update
    # so the GPU processes multiple samples per kernel launch.
    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        fusion.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for i, sample in enumerate(tqdm(cached_samples, desc=f"  Epoch {epoch}/{epochs}", leave=False)):
            probs     = sample["probs"].unsqueeze(0).to(device)  # [1, 3]
            scores    = sample["scores"].to(device)              # [3, N]
            relevance = sample["relevance"].to(device)           # [N]

            weights      = fusion(probs).squeeze(0)              # [3]
            fused_scores = weights @ scores                      # [N]  (pure matmul)

            loss = listnet_loss(fused_scores, relevance) / train_batch_size
            loss.backward()
            total_loss += loss.item() * train_batch_size

            if (i + 1) % train_batch_size == 0:
                torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        # Flush remaining partial batch
        if len(cached_samples) % train_batch_size != 0:
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = total_loss / max(n_cached, 1)
        print(f"  Epoch {epoch}: loss={avg_loss:.4f}  trained={n_cached}  skipped={n_skipped_total}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            fusion.save(checkpoint_path)
            print(f"  ✓ Checkpoint saved (loss improved)")

    return fusion


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Train QATRF components")
    parser.add_argument("--dataset",         type=str, default="mini", help="Path or generic name")
    parser.add_argument("--max-samples",     type=int, default=None)
    parser.add_argument("--config",          default="configs/default.yaml")
    parser.add_argument("--cache-dir",       default=None)
    parser.add_argument("--checkpoint-dir",  default="checkpoints")
    parser.add_argument("--epochs-cls",      type=int, default=3,
                        help="Epochs for classifier fine-tuning (default: 3)")
    parser.add_argument("--epochs-fusion",   type=int, default=5,
                        help="Epochs for AdaptiveFusion training (default: 5)")
    parser.add_argument("--batch-size",      type=int, default=64)
    parser.add_argument("--lr-cls",          type=float, default=2e-5)
    parser.add_argument("--lr-fusion",       type=float, default=1e-3)
    parser.add_argument("--train-batch-size", type=int, default=64,
                        help="Gradient accumulation batch size for fusion training (default: 64)")
    parser.add_argument("--skip-cls",        action="store_true",
                        help="Skip classifier training, use heuristic instead")
    parser.add_argument("--skip-fusion",     action="store_true",
                        help="Skip AdaptiveFusion training")
    args = parser.parse_args()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg       = load_config(args.config)
    top_k     = cfg["pipeline"]["top_k"]
    recall_k  = cfg["evaluation"]["recall_k"]
    cache_dir = args.cache_dir or f"cache/{args.dataset}"
    ckpt_dir  = Path(args.checkpoint_dir)

    print("=" * 62)
    print("  QATRF — Training")
    print(f"  Device  : {device}")
    print(f"  Dataset : {args.dataset}")
    print(f"  Epochs  : cls={args.epochs_cls}  fusion={args.epochs_fusion}")
    print("=" * 62)

    # Load data
    print("\n[1] Loading dataset...")
    dataset_path = DATA_FILES.get(args.dataset, args.dataset)
    documents, doc_ids, qas = load_dataset(dataset_path, args.max_samples)
    print(f"    {len(documents):,} docs | {len(qas):,} queries")

    # Stage 1 — Classifier
    trained_classifier = None
    if not args.skip_cls:
        trained_classifier = train_classifier(
            qas, cfg,
            epochs=args.epochs_cls,
            batch_size=args.batch_size,
            lr=args.lr_cls,
            checkpoint_dir=str(ckpt_dir / "classifier"),
            device=device,
        )
    else:
        print("\nStage 1 skipped — using heuristic classifier for fusion training.")

    # Stage 2 — AdaptiveFusion (needs retrieval indexes)
    if not args.skip_fusion:
        if len(documents) == 0:
            print("\n[2] Stage 2 (Fusion) cannot run because this dataset has no unified corpus. Skipping.")
        else:
            print("\n[2] Building / loading retrieval indexes for fusion training...")
            bm25, dense, graph = build_or_load_indexes(documents, doc_ids, cfg, cache_dir)
    
            train_fusion(
                qas, bm25, dense, graph,
                classifier=trained_classifier,
                cfg=cfg,
                epochs=args.epochs_fusion,
                lr=args.lr_fusion,
                checkpoint_path=str(ckpt_dir / "adaptive_fusion.pt"),
                top_k=top_k,
                recall_k=recall_k,
                device=device,
                train_batch_size=args.train_batch_size,
            )
    else:
        print("\nStage 2 skipped.")

    print("\n" + "=" * 62)
    print("  Training complete. Checkpoints saved to:")
    if not args.skip_cls:
        print(f"    {ckpt_dir / 'classifier'}/")
    if not args.skip_fusion:
        print(f"    {ckpt_dir / 'adaptive_fusion.pt'}")
    print()
    print("  To use trained models in experiments, load them with:")
    print("    classifier.load('checkpoints/classifier')")
    print("    fusion.load('checkpoints/adaptive_fusion.pt')")
    print("=" * 62)


if __name__ == "__main__":
    main()
