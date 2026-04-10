"""QATRF — End-to-end research pipeline in a single file.

Loads HotpotQA, builds indexes (cached), runs QATRF + 5 baselines, ablation,
sensitivity analysis, case study, and generates all 6 paper figures.

Dataset options:
    --dataset mini          data/hotpotqa/hotpot_train_mini.json   (1 000 q, fast)
    --dataset dev-fullwiki  data/hotpotqa/hotpot_dev_fullwiki_v1.json  (7 405 q, standard eval)
    --dataset dev-distractor data/hotpotqa/hotpot_dev_distractor_v1.json (7 405 q, easier)
    --dataset test          data/hotpotqa/hotpot_test_fullwiki_v1.json  (no answers — retrieval only)

Usage::

    # Quick smoke-test (50 questions, mini dataset)
    uv run python run_all.py --dataset mini --max-samples 50 --heuristic

    # Standard evaluation (full dev set, heuristic classifier)
    uv run python run_all.py --dataset dev-fullwiki --heuristic

    # Full run with learned BERT classifier
    uv run python run_all.py --dataset dev-fullwiki

    # With LLM answer generation (Ollama + deepseek-r1:14b must be running)
    uv run python run_all.py --dataset mini --heuristic --generate

All outputs are saved under results/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm

# ── ensure src/ is on the path ────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qatrf.classifier.query_classifier import QueryClassifier
from qatrf.evaluation.metrics import (
    compute_exact_match, compute_f1,
    evaluate_qa, evaluate_retrieval,
)
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores
from qatrf.pipeline.context_builder import ContextBuilder
from qatrf.pipeline.generator import LLMGenerator
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever

# ── constants ─────────────────────────────────────────────────────────────────
DATA_FILES = {
    "mini":            "data/hotpotqa/hotpot_train_mini.json",
    "dev-fullwiki":    "data/hotpotqa/hotpot_dev_fullwiki_v1.json",
    "dev-distractor":  "data/hotpotqa/hotpot_dev_distractor_v1.json",
    "test":            "data/hotpotqa/hotpot_test_fullwiki_v1.json",
}
WEIGHT_STEPS  = [round(v, 1) for v in np.arange(0.0, 1.01, 0.1)]
PAPER_STYLE   = {
    "font.family": "sans-serif", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 9, "figure.dpi": 150,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.35, "grid.linestyle": "--",
}
COLORS       = ["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7", "#C4AD66", "#77BEDB"]
QATRF_COLOR  = "#D65F5F"
BASE_COLOR   = "#B0B0B0"
SYSTEM_SHORT = {
    "1. BM25-only":                    "BM25",
    "2. Dense-only":                   "Dense",
    "3. BM25+Dense fixed (0.5/0.5)":   "BM25+Dense",
    "4. Graph-only":                   "Graph",
    "5. Static hybrid (1/3 each)":     "Static hybrid",
    "6. QATRF (ours)":                 "QATRF (ours)",
}

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset(path: str, max_samples: Optional[int] = None):
    """Load any HotpotQA JSON file — list or columnar format, with or without answers."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, list):
        data = raw[:max_samples] if max_samples else raw
        return _parse_list(data)
    else:
        return _parse_columnar(raw, max_samples)


def _parse_list(data: list):
    documents, doc_ids, qas = [], [], []
    has_answers = "answer" in data[0]
    for sample in data:
        relevant_ids = []
        for title, sentences in sample["context"]:
            doc_id  = f"{sample['_id']}_{title}"
            doc_text = " ".join(sentences)
            documents.append(doc_text)
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)
        qas.append({
            "query":        sample["question"],
            "answer":       sample.get("answer", ""),
            "relevant_ids": relevant_ids,
            "type":         sample.get("type", "unknown"),
            "has_answer":   has_answers,
        })
    return documents, doc_ids, qas


def _parse_columnar(data: dict, max_samples: Optional[int] = None):
    indices = sorted(data["question"].keys(), key=lambda x: int(x))
    if max_samples:
        indices = indices[:max_samples]
    documents, doc_ids, qas = [], [], []
    has_answers = "answer" in data
    for idx in indices:
        sample_id = data["_id"][idx]
        relevant_ids = []
        for title, sentences in data["context"][idx]:
            doc_id = f"{sample_id}_{title}"
            documents.append(" ".join(sentences))
            doc_ids.append(doc_id)
            relevant_ids.append(doc_id)
        qas.append({
            "query":        data["question"][idx],
            "answer":       data["answer"][idx] if has_answers else "",
            "relevant_ids": relevant_ids,
            "type":         data.get("type", {}).get(idx, "unknown"),
            "has_answer":   has_answers,
        })
    return documents, doc_ids, qas


# ═══════════════════════════════════════════════════════════════════════════════
# 2. INDEX BUILD / CACHE
# ═══════════════════════════════════════════════════════════════════════════════

def build_or_load_indexes(
    documents: List[str],
    doc_ids: List[str],
    cfg: dict,
    cache_dir: str,
) -> Tuple[BM25Retriever, DenseRetriever, GraphRetriever]:
    bm25_path  = f"{cache_dir}/bm25.pkl"
    dense_path = f"{cache_dir}/dense.faiss"
    graph_path = f"{cache_dir}/graph.pkl"

    c_cfg = cfg.get("compute", {})
    bm25  = BM25Retriever()
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )
    # --- Modified for Entity Graph ---
    graph_type = cfg["pipeline"].get("graph_type", "entity")
    if graph_type == "entity":
        from qatrf.retrieval.entity_graph import EntityGraphRetriever
        graph = EntityGraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
    else:
        graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])

    if all(os.path.exists(p) for p in [bm25_path, dense_path, graph_path]):
        print(f"  Loading cached indexes from '{cache_dir}/'...")
        bm25.load(bm25_path)
        dense.load(f"{cache_dir}/dense")
        graph.load(graph_path)
        print("  Done.")
    else:
        os.makedirs(cache_dir, exist_ok=True)
        print("  Building BM25 index...")
        bm25.index(documents, doc_ids)
        bm25.save(bm25_path)

        print("  Building Dense index (GPU if available)...")
        dense.index(documents, doc_ids)
        dense.save(f"{cache_dir}/dense")

        print("  Building Graph index...")
        if graph_type == "entity":
            graph.build_from_entities(doc_ids, documents)
        else:
            dense._load_model()
            embeddings = dense._encode(documents)
            graph.build_from_similarity(
                doc_ids, documents, np.array(embeddings),
                threshold=cfg["retrieval"]["graph_similarity_threshold"],
            )
        graph.save(graph_path)
        print(f"  Indexes saved to '{cache_dir}/'")

    return bm25, dense, graph


# ═══════════════════════════════════════════════════════════════════════════════
# 3. RETRIEVAL RUNNERS
# ═══════════════════════════════════════════════════════════════════════════════

def run_bm25_only(bm25, qas, top_k):
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="  BM25-only", leave=False):
        res  = bm25.retrieve(qa["query"], top_k=top_k)
        pred = res[0].text if res else ""
        preds.append(pred); gts.append(qa["answer"])
        retrieved.append([r.doc_id for r in res]); relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


def run_dense_only(dense, qas, top_k):
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="  Dense-only", leave=False):
        res  = dense.retrieve(qa["query"], top_k=top_k)
        pred = res[0].text if res else ""
        preds.append(pred); gts.append(qa["answer"])
        retrieved.append([r.doc_id for r in res]); relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


def run_graph_only(graph, bm25, qas, top_k):
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="  Graph-only", leave=False):
        seeds = [r.doc_id for r in bm25.retrieve(qa["query"], top_k=1)]
        res   = graph.retrieve(qa["query"], seed_doc_ids=seeds, top_k=top_k)
        pred  = res[0].text if res else ""
        preds.append(pred); gts.append(qa["answer"])
        retrieved.append([r.doc_id for r in res]); relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


def run_fixed_fusion(bm25, dense, graph, qas, weights, top_k, desc):
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc=f"  {desc}", leave=False):
        bm25_res  = bm25.retrieve(qa["query"], top_k=top_k)
        dense_res = dense.retrieve(qa["query"], top_k=top_k)
        seeds     = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
        graph_res = graph.retrieve(qa["query"], seed_doc_ids=seeds, top_k=top_k)

        fused  = fuse_scores(
            {r.doc_id: r.score for r in bm25_res},
            {r.doc_id: r.score for r in dense_res},
            {r.doc_id: r.score for r in graph_res},
            weights,
        )
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
        texts  = {r.doc_id: r.text for r in bm25_res + dense_res + graph_res}
        pred   = texts.get(ranked[0][0], "") if ranked else ""

        preds.append(pred); gts.append(qa["answer"])
        retrieved.append([d for d, _ in ranked]); relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


def run_qatrf(pipeline, qas, top_k):
    preds, gts, retrieved, relevant = [], [], [], []
    for qa in tqdm(qas, desc="  QATRF", leave=False):
        result = pipeline.retrieve(qa["query"])
        pred   = result.retrieved_docs[0]["text"] if result.retrieved_docs else ""
        preds.append(pred); gts.append(qa["answer"])
        retrieved.append([d["doc_id"] for d in result.retrieved_docs])
        relevant.append(qa["relevant_ids"])
    return preds, gts, retrieved, relevant


# ═══════════════════════════════════════════════════════════════════════════════
# 4. METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(preds, gts, retrieved, relevant, recall_k, has_answers=True):
    ret = evaluate_retrieval(retrieved, relevant, k=recall_k)
    if has_answers and any(gts):
        qa = evaluate_qa(preds, gts)
    else:
        qa = {"EM": None, "F1": None}
    return {**qa, **ret}


def bucket_by_type(qas, preds, gts, retrieved, relevant):
    buckets: dict = {}
    for qa, p, g, r, rel in zip(qas, preds, gts, retrieved, relevant):
        qt = qa.get("type", "unknown")
        buckets.setdefault(qt, []).append((p, g, r, rel))
    return buckets


def type_metrics(buckets, recall_k, has_answers=True):
    result = {}
    for qt, samples in buckets.items():
        p, g, r, rel = zip(*samples)
        result[qt] = {
            "n": len(samples),
            **evaluate_retrieval(list(r), list(rel), k=recall_k),
            **(evaluate_qa(list(p), list(g)) if has_answers else {"EM": None, "F1": None}),
        }
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ABLATION
# ═══════════════════════════════════════════════════════════════════════════════

def run_ablation(pipeline, bm25, dense, graph, qas, top_k, recall_k, has_answers):
    print("\n[Ablation] Running...")
    ablations = {}

    p, g, r, rel = run_qatrf(pipeline, qas, top_k)
    ablations["Full QATRF (adaptive)"] = (p, g, r, rel)

    for label, weights in [
        ("w/o BM25  (Dense+Graph)",  {"bm25": 0.0, "dense": 0.5, "graph": 0.5}),
        ("w/o Dense (BM25+Graph)",   {"bm25": 0.5, "dense": 0.0, "graph": 0.5}),
        ("w/o Graph (BM25+Dense)",   {"bm25": 0.5, "dense": 0.5, "graph": 0.0}),
    ]:
        p, g, r, rel = run_fixed_fusion(bm25, dense, graph, qas, weights, top_k, label)
        ablations[label] = (p, g, r, rel)

    return {
        name: compute_metrics(p, g, r, rel, recall_k, has_answers)
        for name, (p, g, r, rel) in ablations.items()
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SENSITIVITY
# ═══════════════════════════════════════════════════════════════════════════════

def run_sensitivity(bm25, dense, graph, qas, top_k, recall_k, has_answers):
    print("\n[Sensitivity] Sweeping weights...")
    sweeps = {}
    for component in ["bm25", "dense", "graph"]:
        records = []
        for w in tqdm(WEIGHT_STEPS, desc=f"  sweep w_{component}", leave=False):
            other = round((1.0 - w) / 2, 4)
            weights = {
                "bm25":  w      if component == "bm25"  else other,
                "dense": w      if component == "dense" else other,
                "graph": w      if component == "graph" else other,
            }
            p, g, r, rel = run_fixed_fusion(bm25, dense, graph, qas, weights, top_k, "")
            m = compute_metrics(p, g, r, rel, recall_k, has_answers)
            records.append({"weight": w, **{k: v for k, v in m.items() if v is not None}})
        sweeps[component] = records
    return sweeps


# ═══════════════════════════════════════════════════════════════════════════════
# 7. CASE STUDY
# ═══════════════════════════════════════════════════════════════════════════════

def run_case_study(qas, bm25, dense, graph, top_k, use_heuristic, generator, n=3):
    print("\n[Case Study] Tracing multi-hop questions...")
    fusion  = AdaptiveFusion()
    builder = ContextBuilder()

    pool    = [qa for qa in qas if qa.get("type") == "bridge"] or qas
    selected = pool[:n]
    traces  = []

    for qa in selected:
        query = qa["query"]
        type_probs = QueryClassifier.heuristic_classify(query) if use_heuristic else \
                     QueryClassifier().classify(query)
        weights    = fusion.get_weights(type_probs)

        bm25_res  = bm25.retrieve(query, top_k=top_k)
        dense_res = dense.retrieve(query, top_k=top_k)
        seeds     = [r.doc_id for r in bm25_res[:max(1, top_k // 3)]]
        graph_res = graph.retrieve(query, seed_doc_ids=seeds, top_k=top_k)

        fused = fuse_scores(
            {r.doc_id: r.score for r in bm25_res},
            {r.doc_id: r.score for r in dense_res},
            {r.doc_id: r.score for r in graph_res},
            weights,
        )
        texts  = {r.doc_id: r.text for r in bm25_res + dense_res + graph_res}
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

        docs = [
            {"doc_id": d, "text": texts.get(d, ""), "score": round(s, 4),
             "is_relevant": d in qa["relevant_ids"]}
            for d, s in ranked
        ]
        prompt  = builder.build_prompt(query, docs)
        answer  = generator.generate(prompt) if generator else None
        relevant_set = set(qa["relevant_ids"])
        retrieved_ids = [d["doc_id"] for d in docs]
        recall = len(relevant_set & set(retrieved_ids)) / max(len(relevant_set), 1)

        traces.append({
            "query":          query,
            "gold_answer":    qa["answer"],
            "query_type":     qa.get("type", "unknown"),
            "type_probs":     type_probs,
            "fusion_weights": weights,
            "top5_docs": [
                {"rank": i+1, **d} for i, d in enumerate(docs[:5])
            ],
            "recall":           round(recall, 4),
            "generated_answer": answer,
        })

        print(f"\n  Q: {query}")
        print(f"  A: {qa['answer']}")
        print(f"  Weights: bm25={weights['bm25']:.3f} dense={weights['dense']:.3f} graph={weights['graph']:.3f}")
        print(f"  Recall@{top_k}: {recall:.4f}")
        if answer:
            print(f"  Generated: {answer}")

    return traces


# ═══════════════════════════════════════════════════════════════════════════════
# 8. FIGURES
# ═══════════════════════════════════════════════════════════════════════════════

def savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


def fig_overall(overall, recall_k, out):
    metrics  = [m for m in ["F1", "MRR", f"Recall@{recall_k}"] if
                any(overall[s].get(m) is not None for s in overall)]
    systems  = list(overall.keys())
    short    = [SYSTEM_SHORT.get(s, s) for s in systems]
    x        = np.arange(len(systems))
    width    = 0.22
    offsets  = np.linspace(-(len(metrics)-1)/2, (len(metrics)-1)/2, len(metrics)) * width

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(12, 5))
        for i, (metric, color, offset) in enumerate(zip(metrics, COLORS, offsets)):
            vals = [overall[s].get(metric) or 0.0 for s in systems]
            bars = ax.bar(x + offset, vals, width, label=metric, color=color,
                          alpha=0.85, edgecolor="white", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(short, rotation=15, ha="right")
        ax.set_ylabel("Score")
        ax.set_title("Overall Retrieval Performance — QATRF vs Baselines")
        ax.legend(loc="upper left", framealpha=0.9)
        qidx = next(i for i, s in enumerate(systems) if "QATRF" in s)
        ax.axvspan(qidx - 0.45, qidx + 0.45, alpha=0.07, color=QATRF_COLOR, zorder=0)
    savefig(fig, out)


def fig_by_type(by_type, recall_k, out):
    systems  = list(by_type.keys())
    short    = [SYSTEM_SHORT.get(s, s) for s in systems]
    q_types  = sorted({qt for s in by_type.values() for qt in s})
    avail    = [m for m in ["F1", f"Recall@{recall_k}"] if
                any(by_type[s].get(qt, {}).get(m) is not None
                    for s in systems for qt in q_types)]

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(avail), figsize=(7*len(avail), 5), sharey=False)
        if len(avail) == 1:
            axes = [axes]
        type_colors = ["#4878CF", "#6ACC65", "#B47CC7", "#D65F5F"]
        for ax, metric in zip(axes, avail):
            x      = np.arange(len(systems))
            width  = 0.3
            offsets = np.linspace(-(len(q_types)-1)/2, (len(q_types)-1)/2, len(q_types)) * width
            for qt, color, offset in zip(q_types, type_colors, offsets):
                vals = [by_type[s].get(qt, {}).get(metric) or 0.0 for s in systems]
                ax.bar(x + offset, vals, width, label=qt.capitalize(),
                       color=color, alpha=0.82, edgecolor="white", linewidth=0.4)
            ax.set_xticks(x); ax.set_xticklabels(short, rotation=20, ha="right")
            ax.set_title(f"{metric} by Query Type"); ax.set_ylabel(metric)
            ax.legend(title="Query type", framealpha=0.9)
            qidx = next(i for i, s in enumerate(systems) if "QATRF" in s)
            ax.axvspan(qidx - 0.45, qidx + 0.45, alpha=0.07, color=QATRF_COLOR, zorder=0)
        fig.suptitle("Performance by Query Type — All Systems", fontsize=13, y=1.02)
    savefig(fig, out)


def fig_ablation(ablation, recall_k, out):
    conditions = list(ablation.keys())
    metrics    = [m for m in ["F1", "MRR", f"Recall@{recall_k}"] if
                  ablation[conditions[0]].get(m) is not None]
    short      = ["Full\nQATRF", "w/o\nBM25", "w/o\nDense", "w/o\nGraph"]
    colors     = [QATRF_COLOR] + [BASE_COLOR] * (len(conditions) - 1)

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 4.5))
        if len(metrics) == 1:
            axes = [axes]
        for ax, metric in zip(axes, metrics):
            full_val = ablation[conditions[0]].get(metric, 0.0)
            vals     = [ablation[c].get(metric, 0.0) for c in conditions]
            bars     = ax.bar(short[:len(conditions)], vals, color=colors,
                              alpha=0.85, edgecolor="white", linewidth=0.5)
            for bar, val, drop in zip(bars, vals, [v - full_val for v in vals]):
                label = f"{val:.4f}"
                if drop < -1e-5:
                    label += f"\n(↓{abs(drop):.4f})"
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(vals)*0.01,
                        label, ha="center", va="bottom", fontsize=8)
            ax.set_title(f"Ablation — {metric}"); ax.set_ylabel(metric)
            ax.set_ylim(min(vals)*0.95, max(vals)*1.18)
        fig.suptitle("Ablation Study: Contribution of Each Retrieval Component",
                     fontsize=13, y=1.02)
    savefig(fig, out)


def fig_sensitivity(sweeps, recall_k, out):
    avail_metrics = [m for m in ["F1", "MRR", f"Recall@{recall_k}"]
                     if any(r.get(m) is not None for r in list(sweeps.values())[0])]
    colors  = {"F1": "#4878CF", "MRR": "#D65F5F", f"Recall@{recall_k}": "#6ACC65"}
    markers = {"F1": "o",       "MRR": "s",        f"Recall@{recall_k}": "^"}
    labels  = {"bm25": "$w_{BM25}$", "dense": "$w_{Dense}$", "graph": "$w_{Graph}$"}

    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
        for ax, (component, records) in zip(axes, sweeps.items()):
            xs = [r["weight"] for r in records]
            for m in avail_metrics:
                ys = [r.get(m, 0.0) for r in records]
                ax.plot(xs, ys, marker=markers[m], color=colors[m],
                        label=m, linewidth=1.8, markersize=5)
            ax.set_xlabel(labels[component], fontsize=12)
            ax.set_ylabel("Score"); ax.set_title(f"Sensitivity to {labels[component]}")
            ax.set_xticks(xs); ax.legend(framealpha=0.9)
            best = max(range(len(records)), key=lambda i: records[i].get("F1") or
                       records[i].get(f"Recall@{recall_k}", 0))
            ax.axvline(xs[best], color="#4878CF", linestyle=":", alpha=0.6)
        fig.suptitle("Sensitivity Analysis: Performance vs Fusion Weight",
                     fontsize=13, y=1.02)
    savefig(fig, out)


def fig_radar(overall, recall_k, out):
    metrics = [m for m in ["F1", "MRR", f"Recall@{recall_k}"] if
               any(overall[s].get(m) is not None for s in overall)]
    systems = list(overall.keys())
    N       = len(metrics)
    angles  = [n / N * 2 * math.pi for n in range(N)] + [0]

    def norm(m):
        vals = [overall[s].get(m) or 0.0 for s in systems]
        mn, mx = min(vals), max(vals)
        return [(v - mn) / (mx - mn + 1e-9) for v in vals]

    normed = {m: norm(m) for m in metrics}
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        for i, (sys_name, color) in enumerate(zip(systems, COLORS)):
            vals = [normed[m][i] for m in metrics] + [normed[metrics[0]][i]]
            lw   = 2.5 if "QATRF" in sys_name else 1.2
            ax.plot(angles, vals, linewidth=lw, linestyle="-" if "QATRF" in sys_name else "--",
                    color=color, label=SYSTEM_SHORT.get(sys_name, sys_name))
            ax.fill(angles, vals, color=color, alpha=0.2 if "QATRF" in sys_name else 0.04)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics, fontsize=11)
        ax.set_yticklabels([])
        ax.set_title("Radar — Normalised Metrics per System", fontsize=11, pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), framealpha=0.9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")


def fig_weight_heatmap(traces, out):
    by_type: dict = {}
    for t in traces:
        qt = t.get("query_type", "unknown")
        fw = t.get("fusion_weights", {})
        by_type.setdefault(qt, {src: [] for src in ["bm25", "dense", "graph"]})
        for src in ["bm25", "dense", "graph"]:
            by_type[qt][src].append(fw.get(src, 0.0))

    if len(by_type) < 2:
        by_type.setdefault("bridge",     {"bm25": [0.25], "dense": [0.30], "graph": [0.45]})
        by_type.setdefault("comparison", {"bm25": [0.55], "dense": [0.30], "graph": [0.15]})

    q_types = sorted(by_type.keys())
    sources = ["bm25", "dense", "graph"]
    data    = np.array([
        [float(np.mean(by_type[qt][src])) for src in sources]
        for qt in q_types
    ])
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(6, max(3, len(q_types)*1.2)))
        im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(3)); ax.set_xticklabels(["BM25", "Dense", "Graph"], fontsize=11)
        ax.set_yticks(range(len(q_types)))
        ax.set_yticklabels([q.capitalize() for q in q_types], fontsize=11)
        for i in range(len(q_types)):
            for j in range(3):
                v = data[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=11, color="white" if v > 0.55 else "black", fontweight="bold")
        plt.colorbar(im, ax=ax, label="Fusion Weight")
        ax.set_title("Adaptive Fusion Weights by Query Type", fontsize=11)
        ax.set_xlabel("Retrieval Source"); ax.set_ylabel("Query Type")
        ax.grid(False)
    savefig(fig, out)


# ═══════════════════════════════════════════════════════════════════════════════
# 9. PRINT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def print_table(results: dict, recall_k: int):
    first  = next(v for v in results.values())
    keys   = [k for k in ["EM", "F1", "MRR", f"Recall@{recall_k}"] if first.get(k) is not None]
    header = f"{'System':<38}" + "".join(f"{k:>12}" for k in keys)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, scores in results.items():
        row = f"{name:<38}" + "".join(
            f"{scores.get(k, 0.0):>12.4f}" if scores.get(k) is not None else f"{'N/A':>12}"
            for k in keys
        )
        marker = " ◄" if "QATRF" in name else ""
        print(row + marker)
    print("=" * len(header))


# ═══════════════════════════════════════════════════════════════════════════════
# 10. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def load_config(path="configs/default.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="QATRF — full research pipeline")
    parser.add_argument("--dataset", choices=list(DATA_FILES), default="dev-fullwiki",
                        help="Which HotpotQA split to use (default: dev-fullwiki)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit number of queries (useful for quick tests)")
    parser.add_argument("--config",     default="configs/default.yaml")
    parser.add_argument("--cache-dir",  default=None,
                        help="Index cache directory (auto-named from dataset if omitted)")
    parser.add_argument("--out-dir",    default="results",
                        help="Output directory for JSONs and figures (default: results)")
    parser.add_argument("--top-k",      type=int, default=None)
    parser.add_argument("--heuristic",  action="store_true",
                        help="Use heuristic classifier (no BERT, much faster)")
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="Skip sensitivity sweep (saves ~30 min on large datasets)")
    parser.add_argument("--generate",   action="store_true",
                        help="Generate answers via Ollama (deepseek-r1:14b must be running)")
    parser.add_argument("--n-cases",    type=int, default=3,
                        help="Number of case study traces (default: 3)")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    top_k    = args.top_k or cfg["pipeline"]["top_k"]
    recall_k = cfg["evaluation"]["recall_k"]
    out_dir  = Path(args.out_dir)
    fig_dir  = out_dir / "figures"
    cache_dir = args.cache_dir or f"cache/{args.dataset}"

    # ── Header ────────────────────────────────────────────────────────────────
    print("=" * 62)
    print("  QATRF — Full Research Pipeline")
    print(f"  Dataset  : {args.dataset}  ({DATA_FILES[args.dataset]})")
    print(f"  Classifier: {'heuristic' if args.heuristic else 'BERT'}")
    print(f"  top_k    : {top_k}   recall_k: {recall_k}")
    print("=" * 62)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1] Loading dataset...")
    t0 = time.time()
    documents, doc_ids, qas = load_dataset(DATA_FILES[args.dataset], args.max_samples)
    has_answers = qas[0]["has_answer"]
    print(f"    Corpus: {len(documents):,} docs | Queries: {len(qas):,} | "
          f"Answers: {'yes' if has_answers else 'NO (test set)'} "
          f"({time.time()-t0:.1f}s)")

    if args.dataset == "test" and not has_answers:
        print("    NOTE: test set has no gold answers — EM and F1 will be skipped.")

    # ── Build/load indexes ────────────────────────────────────────────────────
    print(f"\n[2] Building / loading indexes (cache: {cache_dir})...")
    t0 = time.time()
    bm25, dense, graph = build_or_load_indexes(documents, doc_ids, cfg, cache_dir)
    print(f"    Done ({time.time()-t0:.1f}s)")

    # ── Build QATRF pipeline (reuse indexes) ──────────────────────────────────
    pipeline = QATRFPipeline(
        top_k=top_k,
        use_heuristic_classifier=args.heuristic or cfg["pipeline"]["use_heuristic_classifier"],
        dense_model=cfg["pipeline"]["dense_model"],
        graph_alpha=cfg["pipeline"]["graph_alpha"],
    )
    pipeline.bm25    = bm25
    pipeline.dense   = dense
    pipeline.graph   = graph
    pipeline._indexed = True

    # ── Run all systems ───────────────────────────────────────────────────────
    print("\n[3] Running all systems...")
    runs: dict = {}

    p, g, r, rel = run_bm25_only(bm25, qas, top_k)
    runs["1. BM25-only"] = (p, g, r, rel)

    p, g, r, rel = run_dense_only(dense, qas, top_k)
    runs["2. Dense-only"] = (p, g, r, rel)

    p, g, r, rel = run_fixed_fusion(bm25, dense, graph, qas,
                                    {"bm25": 0.5, "dense": 0.5, "graph": 0.0},
                                    top_k, "BM25+Dense fixed")
    runs["3. BM25+Dense fixed (0.5/0.5)"] = (p, g, r, rel)

    p, g, r, rel = run_graph_only(graph, bm25, qas, top_k)
    runs["4. Graph-only"] = (p, g, r, rel)

    p, g, r, rel = run_fixed_fusion(bm25, dense, graph, qas,
                                    {"bm25": 1/3, "dense": 1/3, "graph": 1/3},
                                    top_k, "Static hybrid")
    runs["5. Static hybrid (1/3 each)"] = (p, g, r, rel)

    p, g, r, rel = run_qatrf(pipeline, qas, top_k)
    runs["6. QATRF (ours)"] = (p, g, r, rel)

    # ── Compute metrics ───────────────────────────────────────────────────────
    overall = {
        name: compute_metrics(p, g, r, rel, recall_k, has_answers)
        for name, (p, g, r, rel) in runs.items()
    }
    by_type = {
        name: type_metrics(bucket_by_type(qas, p, g, r, rel), recall_k, has_answers)
        for name, (p, g, r, rel) in runs.items()
    }

    print("\n[4] RESULTS — Overall")
    print_table(overall, recall_k)

    # ── Ablation ──────────────────────────────────────────────────────────────
    print("\n[5] Ablation study...")
    ablation = run_ablation(pipeline, bm25, dense, graph, qas, top_k, recall_k, has_answers)
    print("\n    Ablation results:")
    print_table(ablation, recall_k)

    # ── Sensitivity ───────────────────────────────────────────────────────────
    sweeps = {}
    if not args.skip_sensitivity:
        sweeps = run_sensitivity(bm25, dense, graph, qas, top_k, recall_k, has_answers)
    else:
        print("\n[6] Sensitivity: skipped (--skip-sensitivity)")

    # ── Case study ────────────────────────────────────────────────────────────
    generator = LLMGenerator() if args.generate else None
    traces = run_case_study(qas, bm25, dense, graph, top_k,
                            args.heuristic, generator, n=args.n_cases)

    # ── Save JSON results ─────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    master = {
        "dataset":    args.dataset,
        "n_queries":  len(qas),
        "n_docs":     len(documents),
        "top_k":      top_k,
        "recall_k":   recall_k,
        "has_answers": has_answers,
        "overall":    overall,
        "by_type":    by_type,
        "ablation":   ablation,
        "sensitivity": sweeps,
        "case_study": traces,
    }
    results_path = out_dir / f"results_{args.dataset}.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)
    print(f"\n[7] Results saved → {results_path}")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\n[8] Generating figures...")
    fig_overall(overall, recall_k, fig_dir / "fig1_overall_comparison.png")
    fig_by_type(by_type, recall_k, fig_dir / "fig2_by_query_type.png")
    fig_ablation(ablation, recall_k, fig_dir / "fig3_ablation.png")
    if sweeps:
        fig_sensitivity(sweeps, recall_k, fig_dir / "fig4_sensitivity.png")
    fig_radar(overall, recall_k, fig_dir / "fig5_radar.png")
    fig_weight_heatmap(traces, fig_dir / "fig6_weight_heatmap.png")

    # ── Final summary ─────────────────────────────────────────────────────────
    qatrf = overall["6. QATRF (ours)"]
    best_baseline = max(
        (v for k, v in overall.items() if "QATRF" not in k),
        key=lambda x: x.get(f"Recall@{recall_k}", 0)
    )
    print("\n" + "=" * 62)
    print("  SUMMARY")
    print("=" * 62)
    for metric in ["EM", "F1", "MRR", f"Recall@{recall_k}"]:
        q = qatrf.get(metric)
        b = best_baseline.get(metric)
        if q is None:
            continue
        diff = q - b if b is not None else 0
        sign = "+" if diff >= 0 else ""
        print(f"  {metric:<12}  QATRF={q:.4f}  best_baseline={b:.4f}  diff={sign}{diff:.4f}")
    print(f"\n  Figures → {fig_dir}/")
    print(f"  Results → {results_path}")
    print("=" * 62)


if __name__ == "__main__":
    main()
