"""Case study: trace QATRF's full reasoning path on multi-hop HotpotQA questions.

For each selected question the script prints and saves:
  1. Query + gold answer
  2. Inferred query type probabilities
  3. Adaptive fusion weights (w_bm25, w_dense, w_graph)
  4. Top-k retrieved documents with per-source scores
  5. Assembled context (first 300 chars)
  6. Generated answer (if Ollama is running; skipped otherwise)
  7. Retrieval correctness — which gold docs were recovered and at what rank

Usage::

    # Pick first N multi-hop questions automatically
    uv run python experiments/run_case_study.py --local --heuristic

    # Use a specific question index from the dataset
    uv run python experiments/run_case_study.py --local --heuristic --indices 0 3 7

    # Also generate answers via Ollama (must be running)
    uv run python experiments/run_case_study.py --local --heuristic --generate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_hotpotqa_local, load_hotpotqa_kaggle, load_hotpotqa_hf

from qatrf.classifier.query_classifier import QueryClassifier
from qatrf.evaluation.metrics import compute_exact_match, compute_f1
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores
from qatrf.pipeline.context_builder import ContextBuilder
from qatrf.pipeline.generator import LLMGenerator
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever


# ---------------------------------------------------------------------------
# Detailed single-query trace
# ---------------------------------------------------------------------------

def trace_query(
    qa: dict,
    bm25: BM25Retriever,
    dense: DenseRetriever,
    graph: GraphRetriever,
    fusion: AdaptiveFusion,
    top_k: int,
    use_heuristic: bool,
    generator: LLMGenerator | None,
) -> dict:
    """Run the full QATRF pipeline on one query and return a detailed trace."""
    query = qa["query"]

    # Step 1 — classify
    if use_heuristic:
        type_probs = QueryClassifier.heuristic_classify(query)
    else:
        classifier = QueryClassifier()
        type_probs = classifier.classify(query)

    # Step 2 — fusion weights
    weights = fusion.get_weights(type_probs)

    # Step 3 — parallel retrieval (store full score dicts)
    bm25_results  = bm25.retrieve(query, top_k=top_k)
    dense_results = dense.retrieve(query, top_k=top_k)
    seed_ids      = [r.doc_id for r in bm25_results[:max(1, top_k // 3)]]
    graph_results = graph.retrieve(seed_ids, top_k=top_k)

    bm25_scores  = {r.doc_id: r.score for r in bm25_results}
    dense_scores = {r.doc_id: r.score for r in dense_results}
    graph_scores = {r.doc_id: r.score for r in graph_results}

    # Step 4 — fuse
    fused = fuse_scores(bm25_scores, dense_scores, graph_scores, weights)
    all_texts = {r.doc_id: r.text for r in bm25_results + dense_results + graph_results}
    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

    retrieved_docs = [
        {
            "rank": i + 1,
            "doc_id": doc_id,
            "text": all_texts.get(doc_id, ""),
            "score":       round(score, 4),   # expected by ContextBuilder
            "fused_score": round(score, 4),
            "bm25_score":  round(bm25_scores.get(doc_id, 0.0), 4),
            "dense_score": round(dense_scores.get(doc_id, 0.0), 4),
            "graph_score": round(graph_scores.get(doc_id, 0.0), 4),
            "is_relevant": doc_id in qa["relevant_ids"],
        }
        for i, (doc_id, score) in enumerate(ranked)
    ]

    # Step 5 — context
    context_builder = ContextBuilder()
    context = context_builder.build(retrieved_docs)
    prompt  = context_builder.build_prompt(query, retrieved_docs)

    # Step 6 — answer generation (optional)
    generated_answer = None
    if generator is not None:
        try:
            generated_answer = generator.generate(prompt)
        except Exception as e:
            generated_answer = f"[generation failed: {e}]"

    # Step 7 — retrieval correctness
    retrieved_ids = [d["doc_id"] for d in retrieved_docs]
    relevant_set  = set(qa["relevant_ids"])
    gold_ranks    = {
        doc_id: (retrieved_ids.index(doc_id) + 1 if doc_id in retrieved_ids else None)
        for doc_id in qa["relevant_ids"]
    }
    recall = len(relevant_set & set(retrieved_ids)) / max(len(relevant_set), 1)

    answer_proxy = retrieved_docs[0]["text"] if retrieved_docs else ""
    em = compute_exact_match(answer_proxy, qa["answer"])
    f1 = compute_f1(answer_proxy, qa["answer"])

    return {
        "query":            query,
        "gold_answer":      qa["answer"],
        "query_type":       qa.get("type", "unknown"),
        "type_probs":       type_probs,
        "fusion_weights":   weights,
        "retrieved_docs":   retrieved_docs,
        "context_preview":  context[:300] + ("..." if len(context) > 300 else ""),
        "generated_answer": generated_answer,
        "gold_doc_ranks":   gold_ranks,
        "recall":           round(recall, 4),
        "em":               em,
        "f1":               round(f1, 4),
    }


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

DIVIDER = "=" * 70

def print_trace(trace: dict, idx: int):
    print(f"\n{DIVIDER}")
    print(f"  CASE STUDY #{idx + 1}  |  type: {trace['query_type']}")
    print(DIVIDER)

    print(f"\n  Query      : {trace['query']}")
    print(f"  Gold answer: {trace['gold_answer']}")

    print(f"\n  Query type probabilities:")
    for t, p in trace["type_probs"].items():
        print(f"    {t:<12} {p:.3f}")

    print(f"\n  Adaptive fusion weights:")
    for src, w in trace["fusion_weights"].items():
        bar = "█" * int(w * 30)
        print(f"    w_{src:<6} {w:.3f}  {bar}")

    print(f"\n  Top retrieved documents:")
    for doc in trace["retrieved_docs"][:5]:
        marker = "✓" if doc["is_relevant"] else " "
        print(
            f"    [{doc['rank']}]{marker} (fused={doc['fused_score']:.3f} "
            f"bm25={doc['bm25_score']:.3f} dense={doc['dense_score']:.3f} "
            f"graph={doc['graph_score']:.3f})"
        )
        print(f"        {doc['text'][:100].strip()}...")

    print(f"\n  Gold doc ranks : {trace['gold_doc_ranks']}")
    print(f"  Recall@{len(trace['retrieved_docs'])}       : {trace['recall']:.4f}")
    print(f"  EM / F1        : {trace['em']:.4f} / {trace['f1']:.4f}")

    if trace["generated_answer"]:
        print(f"\n  Generated answer: {trace['generated_answer']}")

    print(f"\n  Context preview:\n    {trace['context_preview']}")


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
    parser = argparse.ArgumentParser(description="QATRF case study on multi-hop questions")
    parser.add_argument("--config",      default="configs/default.yaml")
    parser.add_argument("--output",      default="results/case_study.json")
    parser.add_argument("--local",       action="store_true")
    parser.add_argument("--local-path",  default="data/hotpotqa/hotpot_train_mini.json")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k",       type=int, default=None)
    parser.add_argument("--n-cases",     type=int, default=3,
                        help="Number of multi-hop cases to trace (default: 3)")
    parser.add_argument("--indices",     type=int, nargs="+", default=None,
                        help="Specific QA indices to trace (overrides --n-cases)")
    parser.add_argument("--heuristic",   action="store_true",
                        help="Use heuristic classifier (no BERT)")
    parser.add_argument("--generate",    action="store_true",
                        help="Generate answers via Ollama (must be running)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k    = args.top_k or cfg["pipeline"]["top_k"]
    d_cfg    = cfg["data"]
    max_samples = args.max_samples or d_cfg.get("max_samples")

    # ── Load data ─────────────────────────────────────────────────────────────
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

    # ── Select questions ──────────────────────────────────────────────────────
    if args.indices:
        selected = [qas[i] for i in args.indices if i < len(qas)]
    else:
        # Prefer bridge (multi-hop) questions; fall back to any type
        bridge = [qa for qa in qas if qa.get("type") == "bridge"]
        pool   = bridge if bridge else qas
        selected = pool[:args.n_cases]

    print(f"\nTracing {len(selected)} question(s)...")

    # ── Build indexes ─────────────────────────────────────────────────────────
    print("Building indexes...")
    bm25 = BM25Retriever()
    bm25.index(documents, doc_ids)

    c_cfg = cfg.get("compute", {})
    dense = DenseRetriever(
        model_name=cfg["pipeline"]["dense_model"],
        encode_batch_size=c_cfg.get("encode_batch_size", 256),
        fp16=c_cfg.get("fp16", False),
        faiss_use_gpu=c_cfg.get("faiss_use_gpu", False),
    )
    dense.index(documents, doc_ids)

    dense._load_model()
    embeddings = dense._encode(documents)
    graph = GraphRetriever(alpha=cfg["pipeline"]["graph_alpha"])
    graph.build_from_similarity(
        doc_ids, documents, np.array(embeddings),
        threshold=cfg["retrieval"]["graph_similarity_threshold"],
    )

    fusion    = AdaptiveFusion()
    generator = LLMGenerator() if args.generate else None

    # ── Trace ─────────────────────────────────────────────────────────────────
    traces = []
    for i, qa in enumerate(selected):
        trace = trace_query(
            qa, bm25, dense, graph, fusion,
            top_k=top_k,
            use_heuristic=args.heuristic,
            generator=generator,
        )
        print_trace(trace, i)
        traces.append(trace)

    # ── Save ──────────────────────────────────────────────────────────────────
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2, ensure_ascii=False)
    print(f"\n{DIVIDER}")
    print(f"Case study saved to {args.output}")


if __name__ == "__main__":
    main()
