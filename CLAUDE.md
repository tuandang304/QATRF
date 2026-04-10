# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install / sync dependencies
uv sync
uv sync --extra dev        # includes pytest

# Run smoke test (small demo corpus, no downloads)
uv run python main.py

# Run all tests
uv run pytest tests/

# Run a single test file or test
uv run pytest tests/test_metrics.py
uv run pytest tests/test_fusion.py::TestAdaptiveFusion::test_weights_sum_to_one

# Training
uv run python train.py --dataset mini --max-samples 50 --epochs-cls 1 --epochs-fusion 1   # quick sanity check
uv run python train.py --dataset train --cache-dir cache/train_full --checkpoint-dir checkpoints/run_full_train --epochs-cls 3 --epochs-fusion 3  # full training
uv run python train.py --dataset train --cache-dir cache/train_full --checkpoint-dir checkpoints/run_full_train --epochs-fusion 3 --skip-cls       # fusion only (slower — full 90k corpus)
uv run python train.py --dataset train --max-samples 5000 --cache-dir cache/train_5k --checkpoint-dir checkpoints/run_full_train --epochs-fusion 3 --skip-cls  # recommended: 5k samples sufficient for AdaptiveFusion MLP

# Evaluation (after training)
uv run python experiments/eval.py --data data/hotpotqa/hotpot_test_fullwiki_v1.json --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt --heuristic
uv run python experiments/eval.py --data data/hotpotqa/hotpot_test_fullwiki_v1.json --classifier-ckpt checkpoints/run_full_train/classifier --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt
uv run python experiments/eval.py --data data/hotpotqa/hotpot_test_fullwiki_v1.json --heuristic --max-samples 50   # quick check

# Run experiments
uv run python experiments/run_experiments.py --local --heuristic              # full comparison
uv run python experiments/run_experiments.py --local --heuristic --max-samples 50  # quick test
uv run python experiments/run_ablation.py    --local --heuristic              # ablation study
uv run python experiments/run_sensitivity.py --local                          # sensitivity analysis
uv run python experiments/run_case_study.py  --local --heuristic              # case study trace
uv run python experiments/baselines/run_baselines.py --local                  # baselines only
uv run python experiments/run_hotpotqa.py    --local --heuristic              # QATRF only

# End-to-end research pipeline (all experiments + figures in one run)
uv run python experiments/run_all.py --dataset mini --max-samples 50 --heuristic  # quick smoke-test
uv run python experiments/run_all.py --dataset dev-fullwiki --heuristic           # standard eval

# RAGas LLM-as-a-judge benchmark (requires Ollama running with gemma4:e2b)
uv run python experiments/evaluate_ragas.py --dataset mini --max-samples 20       # quick check
uv run python experiments/evaluate_ragas.py --dataset dev-fullwiki --max-samples 100  # full RAGas eval
```

## Architecture

This project implements **Query-Adaptive Triple Retrieval Fusion (QATRF)**, where retrieval weights are conditioned on query type rather than being static.

### Data flow

```
query
  └─► QueryClassifier         → [p_lex, p_sem, p_multi]    (3-class probs)
        └─► AdaptiveFusion    → [w_bm25, w_dense, w_graph]  (softmax weights)

query (parallel)
  ├─► BM25Retriever           → top-k by BM25Okapi score
  ├─► DenseRetriever          → top-k by FAISS inner-product (normalized)
  └─► GraphRetriever          → top-k by personalized PageRank from BM25 seeds

scores (min-max normalized per source) ──► fuse_scores() ──► ranked docs
  └─► CrossEncoderReranker    → optional re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
        └─► ContextBuilder    → assembled context string + LLM prompt
              └─► LLMGenerator → answer via local LLM (Ollama, OpenAI-compatible API)
```

### Key design decisions

- **Lazy model loading**: `DenseRetriever` and `QueryClassifier` load their HuggingFace models only on first use (`.index()` or `.classify()`). Don't call indexing inside hot loops.
- **Two classifier modes**: `use_heuristic_classifier=True` in `QATRFPipeline` skips the BERT model entirely and uses `QueryClassifier.heuristic_classify()` — useful for rapid iteration before fine-tuning.
- **Graph construction**: `GraphRetriever.build_from_similarity()` auto-builds cosine-similarity edges from embeddings. Alternatively, call `add_edge()` manually to inject domain knowledge (e.g. hyperlinks, KB triples).
- **Fast graph retrieval for training**: `GraphRetriever.retrieve(seeds, fast=True)` uses 2-hop neighbor aggregation instead of full `nx.pagerank` — ~1000x faster on large graphs, used automatically by `train.py`. Production inference still uses PageRank via `fast=False` (default).
- **Score normalization**: `fuse_scores()` min-max normalizes each source independently before weighted combination, so raw score scale differences (BM25 vs. cosine) don't dominate.
- **`AdaptiveFusion` is an `nn.Module`**: weights are randomly initialized. For the paper, fine-tune end-to-end with a retrieval loss (e.g. contrastive or ranking) on labelled query-type data.
- **Local LLM via Ollama**: `LLMGenerator` uses the OpenAI-compatible API at `localhost:11434`. Default model is `gemma4:e2b`. Switch models by changing `generator.model` in `configs/default.yaml`.
- **Index persistence**: All three retrievers support `save()` / `load()`. Use `pipeline.index_or_load()` to build once and reload on subsequent runs — avoids recomputing embeddings and graph.

### Module responsibilities

| Module | Responsibility |
|---|---|
| `retrieval/bm25_retriever.py` | BM25Okapi over a string corpus; `save()` / `load()` via pickle |
| `retrieval/dense_retriever.py` | sentence-transformers encoder + FAISS IndexFlatIP; `save()` / `load()` |
| `retrieval/graph_retriever.py` | networkx DiGraph + personalized PageRank; `save()` / `load()` via pickle |
| `retrieval/reranker.py` | CrossEncoderReranker — opt-in via `use_reranker=True` in pipeline |
| `classifier/query_classifier.py` | BERT [CLS] → 3-class softmax; static `heuristic_classify()` |
| `fusion/adaptive_fusion.py` | MLP (3→16→3) + softmax; `fuse_scores()` free function |
| `pipeline/qatrf_pipeline.py` | Orchestrates all components; `index_or_load()` for cached runs |
| `pipeline/context_builder.py` | Assembles top-k chunks + graph facts into a prompt string |
| `pipeline/generator.py` | `LLMGenerator` — sends prompt to Ollama; `mock=True` for offline tests |
| `evaluation/metrics.py` | EM, F1, Recall@k, MRR; `evaluate_qa()` / `evaluate_retrieval()` |

### Experiment scripts

| Script | Purpose | Output |
|---|---|---|
| `train.py` | Train QueryClassifier (Stage 1) + AdaptiveFusion (Stage 2) | `checkpoints/` |
| `experiments/eval.py` | Evaluate trained checkpoints on any HotpotQA split | `results/eval_<split>.json` |
| `experiments/run_all.py` | End-to-end research pipeline (all experiments + figures) | `results/results_<dataset>.json`, `results/figures/` |
| `experiments/run_experiments.py` | QATRF vs 5 baselines, overall + per-type table | `results/full_results.json` |
| `experiments/run_ablation.py` | Remove BM25 / Dense / Graph one at a time | `results/ablation_results.json` |
| `experiments/run_sensitivity.py` | Sweep each weight 0→1, plot F1/MRR/Recall | `results/sensitivity_results.json`, `results/figures/sensitivity.png` |
| `experiments/run_case_study.py` | Step-by-step trace on multi-hop questions | `results/case_study.json` |
| `experiments/baselines/run_baselines.py` | 5 baselines only | `results/baselines_results.json` |
| `experiments/run_hotpotqa.py` | QATRF only on HotpotQA | `results/hotpotqa_results.json` |
| `experiments/evaluate_ragas.py` | RAGas LLM-as-a-judge benchmark (Faithfulness, Answer Relevancy, Context Precision) | `results/ragas_eval_<dataset>_<n>.json` |
| `experiments/plot_results.py` | Generate all 11 publication-quality paper figures from result JSONs | `results/figures/fig1–fig11_*.png` |
| `experiments/data_loader.py` | Shared loader — local JSON / Kaggle / HuggingFace | (utility) |

### Data

| File | Description |
|---|---|
| `data/hotpotqa/` | Full HotpotQA dataset (installed locally) |
| `data/hotpotqa/hotpot_train_mini.json` | First 1000 rows of HotpotQA train split — use for quick iteration |
| `data/hotpotqa/hotpot_train_v1.1.json` | Full train split (90,447 queries, ~900k docs) |
| `data/hotpotqa/hotpot_dev_fullwiki_v1.json` | Full validation split |
| `data/hotpotqa/hotpot_test_fullwiki_v1.json` | Test split (no gold answers — retrieval metrics only) |

The mini file uses pandas columnar JSON format (`orient='columns'`). `load_hotpotqa_local()` detects this automatically.

### Index cache

Use `pipeline.index_or_load()` to avoid rebuilding indexes on every run:

```python
pipeline = QATRFPipeline(use_heuristic_classifier=True)
pipeline.index_or_load(documents, doc_ids, cache_dir="cache/hotpot_mini")
# First run: builds and saves to cache/hotpot_mini/
# Subsequent runs: loads in seconds
```

Cache files written per corpus:

| File | Contents |
|---|---|
| `cache/<name>/bm25.pkl` | BM25Okapi object + corpus |
| `cache/<name>/dense.faiss` | FAISS vector index |
| `cache/<name>/dense.pkl` | Corpus texts + doc_ids |
| `cache/<name>/graph.pkl` | networkx graph + texts |

### Configuration

All hyperparameters live in `configs/default.yaml`. The experiment scripts accept `--config` to point to alternative configs.

Key flags for experiment scripts:
- `--local` — use `data/hotpotqa/hotpot_train_mini.json` instead of downloading
- `--heuristic` — skip BERT classifier, use rule-based heuristic (much faster)
- `--max-samples N` — limit to N queries for a quick sanity check

Key flags for `train.py`:
- `--dataset` — `mini` / `train` / `dev-fullwiki` / `dev-distractor`
- `--cache-dir` — index cache directory; **always set explicitly** to avoid stale-cache bugs (see below)
- `--checkpoint-dir` — where to save trained model weights
- `--skip-cls` — skip Stage 1 (BERT fine-tuning), use heuristic classifier for Stage 2
- `--skip-fusion` — skip Stage 2 (AdaptiveFusion training)
- `--train-batch-size` — gradient accumulation batch size for fusion training (default: 64)
- `--batch-size` — BERT training batch size (default: 64; uses fp16 + pin_memory on GPU)

### Cache management — IMPORTANT

The index cache (`cache/<dir>/`) is reused as-is if it already exists. **Always use a distinct `--cache-dir` when changing `--max-samples` or `--dataset`**, otherwise a stale small-corpus cache will silently cause almost all training samples to be skipped.

```bash
# Full train corpus
uv run python train.py --dataset train --cache-dir cache/train_full ...

# Quick 200-sample test — separate cache dir
uv run python train.py --dataset train --max-samples 200 --cache-dir cache/train_200 ...
```

### Implementation status vs. IDEA.md

All 7 pipeline steps are implemented:

| Step | Description | Module |
|---|---|---|
| 1 | Query-type inference | `classifier/query_classifier.py` |
| 2 | Weight generation | `fusion/adaptive_fusion.py` |
| 3 | Parallel retrieval | `retrieval/bm25_retriever.py`, `dense_retriever.py`, `graph_retriever.py` |
| 4 | Hybrid scoring | `fusion/adaptive_fusion.py` → `fuse_scores()` |
| 5 | Cross-encoder re-ranking | `retrieval/reranker.py` (opt-in via `use_reranker=True`) |
| 6 | Context construction | `pipeline/context_builder.py` |
| 7 | LLM answer generation | `pipeline/generator.py` (opt-in via `enable_generation()`) |

All 5 baselines from §4.2 are in `experiments/baselines/run_baselines.py`.

### Indexing note

`QATRFPipeline.index()` loads a second `SentenceTransformer` instance to build the graph embeddings, independent of the `DenseRetriever`'s own model. Both use the same `dense_model` checkpoint. This is memory-redundant but keeps components decoupled. Use `index_or_load()` to avoid paying this cost on repeated runs.
