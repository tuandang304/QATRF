# Query-Adaptive Triple Retrieval Fusion (QATRF)

Implementation of the research paper **"Query-Adaptive Triple Retrieval Fusion for Retrieval-Augmented Generation (RAG)"**.

QATRF dynamically adjusts the contribution of BM25, dense vector, and graph-based retrieval based on the inferred query type (lexical, semantic, or multi-hop), outperforming static hybrid baselines on HotpotQA.

---

## Overview

Most hybrid RAG systems fuse retrieval signals with **fixed weights**. QATRF instead conditions the weights on the query:

```
score(d | q) = w₁(q)·BM25(d,q) + w₂(q)·Dense(d,q) + w₃(q)·Graph(d,q)
```

where `w₁ + w₂ + w₃ = 1` and all `wᵢ ≥ 0` — a convex combination that prevents score inflation.

### Data flow

```
query
  └─► QueryClassifier        → [p_lex, p_sem, p_multi]    (3-class probs)
        └─► AdaptiveFusion   → [w_bm25, w_dense, w_graph]  (softmax weights)

query (parallel)
  ├─► BM25Retriever          → top-k by BM25Okapi score
  ├─► DenseRetriever         → top-k by FAISS inner-product (normalized)
  └─► GraphRetriever         → top-k by personalized PageRank from BM25 seeds

scores (min-max normalized per source) ──► fuse_scores() ──► ranked docs
  └─► CrossEncoderReranker   → optional re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2)
        └─► ContextBuilder   → assembled context + LLM prompt
              └─► LLMGenerator → answer via local LLM (Ollama)
```

---

## Project structure

```
DynamicRAG/
├── src/qatrf/
│   ├── retrieval/
│   │   ├── bm25_retriever.py       BM25Okapi over a string corpus
│   │   ├── dense_retriever.py      sentence-transformers + FAISS IndexFlatIP
│   │   ├── graph_retriever.py      networkx DiGraph + personalized PageRank
│   │   └── reranker.py             CrossEncoderReranker (lazy-loaded)
│   ├── classifier/
│   │   └── query_classifier.py     BERT [CLS] → 3-class softmax; heuristic fallback
│   ├── fusion/
│   │   └── adaptive_fusion.py      MLP (3→16→3) + softmax; fuse_scores()
│   ├── pipeline/
│   │   ├── qatrf_pipeline.py       End-to-end orchestration (steps 1–7)
│   │   ├── context_builder.py      Assembles context string + LLM prompt
│   │   └── generator.py            LLMGenerator via OpenAI-compatible API (Ollama)
│   └── evaluation/
│       └── metrics.py              EM, F1, Recall@k, MRR
├── experiments/
│   ├── data_loader.py              Shared HotpotQA loader (local / Kaggle / HF)
│   ├── eval.py                     Evaluate trained checkpoints on any HotpotQA split
│   ├── run_hotpotqa.py             QATRF experiment on HotpotQA
│   ├── run_experiments.py          QATRF vs all baselines — full comparison table
│   ├── run_ablation.py             Ablation study (remove BM25 / Dense / Graph)
│   ├── run_sensitivity.py          Weight sensitivity sweep + plot
│   ├── run_case_study.py           Step-by-step trace on multi-hop questions
│   └── baselines/
│       └── run_baselines.py        5 baseline systems
├── train.py                        GPU-optimized training script (Stage 1 + Stage 2)
├── tests/                          pytest unit tests (44 tests)
├── configs/
│   └── default.yaml                All hyperparameters
├── data/
│   └── hotpotqa/
│       ├── hotpot_train_v1.1.json  Full HotpotQA train split (90k queries)
│       ├── hotpot_dev_fullwiki_v1.json
│       ├── hotpot_test_fullwiki_v1.json
│       └── hotpot_train_mini.json  First 1000 rows — use for quick iteration
├── cache/                          Retrieval index cache (auto-generated, gitignored)
├── checkpoints/                    Trained model weights (auto-generated, gitignored)
├── results/                        Experiment outputs (JSON + figures)
├── docs/
│   └── IDEA.md                     Full paper draft
└── PLAN.md                         Step-by-step research execution plan
```

---

## Setup

Requires Python ≥ 3.11 and [uv](https://github.com/astral-sh/uv).

```bash
# Install dependencies
uv sync

# Include dev tools (pytest)
uv sync --extra dev

# Verify installation
uv run python main.py      # smoke test on a tiny demo corpus
uv run pytest tests/       # 44 unit tests
```

---

## Quick start

```python
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline

pipeline = QATRFPipeline(use_heuristic_classifier=True)
pipeline.index(documents, doc_ids)

result = pipeline.retrieve("Who founded Apple?")
print(result.query_type_probs)   # {lexical: 0.6, semantic: 0.3, multi_hop: 0.1}
print(result.fusion_weights)     # {bm25: 0.41, dense: 0.32, graph: 0.27}
print(result.retrieved_docs[0])  # {doc_id, text, score}
print(result.prompt)             # ready-to-send LLM prompt
```

### Enable answer generation (requires Ollama)

```python
pipeline.enable_generation(model="deepseek-r1:14b", mock=False)
result = pipeline.retrieve("Who founded Apple?")
print(result.answer)
```

### Enable cross-encoder re-ranking

```python
pipeline = QATRFPipeline(use_reranker=True)
```

---

## Training

`train.py` trains two learnable components end-to-end on HotpotQA and saves checkpoints.

**Stage 1 — QueryClassifier** fine-tunes BERT on HotpotQA query types. GPU optimizations: fp16 mixed precision, `batch_size=64`, `pin_memory`, `num_workers=4`.

**Stage 2 — AdaptiveFusion** trains the MLP weight-generator with a ListNet ranking loss. GPU optimizations: all queries batch-encoded in one dense model pass, FAISS search vectorized over the full query set, retrieval results cached in RAM (computed once, reused each epoch), gradient accumulation over `train_batch_size=64` samples per update. Graph retrieval during training uses fast 2-hop neighbor aggregation instead of full PageRank; the caching loop is parallelized with `ThreadPoolExecutor`.

> **Sample count**: AdaptiveFusion is a 3-input MLP with ~100 parameters. **10,000 training samples are sufficient for convergence** — using the full 90k corpus takes days; 10k runs in minutes with equivalent quality.

```bash
# Recommended: 10k samples — fast and sufficient for AdaptiveFusion
uv run python train.py \
    --dataset train \
    --max-samples 10000 \
    --cache-dir cache/train_10k \
    --checkpoint-dir checkpoints/run_full_train \
    --epochs-fusion 3 --skip-cls

# Full training on the complete train split (only needed if 10k shows higher loss)
uv run python train.py \
    --dataset train \
    --cache-dir cache/train_full \
    --checkpoint-dir checkpoints/run_full_train \
    --epochs-cls 3 --epochs-fusion 3

# Quick sanity check (200 samples)
uv run python train.py \
    --dataset train --max-samples 200 \
    --cache-dir cache/train_200 \
    --checkpoint-dir checkpoints/run_test \
    --epochs-fusion 1 --skip-cls
```

> **Cache warning**: Always pass an explicit `--cache-dir`. The index cache is reused as-is if the directory already exists — a stale cache from a previous smaller run will silently cause most training samples to be skipped.

### Checkpoints

| File | Contents |
|---|---|
| `checkpoints/<run>/classifier/` | Fine-tuned BERT tokenizer + model |
| `checkpoints/<run>/adaptive_fusion.pt` | Trained AdaptiveFusion MLP weights |

---

## Evaluation

After training, evaluate on any HotpotQA split with `experiments/eval.py`:

```bash
# Test split with trained checkpoints
uv run python experiments/eval.py \
    --data data/hotpotqa/hotpot_test_fullwiki_v1.json \
    --classifier-ckpt checkpoints/run_full_train/classifier \
    --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt

# Heuristic classifier (no BERT required)
uv run python experiments/eval.py \
    --data data/hotpotqa/hotpot_test_fullwiki_v1.json \
    --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt \
    --heuristic

# Dev split, reuse cached index
uv run python experiments/eval.py \
    --data data/hotpotqa/hotpot_dev_fullwiki_v1.json \
    --cache-dir cache/dev-fullwiki \
    --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt \
    --heuristic
```

Output: EM / F1 / MRR / Recall@k printed to console and saved to `results/eval_<split>.json`, broken down overall and per query type (bridge / comparison).

---

## Configuration

All hyperparameters are in `configs/default.yaml`:

```yaml
pipeline:
  top_k: 5
  use_heuristic_classifier: false   # true = skip BERT, use rule-based
  dense_model: "sentence-transformers/all-MiniLM-L6-v2"
  graph_alpha: 0.85

retrieval:
  bm25_top_k: 10
  dense_top_k: 10
  graph_top_k: 10
  graph_similarity_threshold: 0.85  # higher = fewer edges = faster graph build

generator:
  model: "deepseek-r1:14b"
  base_url: "http://localhost:11434/v1"   # Ollama endpoint
  max_tokens: 256
  temperature: 0.0
  enabled: false

data:
  hotpotqa_split: "validation"
  max_samples: null    # set to an integer for quick iteration
```

To switch the local LLM, change `generator.model` — any Ollama model works:

```yaml
generator:
  model: "llama3.3:70b"    # or qwen2.5:32b, phi4:14b, ...
```

---

## Running experiments

All experiment scripts accept `--local` to use `data/hotpotqa/hotpot_train_mini.json`
and `--heuristic` to skip BERT for faster runs.

### Full comparison: QATRF vs 5 baselines

```bash
uv run python experiments/run_experiments.py --local --heuristic
# → results/full_results.json
```

Output includes:

- Overall table: EM, F1, MRR, Recall@k for all 6 systems
- Per-query-type breakdown (bridge / comparison) for all systems

### Baselines only

```bash
uv run python experiments/baselines/run_baselines.py --local
# → results/baselines_results.json
```

Baselines evaluated:

| # | System | Weights |
|---|---|---|
| 1 | BM25-only | — |
| 2 | Dense-only | — |
| 3 | BM25 + Dense fixed | 0.5 / 0.5 / 0.0 |
| 4 | Graph-only | — |
| 5 | Static hybrid | 1/3 / 1/3 / 1/3 |

### Ablation study (§6.2)

```bash
uv run python experiments/run_ablation.py --local --heuristic
# → results/ablation_results.json
```

Removes each component one at a time and measures the drop:

| Condition | Weights |
|---|---|
| Full QATRF | adaptive |
| w/o BM25 | Dense 0.5 + Graph 0.5 |
| w/o Dense | BM25 0.5 + Graph 0.5 |
| w/o Graph | BM25 0.5 + Dense 0.5 |

### Sensitivity analysis (§6.3)

```bash
uv run python experiments/run_sensitivity.py --local
# → results/sensitivity_results.json
# → results/figures/sensitivity.png
```

Sweeps each weight from 0→1 in steps of 0.1 and plots F1 / MRR / Recall@k.

### Case study (§6.4)

```bash
# Auto-select 3 bridge (multi-hop) questions
uv run python experiments/run_case_study.py --local --heuristic

# Specific question indices
uv run python experiments/run_case_study.py --local --heuristic --indices 0 5 12

# Include LLM-generated answers (Ollama must be running)
uv run python experiments/run_case_study.py --local --heuristic --generate
# → results/case_study.json
```

Prints a full step-by-step trace per question:

- Query type probabilities
- Adaptive fusion weights (with bar visualization)
- Top-5 retrieved docs with per-source scores
- Gold doc ranks and Recall@k
- Generated answer (if `--generate`)

---

## Metrics

| Metric | Description |
|---|---|
| **EM** | Exact Match — normalized string equality |
| **F1** | Token-level overlap between prediction and gold answer |
| **Recall@k** | Fraction of gold docs found in top-k retrieved |
| **MRR** | Mean Reciprocal Rank of first relevant document |

---

## Key design notes

- **Lazy model loading** — `DenseRetriever` and `QueryClassifier` load HuggingFace models only on first use. Do not call `.index()` inside hot loops.
- **Two classifier modes** — `use_heuristic_classifier=True` uses regex/NER heuristics; `False` uses BERT. Use heuristic for fast iteration.
- **`AdaptiveFusion` is an `nn.Module`** — trained end-to-end with a ListNet ranking loss via `train.py`. Checkpoints saved to `checkpoints/`.
- **Score normalization** — `fuse_scores()` min-max normalizes each source independently so BM25 and cosine scales don't interfere.
- **Local LLM via Ollama** — `LLMGenerator` uses the OpenAI-compatible API at `localhost:11434`. Works with any Ollama model; switching is a one-line config change.
- **Shared index** — all experiment scripts build BM25 / Dense / Graph indexes once and pass them to every system, ensuring a fair comparison.
- **Index cache isolation** — always use a distinct `--cache-dir` per dataset/sample-count combination. A stale cache is silently reused and will cause almost all training samples to be skipped.

---

## Paper

See [`docs/IDEA.md`](docs/IDEA.md) for the full paper draft and [`PLAN.md`](PLAN.md) for the research execution plan.
