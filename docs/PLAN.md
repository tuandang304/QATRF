# PLAN.md

Research execution plan for **Query-Adaptive Triple Retrieval Fusion (QATRF)**.  
See [IDEA.md](IDEA.md) for the full paper draft.

---

## Current status

All pipeline steps, baselines, training, and evaluation are implemented.

| Pipeline Step | Description | Status |
|---|---|---|
| 1 | Query-type inference | Done |
| 2 | Weight generation | Done |
| 3 | Parallel retrieval (BM25 + dense + graph) | Done |
| 4 | Hybrid scoring | Done |
| 5 | Cross-encoder re-ranking | Done (`retrieval/reranker.py`, opt-in via `use_reranker=True`) |
| 6 | Context construction | Done (`pipeline/context_builder.py`) |
| 7 | LLM answer generation | Done (`pipeline/generator.py`, opt-in via `enable_generation()`) |

| Training Component | Status |
|---|---|
| Stage 1 — QueryClassifier fine-tuning (BERT, fp16, batch=64) | Done (`train.py`) |
| Stage 2 — AdaptiveFusion training (ListNet, GPU batch encode, grad accum) | Done (`train.py`) |
| Evaluation on any HotpotQA split | Done (`experiments/eval.py`) |

---

## Phase 1 — Validate existing pipeline ✓

**Step 1.** Run smoke test to confirm the pipeline works end-to-end:
```bash
uv run python main.py
```

**Step 2.** Run all unit tests:
```bash
uv run pytest tests/
```

---

## Phase 2 — Complete the pipeline (§3.5 steps 5–7) ✓

All steps implemented. See `src/qatrf/` for module locations.

---

## Phase 3 — Baselines (§4.2) ✓

5 baselines implemented in `experiments/baselines/run_baselines.py`:

| Baseline | Description |
|---|---|
| BM25-only | BM25 retrieval, no dense or graph |
| Dense-only | Sentence-Transformer + FAISS, no BM25 or graph |
| BM25 + Dense fixed | Fixed weights w1=0.5, w2=0.5, w3=0 |
| Graph-only | Personalized PageRank, no BM25 or dense |
| Static hybrid | Fixed weights w1=w2=w3=1/3 |

---

## Phase 4 — Training ✓

`train.py` trains both learnable components with GPU optimizations.

**Stage 1 — QueryClassifier** (BERT fine-tuning)
- fp16 mixed precision (`torch.cuda.amp.autocast`)
- `batch_size=64`, `num_workers=4`, `pin_memory=True`, `non_blocking=True`
- Gradient clipping for stability at larger batch size

**Stage 2 — AdaptiveFusion** (ListNet ranking loss)
- All queries batch-encoded through dense model in one GPU pass (`batch_size=128`)
- FAISS search vectorized over full query set (one matrix op)
- BM25 + Graph scores cached in RAM — computed once, reused each epoch
- Gradient accumulation (`train_batch_size=64`) — multiple samples per GPU kernel launch
- Graph retrieval uses fast 2-hop neighbor aggregation (`fast=True`) during training — ~1000x faster than PageRank on large graphs
- Caching parallelized with `ThreadPoolExecutor` across all queries

**AdaptiveFusion sample count**: The MLP has only ~100 parameters (3→16→3). **5,000 training samples are sufficient for convergence** — verified by stable held-out ListNet loss. Using the full 90k corpus requires days; 5k runs in minutes with equivalent checkpoint quality.

```bash
# Recommended: 5k samples — sufficient for AdaptiveFusion, minutes not days
uv run python train.py \
    --dataset train \
    --max-samples 5000 \
    --cache-dir cache/train_5k \
    --checkpoint-dir checkpoints/run_full_train \
    --epochs-fusion 3 --skip-cls

# Full train set — only needed if you observe loss not converging at 5k
uv run python train.py \
    --dataset train \
    --cache-dir cache/train_full \
    --checkpoint-dir checkpoints/run_full_train \
    --epochs-cls 3 --epochs-fusion 3
```

> **Cache isolation**: Always use a named `--cache-dir`. A stale cache from a smaller run will silently be reused and cause 99%+ of training samples to be skipped.

---

## Phase 5 — Experiments & results (§4–5)

**Step 7.** Run all baselines + QATRF:
```bash
uv run python experiments/run_experiments.py --local --heuristic
# → results/full_results.json
```

**Step 8.** Evaluate trained checkpoints on the test split:
```bash
uv run python experiments/eval.py \
    --data data/hotpotqa/hotpot_test_fullwiki_v1.json \
    --fusion-ckpt checkpoints/run_full_train/adaptive_fusion.pt \
    --heuristic
# → results/eval_hotpot_test_fullwiki_v1.json
```

---

## Phase 6 — Analysis (§6)

**Step 9.** Ablation study:
```bash
uv run python experiments/run_ablation.py --local --heuristic
# → results/ablation_results.json
```

**Step 10.** Sensitivity analysis:
```bash
uv run python experiments/run_sensitivity.py --local
# → results/sensitivity_results.json + results/figures/sensitivity.png
```

**Step 11.** Case study:
```bash
uv run python experiments/run_case_study.py --local --heuristic
# → results/case_study.json
```

---

## Phase 7 — RAGas LLM-as-a-judge benchmark

**Step 12.** Run RAGas end-to-end evaluation (requires Ollama + `gemma4:e2b` running):

```bash
# Install RAGas dependencies
pip install ragas langchain-openai langchain-huggingface

# Quick check (20 queries)
uv run python experiments/evaluate_ragas.py --dataset mini --max-samples 20

# Full evaluation
uv run python experiments/evaluate_ragas.py --dataset dev-fullwiki --max-samples 100
# → results/ragas_eval_dev-fullwiki_100.json
```

RAGas measures three LLM-judged dimensions on top of retrieval metrics:

| Metric | What it measures |
|---|---|
| **Faithfulness** | Answer grounded in retrieved context (no hallucination) |
| **Answer Relevancy** | Answer directly addresses the question |
| **Context Precision** | Gold-relevant chunks ranked at the top |

Both the answer generator and the judge model default to `gemma4:e2b`.

---

## Phase 8 — Data visualization (all 11 paper figures)

**Step 13.** Generate all publication-quality figures:

```bash
uv run python experiments/plot_results.py
# → results/figures/fig1_*.png … fig11_*.png
```

Prerequisites per figure group:

| Figures | Requires |
|---|---|
| fig1–fig6 | `full_results.json`, `ablation_results.json`, `sensitivity_results.json`, `case_study.json` |
| fig7 | `ragas_eval_*.json` (from Step 12) |
| fig8–fig10 | `case_study.json` with per-doc source scores (from Step 11) |
| fig11 | `training_log.json` (from `train.py --save-log`) |

Missing files are silently skipped with a printed message — you can run plot_results.py at any point.

| Figure | What it shows |
|---|---|
| fig1 | Grouped bar: all systems × F1 / MRR / Recall@k |
| fig2 | Bridge vs comparison breakdown per system |
| fig3 | Ablation drops when removing each retriever |
| fig4 | Weight sensitivity sweep (0→1) for BM25 / Dense / Graph |
| fig5 | Radar chart: normalised metrics across all systems |
| fig6 | Heatmap: adaptive fusion weights by query type |
| fig7 | RAGas: Faithfulness / Answer Relevancy / Context Precision |
| fig8 | Stacked bar: exclusive vs shared doc sources per query type |
| fig9 | Violin: fused score distribution — relevant vs non-relevant docs |
| fig10 | Histogram: classifier confidence p_max with fallback threshold τ=0.6 |
| fig11 | Line: Stage 1 + Stage 2 training loss curves across epochs |

---

## Data

| File | Description |
|---|---|
| `data/hotpotqa/hotpot_train_v1.1.json` | Full train split — 90,447 queries, ~900k docs |
| `data/hotpotqa/hotpot_train_mini.json` | First 1000 rows — quick iteration |
| `data/hotpotqa/hotpot_dev_fullwiki_v1.json` | Validation split |
| `data/hotpotqa/hotpot_test_fullwiki_v1.json` | Test split (no gold answers) |

## Phase 7 — RAGas LLM-as-a-judge benchmark

**Step 12.** Run RAGas end-to-end evaluation (requires Ollama + `gemma4:e2b` running):

```bash
# Install RAGas dependencies
pip install ragas langchain-openai langchain-huggingface

# Quick check (20 queries)
uv run python experiments/evaluate_ragas.py --dataset mini --max-samples 20

# Full evaluation
uv run python experiments/evaluate_ragas.py --dataset dev-fullwiki --max-samples 100
# → results/ragas_eval_dev-fullwiki_100.json
```

RAGas measures three LLM-judged dimensions on top of retrieval metrics:

| Metric | What it measures |
|---|---|
| **Faithfulness** | Answer grounded in retrieved context (no hallucination) |
| **Answer Relevancy** | Answer directly addresses the question |
| **Context Precision** | Gold-relevant chunks ranked at the top |

Both the answer generator and the judge model default to `gemma4:e2b`.

---

## Output

All experiment results go to `results/`. Use `--output results/<name>.json` in experiment scripts.  
Training checkpoints go to `checkpoints/<run>/`. Use `--checkpoint-dir` to name runs.
