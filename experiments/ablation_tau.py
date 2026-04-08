"""
Ablation Study: Confidence-Gate Threshold τ (Multi-Dataset)
Sweeps τ from 0.3 to 0.9 on both FiQA (in-domain) and SciDocs (OOD)
to show the trade-off between in-domain stability and OOD robustness.
"""
import sys, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from pathlib import Path
from tqdm import tqdm
import torch

sys.path.insert(0, str(Path(r"d:\paper\QATRF\src")))

from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.evaluation.metrics import compute_recall_at_k, compute_ndcg_at_k, compute_mrr
from qatrf.classifier.query_classifier import QueryType

def run_sweep(pipeline, queries, tau):
    """Run QATRF on all queries with a specific τ value."""
    recalls, ndcgs = [], []
    
    @torch.no_grad()
    def patched_classify(self, query, _tau=tau):
        self._load_encoder()
        encoding = self._tokenizer(query, return_tensors="pt", truncation=True, max_length=128, padding=True)
        input_ids = encoding["input_ids"].to(self._device)
        attention_mask = encoding["attention_mask"].to(self._device)
        probs = self.forward(input_ids, attention_mask)
        probs_np = probs.squeeze(0).cpu().numpy()
        if float(probs_np.max()) < _tau:
            return {"lexical": 0.05, "semantic": 0.90, "multi_hop": 0.05}
        return {qt.value: float(p) for qt, p in zip(self.QUERY_TYPES, probs_np)}
    
    original = pipeline.classifier.__class__.classify
    pipeline.classifier.__class__.classify = patched_classify
    
    for q in tqdm(queries, desc=f"τ={tau:.2f}", leave=False):
        result = pipeline.retrieve(q["query"])
        ids = [r["doc_id"] for r in result.retrieved_docs[:10]]
        rel = list(set(q["relevant_ids"]))
        recalls.append(compute_recall_at_k(ids, rel, k=10))
        ndcgs.append(compute_ndcg_at_k(ids, rel, k=10))
    
    pipeline.classifier.__class__.classify = original
    return np.mean(recalls), np.mean(ndcgs)

tau_values = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]

# --- Dataset 1: FiQA (In-Domain) ---
print("=" * 60)
print("LOADING FiQA (In-Domain, 57k docs)")
print("=" * 60)
with open("data/benchmark_fiqa/corpus.json", encoding="utf-8") as f:
    fiqa_corpus = json.load(f)
with open("data/benchmark_fiqa/queries.json", encoding="utf-8") as f:
    fiqa_queries = json.load(f)

pipeline = QATRFPipeline()
pipeline.index([d["text"] for d in fiqa_corpus], [d["doc_id"] for d in fiqa_corpus])

fiqa_recalls, fiqa_ndcgs = [], []
for tau in tau_values:
    print(f"\n[FiQA] τ = {tau:.2f}")
    r, n = run_sweep(pipeline, fiqa_queries, tau)
    fiqa_recalls.append(r)
    fiqa_ndcgs.append(n)
    print(f"  Recall@10 = {r:.4f} | nDCG@10 = {n:.4f}")

# --- Dataset 2: SciDocs (OOD) ---
print("\n" + "=" * 60)
print("LOADING SciDocs (OOD, 25k docs)")
print("=" * 60)
with open("data/benchmark_scidocs/corpus.json", encoding="utf-8") as f:
    sci_corpus = json.load(f)
with open("data/benchmark_scidocs/queries.json", encoding="utf-8") as f:
    sci_queries = json.load(f)

pipeline2 = QATRFPipeline()
pipeline2.index([d["text"] for d in sci_corpus], [d["doc_id"] for d in sci_corpus])

sci_recalls, sci_ndcgs = [], []
for tau in tau_values:
    print(f"\n[SciDocs] τ = {tau:.2f}")
    r, n = run_sweep(pipeline2, sci_queries, tau)
    sci_recalls.append(r)
    sci_ndcgs.append(n)
    print(f"  Recall@10 = {r:.4f} | nDCG@10 = {n:.4f}")

# --- Plot: Dual-Dataset Ablation ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)

# Colors
c_recall = "#2563EB"
c_ndcg = "#DC2626"

# FiQA subplot
ax1.plot(tau_values, fiqa_recalls, 'o-', color=c_recall, linewidth=2.5, markersize=7, label="Recall@10")
ax1.plot(tau_values, fiqa_ndcgs, 's--', color=c_ndcg, linewidth=2.5, markersize=7, label="nDCG@10")
ax1.set_xlabel("Confidence Threshold τ", fontsize=12, fontweight='bold')
ax1.set_ylabel("Score", fontsize=12, fontweight='bold')
ax1.set_title("FiQA (In-Domain, 57k docs)", fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.grid(True, alpha=0.3)
ax1.axvline(x=0.6, color='#10B981', linestyle=':', linewidth=2, alpha=0.7, label='τ=0.6')

# SciDocs subplot
ax2.plot(tau_values, sci_recalls, 'o-', color=c_recall, linewidth=2.5, markersize=7, label="Recall@10")
ax2.plot(tau_values, sci_ndcgs, 's--', color=c_ndcg, linewidth=2.5, markersize=7, label="nDCG@10")
ax2.set_xlabel("Confidence Threshold τ", fontsize=12, fontweight='bold')
ax2.set_ylabel("Score", fontsize=12, fontweight='bold')
ax2.set_title("SciDocs (OOD Long-Text, 25k docs)", fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='best')
ax2.grid(True, alpha=0.3)
ax2.axvline(x=0.6, color='#10B981', linestyle=':', linewidth=2, alpha=0.7, label='τ=0.6')

fig.suptitle("Ablation Study: Confidence-Gated Routing Threshold τ", fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
plt.savefig("ablation_tau_chart.png", dpi=300, bbox_inches='tight')
plt.savefig("ablation_tau_chart.pdf", dpi=300, bbox_inches='tight')
print(f"\nChart saved to ablation_tau_chart.png / .pdf")

# Summary
print("\n=== ABLATION SUMMARY ===")
print(f"{'τ':>5} | {'FiQA R@10':>10} | {'FiQA nDCG':>10} | {'SciDocs R@10':>12} | {'SciDocs nDCG':>12}")
print("-" * 62)
for i, tau in enumerate(tau_values):
    print(f"{tau:>5.2f} | {fiqa_recalls[i]:>10.4f} | {fiqa_ndcgs[i]:>10.4f} | {sci_recalls[i]:>12.4f} | {sci_ndcgs[i]:>12.4f}")
