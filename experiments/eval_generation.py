"""
Script to evaluate End-to-End Generation Metrics (Token-Level F1 & Exact Match).
Uses `qwen2.5` (or a similar fast flash model) via Ollama to generate answers 
from context provided by QATRF versus Hybrid RAG.
"""
import sys
import os
import json
import collections
import string
import re
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset

sys.path.insert(0, str(Path(r"d:\paper\QATRF\src")))
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from qatrf.pipeline.generator import LLMGenerator

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def get_tokens(s):
    if not s: return []
    return normalize_answer(s).split()

def compute_exact(a_gold, a_pred):
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))

def compute_f1(a_gold, a_pred):
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return int(gold_toks == pred_toks)
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(ground_truth, prediction)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)

def evaluate_generation(model_name="qwen2.5:7b", num_samples=200):
    print("Loading SQuAD v2 Validation dataset to extract real QA strings...")
    ds = load_dataset("squad_v2", split="validation")
    ds = ds.shuffle(seed=42).select(range(num_samples))

    # Formulate Corpus
    corpus = {}
    queries = []
    
    for idx, item in enumerate(ds):
        doc_id = f"doc_{idx}"
        corpus[doc_id] = item["context"]
        # Only evaluate on answerable questions
        if item["answers"]["text"]:
            queries.append({
                "query": item["question"],
                "golden_answers": item["answers"]["text"],
                "doc_id": doc_id
            })

    documents = list(corpus.values())
    doc_ids = list(corpus.keys())
    
    pipeline = QATRFPipeline()
    print("Indexing documents for Generation Evaluation...")
    pipeline.index(documents, doc_ids)

    # Start generator
    generator = LLMGenerator(base_url="http://localhost:11434/v1", model=model_name)

    def run_eval(name, weight_patch=None):
        if weight_patch:
            # Patch AdaptiveFusion to force Hybrid weights
            old_forward = pipeline.fusion.forward
            pipeline.fusion.forward = weight_patch
            
        f1_total = 0.0
        em_total = 0.0
        noise_density_total = 0.0
        
        print(f"\nRunning {name} Evaluation...")
        for q in tqdm(queries):
            query_text = q["query"]
            gold_answers = q["golden_answers"]
            
            result = pipeline.retrieve(query_text)
            
            # --- RGB Noise Tracker ---
            # A document is classified as 'Noise' if it does not contain the golden answer at all.
            noise_docs = 0
            for doc in result.retrieved_docs:
                doc_text = normalize_answer(doc["text"])
                has_ans = any(normalize_answer(g) in doc_text for g in gold_answers)
                if not has_ans:
                    noise_docs += 1
            if result.retrieved_docs:
                noise_density_total += (noise_docs / len(result.retrieved_docs))
            # -------------------------

            pred_answer = generator.generate_from_docs(query_text, result.retrieved_docs)
            
            f1 = metric_max_over_ground_truths(compute_f1, pred_answer, gold_answers)
            em = metric_max_over_ground_truths(compute_exact, pred_answer, gold_answers)
            f1_total += f1
            em_total += em

        if weight_patch:
            pipeline.fusion.forward = old_forward  # Restore
            
        return f1_total / len(queries), em_total / len(queries), noise_density_total / len(queries)

    qatrf_f1, qatrf_em, qatrf_noise = run_eval("QATRF", None)
    
    # Patched to Fixed Hybrid (50% BM25, 50% Dense, 0% Graph)
    import torch
    hybrid_patch = lambda x: torch.tensor([[0.5, 0.5, 0.0]])
    hybrid_f1, hybrid_em, hybrid_noise = run_eval("Static Hybrid 50/50", hybrid_patch)
    
    print("\n" + "="*70)
    print("RGB BENCHMARK: END-TO-END GENERATION & NOISE ROBUSTNESS")
    print(f"Model: {model_name} | Dataset: SQuAD (n={len(queries)})")
    print("-" * 70)
    print(f"[Hybrid 50/50] F1 = {hybrid_f1:.4f} | EM = {hybrid_em:.4f} | Avg Noise Density = {hybrid_noise*100:.1f}%")
    print(f"[QATRF (Ours)] F1 = {qatrf_f1:.4f} | EM = {qatrf_em:.4f} | Avg Noise Density = {qatrf_noise*100:.1f}%")
    print("="*70)

if __name__ == "__main__":
    evaluate_generation()
