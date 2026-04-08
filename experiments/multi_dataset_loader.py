"""
Script to curate a Mixed Benchmark Dataset for QATRF evaluation.
Pulls small samples from Hugging Face datasets:
1. SQuAD v2 (Lexical)
2. WikiQA (Semantic)
3. HotpotQA (Multi-hop)
"""
import os
import json
import random
from pathlib import Path
from datasets import load_dataset

random.seed(42)

def build_mixed_dataset(out_dir="data/benchmark", samples_per_type=50, split="validation"):
    os.makedirs(out_dir, exist_ok=True)
    
    corpus = {}
    queries = []
    
    doc_idx = 0
    
    print(f"Loading {samples_per_type} Lexical questions from SQuAD v2 ({split})...")
    squad_ds = load_dataset("squad_v2", split=split)
    squad_sample = squad_ds.shuffle(seed=42).select(range(samples_per_type * 2))
    
    count = 0
    for item in squad_sample:
        if count >= samples_per_type: break
        # Skip unanswerable queries to ensure we have a relevant doc
        if not item["answers"]["text"]: continue
        
        doc_id = f"lx_{doc_idx}"
        corpus[doc_id] = item["context"]
        
        queries.append({
            "query_id": f"q_lx_{count}",
            "query": item["question"],
            "type": "lexical",
            "relevant_ids": [doc_id]
        })
        doc_idx += 1
        count += 1

    print(f"Loading {samples_per_type} Semantic questions from WikiQA ({split})...")
    
    # WikiQA uses 'train', 'validation', 'test'
    wiki_split = split if split in ["train", "validation", "test"] else "validation"
    wikiqa_ds = load_dataset("wiki_qa", split=wiki_split)
    # Group by question since wikiqa has 1 row per question-sentence pair
    wiki_dict = {}
    for item in wikiqa_ds:
        if item["label"] == 1: # Only answered questions
            q = item["question"]
            if q not in wiki_dict:
                wiki_dict[q] = item["document_title"] + ": " + item["answer"]
    
    count = 0
    for q, ans in list(wiki_dict.items())[:samples_per_type]:
        doc_id = f"sm_{doc_idx}"
        corpus[doc_id] = ans
        queries.append({
            "query_id": f"q_sm_{count}",
            "query": q,
            "type": "semantic",
            "relevant_ids": [doc_id]
        })
        doc_idx += 1
        count += 1
        
    print(f"Loading {samples_per_type} Multi-hop questions from HotpotQA ({split})...")
    
    # HotpotQA has "distractor" config. Train split is actually very large > 90k
    hotpot_split = "train" if split == "train" else "validation"
    hotpot_ds = load_dataset("hotpot_qa", "distractor", split=hotpot_split)
    hotpot_sample = hotpot_ds.shuffle(seed=42).select(range(samples_per_type * 2))
    
    count = 0
    for item in hotpot_sample:
        if count >= samples_per_type: break
        rel_titles = item["supporting_facts"]["title"]
        rel_ids = []
        for title, sentences in zip(item["context"]["title"], item["context"]["sentences"]):
            doc_id = f"mh_{doc_idx}"
            corpus[doc_id] = " ".join(sentences)
            if title in rel_titles:
                rel_ids.append(doc_id)
            doc_idx += 1
            
        queries.append({
            "query_id": f"q_mh_{count}",
            "query": item["question"],
            "type": "multi_hop",
            "relevant_ids": rel_ids
        })
        count += 1

    # Save outputs
    print(f"\nFinal: {len(corpus)} documents, {len(queries)} queries.")
    
    corpus_list = [{"doc_id": k, "text": v} for k, v in corpus.items()]
    
    with open(f"{out_dir}/corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus_list, f, indent=2)
        
    with open(f"{out_dir}/queries.json", "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)
        
    print(f"Saved to {out_dir}/")

if __name__ == "__main__":
    # Generate Training Split (e.g. 1000 per type = 3000 total queries)
    print("--- BUILDING GENERALIZED TRAIN DATASET ---")
    build_mixed_dataset(out_dir="data/train_mixed", samples_per_type=1000, split="train")
