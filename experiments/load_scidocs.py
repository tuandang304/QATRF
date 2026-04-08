"""
Script to format the BEIR `scidocs` dataset (Scientific Citations/Abstracts).
Provides the requested second massive OOD corpus (25k docs) 
to double-verify QATRF's metric superiority over Baseline Hybrid RAG.
"""
import os
import json
from datasets import load_dataset
from tqdm import tqdm

def load_beir_scidocs():
    out_dir = "data/benchmark_scidocs"
    os.makedirs(out_dir, exist_ok=True)
    dataset_name = "mteb/scidocs"
    
    print(f"Loading {dataset_name} Corpus (25.6k docs)...")
    corpus_ds = load_dataset(dataset_name, "corpus", split="corpus")
    
    corpus_list = []
    print("Formatting Corpus...")
    for item in tqdm(corpus_ds):
        doc_id = item["_id"]
        text = item.get("title", "") + ". " + item.get("text", "") if item.get("title") else item.get("text", "")
        corpus_list.append({
            "doc_id": str(doc_id),
            "text": text.strip()
        })
        
    print("Loading Queries and Qrels...")
    queries_ds = load_dataset(dataset_name, "queries", split="queries")
    # mteb default config contains the test split qrels
    qrels_ds = load_dataset(dataset_name, "default", split="test")
    
    # Map qrels to queries
    qrels_dict = {}
    for item in qrels_ds:
        qid = str(item["query-id"])
        doc_id = str(item["corpus-id"])
        score = item["score"]
        if score > 0:
            if qid not in qrels_dict:
                qrels_dict[qid] = []
            qrels_dict[qid].append(doc_id)
            
    # Format Queries
    query_list = []
    for item in queries_ds:
        qid = str(item["_id"])
        text = item["text"]
        if qid in qrels_dict:
            query_list.append({
                "query_id": qid,
                "query": text,
                "type": "semantic",  # Out of domain default label
                "relevant_ids": qrels_dict[qid]
            })

    print(f"\nFinal: {len(corpus_list):,} documents, {len(query_list):,} queries.")
    
    with open(f"{out_dir}/corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus_list, f, indent=2)
        
    with open(f"{out_dir}/queries.json", "w", encoding="utf-8") as f:
        json.dump(query_list, f, indent=2)
        
    print(f"Saved to {out_dir}/")

if __name__ == "__main__":
    load_beir_scidocs()
