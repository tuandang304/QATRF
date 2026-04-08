"""
Script to download and ingest the BEIR Medical Dataset (NFCorpus)
which will act as our MIRAGE test case for Zero-Shot Medical Information Retrieval.
"""
import os
import json
from datasets import load_dataset

out_dir = "data/medical"
os.makedirs(out_dir, exist_ok=True)

print("Loading MIRAGE / BEIR NFCorpus dataset...")

# Load Corpus
corpus_ds = load_dataset("mteb/nfcorpus", "corpus", split="corpus")
corpus_data = []
for item in corpus_ds:
    corpus_data.append({
        "doc_id": str(item["_id"]),
        "text": item["text"]
    })

print(f"Loaded {len(corpus_data)} NFCorpus Medical documents.")
with open(f"{out_dir}/corpus.json", "w", encoding="utf-8") as f:
    json.dump(corpus_data, f, indent=2)

# Load Queries & Qrels
queries_ds = load_dataset("mteb/nfcorpus", "queries", split="queries")
qrels_ds = load_dataset("mteb/nfcorpus", "default", split="test")

queries_dict = {str(item["_id"]): item["text"] for item in queries_ds}

final_queries = []
qcount = 0
for item in qrels_ds:
    # Limit to 500 for fast eval if necessary (NFcorpus test has ~300)
    query_id = str(item["query-id"])
    doc_id = str(item["corpus-id"])
    score = int(item["score"])
    
    # In NFCorpus, score >= 1 is typically relevant
    if score >= 1 and query_id in queries_dict:
        # Check if query already exists in final_list to append to relevant_ids
        existing = next((q for q in final_queries if q["query_id"] == query_id), None)
        if existing:
            existing["relevant_ids"].append(doc_id)
        else:
            final_queries.append({
                "query_id": query_id,
                "query": queries_dict[query_id],
                "type": "semantic",  # Medical literature queries are deep semantic
                "relevant_ids": [doc_id]
            })

print(f"Loaded {len(final_queries)} NFCorpus queries with valid annotations.")

with open(f"{out_dir}/queries.json", "w", encoding="utf-8") as f:
    json.dump(final_queries, f, indent=2)

print(f"NFCorpus saved successfully to {out_dir}/")
