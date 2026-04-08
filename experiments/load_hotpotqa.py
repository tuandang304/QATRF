"""
Load HotpotQA dataset for Graph-centric retrieval benchmark.

HotpotQA is a multi-hop QA dataset where each question requires reasoning
across 2+ Wikipedia paragraphs. This is the ideal stress-test for the Graph
retrieval branch, as graph traversal can discover the second hop document
that BM25/Dense alone would miss.

We build:
  - corpus.json: all unique context paragraphs (distractor + supporting)
  - queries.json: questions with relevant_ids pointing to supporting facts
"""
import os
import json
import hashlib
from datasets import load_dataset

out_dir = "data/hotpotqa"
os.makedirs(out_dir, exist_ok=True)

print("Loading HotpotQA (distractor setting, validation split)...")
ds = load_dataset("hotpot_qa", "distractor", split="validation")

# Build corpus from all context paragraphs across all questions
corpus_dict = {}  # doc_id -> text
queries = []

for item in ds:
    question = item["question"]
    answer = item["answer"]
    level = item["level"]        # easy / medium / hard
    q_type = item["type"]        # bridge / comparison
    
    # context contains titles + sentence lists for 10 paragraphs (2 supporting + 8 distractors)
    titles = item["context"]["title"]
    sentences_list = item["context"]["sentences"]
    
    # supporting_facts tells us which titles/sentence indices are the gold evidence
    sf_titles = set(item["supporting_facts"]["title"])
    
    # Build documents from each paragraph
    relevant_ids = []
    for title, sentences in zip(titles, sentences_list):
        text = " ".join(sentences)
        doc_id = hashlib.md5(f"{title}::{text[:100]}".encode()).hexdigest()[:12]
        corpus_dict[doc_id] = {"doc_id": doc_id, "title": title, "text": text}
        
        if title in sf_titles:
            relevant_ids.append(doc_id)
    
    if relevant_ids:
        queries.append({
            "query_id": hashlib.md5(question.encode()).hexdigest()[:12],
            "query": question,
            "type": "multi_hop",
            "relevant_ids": relevant_ids,
            "answer": answer,
            "level": level,
            "hop_type": q_type  # bridge or comparison
        })

corpus = list(corpus_dict.values())
print(f"Built corpus: {len(corpus)} unique paragraphs")
print(f"Built queries: {len(queries)} multi-hop questions")
print(f"  - Avg relevant docs per query: {sum(len(q['relevant_ids']) for q in queries)/len(queries):.1f}")

# Limit to 500 queries for benchmark speed (still very large)
import random
random.seed(42)
if len(queries) > 500:
    queries = random.sample(queries, 500)
    print(f"  - Sampled 500 queries for benchmark")

# Filter corpus to only docs referenced by sampled queries
used_ids = set()
for q in queries:
    used_ids.update(q["relevant_ids"])

# Keep all docs that appear in any query's context (need distractors too for realistic retrieval)
# Actually we need the full corpus for retrieval to be challenging
# But 7k * 10 = 70k+ docs is too many duplicates. Let's keep unique ones.
print(f"  - Unique docs referenced by queries: {len(used_ids)}")

with open(f"{out_dir}/corpus.json", "w", encoding="utf-8") as f:
    json.dump(corpus, f, indent=2, ensure_ascii=False)

with open(f"{out_dir}/queries.json", "w", encoding="utf-8") as f:
    json.dump(queries, f, indent=2, ensure_ascii=False)

print(f"\nHotpotQA saved to {out_dir}/")
print(f"  corpus.json: {len(corpus)} documents")
print(f"  queries.json: {len(queries)} queries")
