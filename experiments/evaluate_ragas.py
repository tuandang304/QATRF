"""QATRF — End-to-End Evaluation using RAGAS.

This script evaluates the end-to-end RAG system quality using LLM-as-a-judge (RAGAS).
It replaces outdated Exact Match / Token F1 metrics with:
- Faithfulness (Did the LLM hallucinate or is it supported by chunks?)
- Answer Relevancy (Did the LLM actually answer the user's question?)
- Context Precision (Did QATRF rank the right chunks at the top?)

Requirements:
  pip install ragas langchain-openai langchain-huggingface

Usage:
  python experiments/evaluate_ragas.py --dataset mini --max-samples 10
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from datasets import Dataset
import numpy as np

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from qatrf.pipeline.generator import LLMGenerator
from qatrf.pipeline.qatrf_pipeline import QATRFPipeline
from run_all import DATA_FILES, load_dataset, load_config, build_or_load_indexes

def evaluate_with_ragas(data_dict, evaluator_model):
    """Run RAGAS evaluation on the provided dataset."""
    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision
        from langchain_openai import ChatOpenAI
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        print("\nERROR: RAGAS requires langchain wrappers. Please run:")
        print("  pip install langchain-openai langchain-huggingface langchain-community")
        sys.exit(1)

    print(f"\n[RAGAS] Setup Evaluator LLM: {evaluator_model}")
    # Wrap the Ollama / OpenAI endpoint using Langchain
    if evaluator_model.startswith("gpt-"):
        # Official OpenAI Integration (Requires OPENAI_API_KEY environment variable)
        evaluator_llm = ChatOpenAI(
            model=evaluator_model,
            temperature=0.0,
            request_timeout=120.0,
            max_retries=5
        )
    else:
        # Local Ollama Proxy
        evaluator_llm = ChatOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model=evaluator_model,
            temperature=0.0,
            request_timeout=1800.0,  # 30 mins timeout for heavy models
            max_retries=10
        )
    
    # Use MiniLM for evaluation embeddings (fast and free)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    dataset = Dataset.from_dict(data_dict)
    
    # Configure Ragas to run completely sequentially to spare the GPU from batch-timeouts
    try:
        from ragas.run_config import RunConfig
        run_config = RunConfig(timeout=1800, max_retries=10, max_workers=1)
    except:
        run_config = None

    print("\n[RAGAS] Starting evaluation (this uses the LLM heavily and may take a while)...")
    if run_config:
        result = evaluate(
            dataset,
            metrics=[context_precision, faithfulness, answer_relevancy],
            llm=evaluator_llm,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
        )
    else:
        result = evaluate(
            dataset,
            metrics=[context_precision, faithfulness, answer_relevancy],
            llm=evaluator_llm,
            embeddings=embeddings,
            raise_exceptions=False,
        )
    
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATA_FILES), default="dev-fullwiki")
    parser.add_argument("--max-samples", type=int, default=20, help="Evaluate on subset (LLM evaluation is slow!)")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--generator-model", default="qwen2.5:7b", help="Model name that writes the answers")
    parser.add_argument("--evaluator-model", default="deepseek-r1:14b", help="Model name that grades the answers (LLM-as-a-judge)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    top_k = cfg["pipeline"]["top_k"]
    cache_dir = f"cache/{args.dataset}"

    print(f"=== QATRF RAGAS Evaluation ===")
    print(f"Dataset   : {args.dataset} (Max: {args.max_samples} queries)")
    print(f"Generator : {args.generator_model}")
    print(f"Evaluator : {args.evaluator_model}\n")

    # 1. Load data
    documents, doc_ids, qas = load_dataset(DATA_FILES[args.dataset], args.max_samples)
    if not qas[0]["has_answer"]:
        print("Error: RAGAS requires a dataset with ground truth answers.")
        sys.exit(1)

    # 2. Build Pipeline
    bm25, dense, graph = build_or_load_indexes(documents, doc_ids, cfg, cache_dir)
    pipeline = QATRFPipeline(
        top_k=top_k, 
        use_heuristic_classifier=False, # Use our new Oracle Trained Classifier
        dense_model=cfg["pipeline"]["dense_model"],
        graph_alpha=cfg["pipeline"]["graph_alpha"]
    )
    pipeline.bm25, pipeline.dense, pipeline.graph = bm25, dense, graph
    pipeline._indexed = True

    # 3. Generate Answers
    generator = LLMGenerator(model=args.generator_model, temperature=0.0)
    
    ragas_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    print("\n[1] Retrieving context & Generating answers...")
    from run_all import tqdm
    for qa in tqdm(qas):
        # Retrieve context via Adaptive QATRF
        ret_result = pipeline.retrieve(qa["query"])
        retrieved_texts = [d["text"] for d in ret_result.retrieved_docs]
        
        # Generator answer
        gen_answer = generator.generate_from_docs(qa["query"], ret_result.retrieved_docs)
        
        ragas_data["question"].append(qa["query"])
        ragas_data["answer"].append(gen_answer)
        ragas_data["contexts"].append(retrieved_texts)
        ragas_data["ground_truth"].append(qa["answer"])

    # 4. Evaluate with RAGAS
    ragas_result = evaluate_with_ragas(ragas_data, args.evaluator_model)
    
    # 5. Output
    print("\n" + "="*50)
    print("           FINAL RAGAS METRICS")
    print("="*50)
    
    df = ragas_result.to_pandas()
    # Find generated metric columns (excluding standard string columns)
    ignore_cols = {"question", "answer", "contexts", "ground_truth", "id", "row_id", "user_input", "reference"}
    metric_cols = [c for c in df.columns if c not in ignore_cols]
    
    scores = {}
    for c in metric_cols:
        try:
            scores[c] = float(df[c].mean())
        except:
            pass

    for metric, score in scores.items():
        print(f"  {metric:<30}: {score:.4f}")
    
    os.makedirs("results", exist_ok=True)
    out_path = f"results/ragas_eval_{args.dataset}_{args.max_samples}.json"
    with open(out_path, "w") as f:
        # Convert df to dict for clean JSON
        json_data = {
            "metrics": scores,
            "queries": df.to_dict(orient="records")
        }
        json.dump(json_data, f, indent=2)
    print(f"\n[DONE] Detailed trace saved to {out_path}")

if __name__ == "__main__":
    main()
