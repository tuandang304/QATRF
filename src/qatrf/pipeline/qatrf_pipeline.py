from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from qatrf.classifier.query_classifier import QueryClassifier, LLMQueryClassifier
from qatrf.fusion.adaptive_fusion import AdaptiveFusion, fuse_scores
from qatrf.pipeline.context_builder import ContextBuilder
from qatrf.pipeline.generator import LLMGenerator
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.dense_retriever import DenseRetriever
from qatrf.retrieval.entity_graph import EntityGraphRetriever
from qatrf.retrieval.graph_retriever import GraphRetriever
from qatrf.retrieval.reranker import CrossEncoderReranker


@dataclass
class PipelineResult:
    query: str
    retrieved_docs: List[dict]          # [{doc_id, text, score}]
    fusion_weights: dict[str, float]    # {bm25, dense, graph}
    query_type_probs: dict[str, float]  # {lexical, semantic, multi_hop}
    context: str = ""                   # assembled context string
    prompt: str = ""                    # full LLM-ready prompt
    answer: str = ""                    # generated answer (empty if generation disabled)


class QATRFPipeline:
    """End-to-end Query-Adaptive Triple Retrieval Fusion pipeline.

    Usage::

        pipeline = QATRFPipeline(use_heuristic_classifier=True)
        pipeline.index(documents, doc_ids)
        result = pipeline.retrieve("Who founded Apple?")
    """

    def __init__(
        self,
        top_k: int = 10,
        use_heuristic_classifier: bool = False,
        use_llm_classifier: bool = False,
        encoder_model: str = "bert-base-uncased",
        llm_classifier_model: str = "deepseek-r1:14b",
        dense_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        graph_alpha: float = 0.85,
        use_reranker: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        encode_batch_size: int = 256,
        fp16: bool = False,
        faiss_use_gpu: bool = False,
        config: dict = None,
    ):
        config = config or {}
        self.top_k = top_k
        self.use_heuristic_classifier = use_heuristic_classifier
        self.graph_type = config.get("pipeline", {}).get("graph_type", "entity")

        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(
            model_name=dense_model,
            encode_batch_size=encode_batch_size,
            fp16=fp16,
            faiss_use_gpu=faiss_use_gpu,
        )
        
        if self.graph_type == "entity":
            self.graph = EntityGraphRetriever(alpha=config.get("pipeline", {}).get("graph_alpha", 0.85))
        else:
            self.graph = GraphRetriever(alpha=config.get("pipeline", {}).get("graph_alpha", 0.85))

        self.fusion = AdaptiveFusion(hidden_dim=config.get("fusion", {}).get("hidden_dim", 16))
        self.reranker = CrossEncoderReranker(model_name=reranker_model) if use_reranker else None
        self.context_builder = ContextBuilder()
        self.generator: Optional[LLMGenerator] = None

        if use_llm_classifier:
            self.classifier = LLMQueryClassifier(model=llm_classifier_model)
        elif not use_heuristic_classifier:
            self.classifier = QueryClassifier(model_name=encoder_model)
        else:
            self.classifier = None

        self._indexed = False

    def enable_generation(
        self,
        model: str = LLMGenerator.DEFAULT_MODEL,
        base_url: str = LLMGenerator.DEFAULT_BASE_URL,
        max_tokens: int = 256,
        temperature: float = 0.0,
        mock: bool = False,
    ) -> None:
        """Attach an LLMGenerator so that retrieve() also produces an answer.

        Args:
            model:       Model name as registered in Ollama (e.g. ``deepseek-r1:14b``).
            base_url:    OpenAI-compatible server URL (default: Ollama).
            max_tokens:  Max tokens for the generated answer.
            temperature: Sampling temperature.
            mock:        If True, use a stub generator (no running server required).
        """
        self.generator = LLMGenerator(
            model=model,
            base_url=base_url,
            max_tokens=max_tokens,
            temperature=temperature,
            mock=mock,
        )

    def save_indexes(self, cache_dir: str) -> None:
        """Save all three retrieval indexes to ``cache_dir``.

        Creates:
          - ``<cache_dir>/bm25.pkl``
          - ``<cache_dir>/dense.faiss`` + ``<cache_dir>/dense.pkl``
          - ``<cache_dir>/graph.pkl``

        Args:
            cache_dir: Directory to write cache files into.
        """
        if not self._indexed:
            raise RuntimeError("Pipeline not indexed. Call .index() first.")
        import os
        os.makedirs(cache_dir, exist_ok=True)
        self.bm25.save(f"{cache_dir}/bm25.pkl")
        self.dense.save(f"{cache_dir}/dense")
        self.graph.save(f"{cache_dir}/graph.pkl")
        print(f"Indexes saved to '{cache_dir}/'")

    def load_indexes(self, cache_dir: str) -> None:
        """Load all three retrieval indexes from ``cache_dir``.

        Args:
            cache_dir: Directory written by :meth:`save_indexes`.
        """
        import os
        print("Initializing QA Pipeline...")
        self.bm25.load(f"{cache_dir}/bm25.pkl")
        self.dense.load(f"{cache_dir}/dense")

        if self.graph_type == "entity":
            if os.path.exists(f"{cache_dir}/graph.pkl"):
                self.graph.load(f"{cache_dir}/graph.pkl")
                print("Loaded Entity Graph Retriever")
            else:
                print("Warning: Entity Graph Retriever index not found")
        else:
            if os.path.exists(f"{cache_dir}/graph.pkl"):
                self.graph.load(f"{cache_dir}/graph.pkl")
                print("Loaded Similarity Graph Retriever")
            else:
                print("Warning: Graph index not found")
        
        self._indexed = True
        print(f"Indexes loaded from '{cache_dir}/'")

    def index_or_load(
        self,
        documents: List[str],
        doc_ids: Optional[List[str]] = None,
        cache_dir: str = "cache/indexes",
    ) -> None:
        """Build indexes if no cache exists, otherwise load from disk.

        This is the recommended entry point for repeated runs on the same corpus.

        Args:
            documents: Corpus texts (only used if cache is missing).
            doc_ids:   Corpus IDs  (only used if cache is missing).
            cache_dir: Directory to read/write the index cache.
        """
        import os
        bm25_path  = f"{cache_dir}/bm25.pkl"
        dense_path = f"{cache_dir}/dense.faiss"
        graph_path = f"{cache_dir}/graph.pkl"

        if os.path.exists(bm25_path) and os.path.exists(dense_path) and os.path.exists(graph_path):
            print(f"Cache found at '{cache_dir}/' — loading indexes...")
            self.load_indexes(cache_dir)
        else:
            print(f"No cache at '{cache_dir}/' — building indexes...")
            self.index(documents, doc_ids)
            self.save_indexes(cache_dir)

    def index(self, documents: List[str], doc_ids: Optional[List[str]] = None) -> None:
        """Build all retrieval indexes from a corpus."""
        if doc_ids is None:
            doc_ids = [str(i) for i in range(len(documents))]

        print(f"Indexing {len(documents)} documents...")
        self.bm25.index(documents, doc_ids)
        self.dense.index(documents, doc_ids)

        if self.graph_type == "entity":
            print("Building entity knowledge graph...")
            self.graph.build_from_entities(doc_ids, documents)
        else:
            # Build graph using dense embeddings
            import numpy as np
    
            self.dense._load_model()
            embeddings = self.dense._encode(documents)
            self.graph.build_from_similarity(doc_ids, documents, np.array(embeddings), threshold=0.75)

        self._indexed = True
        print("Indexing complete.")

    def retrieve(self, query: str) -> PipelineResult:
        """Run the full QATRF pipeline for a query."""
        if not self._indexed:
            raise RuntimeError("Pipeline not indexed. Call .index() first.")

        # Step 1: Classify query
        if self.use_heuristic_classifier or self.classifier is None:
            type_probs = QueryClassifier.heuristic_classify(query)
        else:
            type_probs = self.classifier.classify(query)

        # Step 2: Get fusion weights
        weights = self.fusion.get_weights(type_probs)

        # Step 3: Parallel retrieval
        bm25_results = self.bm25.retrieve(query, top_k=self.top_k)
        dense_results = self.dense.retrieve(query, top_k=self.top_k)

        seed_ids = [r.doc_id for r in bm25_results[: max(1, self.top_k // 3)]]
        
        if self.graph_type == "entity":
            # Entity graph takes query directly to extract entities
            graph_results = self.graph.retrieve(query, top_k=self.top_k, seed_doc_ids=seed_ids)
        else:
             # Similarity graph uses seeds
             graph_results = self.graph.retrieve(seed_ids, top_k=self.top_k)

        # Step 4: Fuse scores
        bm25_scores = {r.doc_id: r.score for r in bm25_results}
        dense_scores = {r.doc_id: r.score for r in dense_results}
        graph_scores = {r.doc_id: r.score for r in graph_results}

        fused = fuse_scores(bm25_scores, dense_scores, graph_scores, weights)

        # Step 5: Rank by fused score
        # Collect all texts
        all_texts: dict[str, str] = {}
        for r in bm25_results + dense_results + graph_results:
            all_texts[r.doc_id] = r.text

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[: self.top_k]
        retrieved_docs = [
            {"doc_id": doc_id, "text": all_texts.get(doc_id, ""), "score": score}
            for doc_id, score in ranked
        ]

        # Step 5: Re-rank with cross-encoder (optional)
        if self.reranker is not None:
            retrieved_docs = self.reranker.rerank(query, retrieved_docs, top_k=self.top_k)

        # Step 6: Build context and prompt
        context = self.context_builder.build(retrieved_docs)
        prompt = self.context_builder.build_prompt(query, retrieved_docs)

        # Step 7: Generate answer (optional)
        answer = self.generator.generate(prompt) if self.generator is not None else ""

        return PipelineResult(
            query=query,
            retrieved_docs=retrieved_docs,
            fusion_weights=weights,
            query_type_probs=type_probs,
            context=context,
            prompt=prompt,
            answer=answer,
        )
