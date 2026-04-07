from __future__ import annotations

from typing import List

from qatrf.retrieval.dense_retriever import RetrievedDoc


class CrossEncoderReranker:
    """Re-ranks retrieved documents using a cross-encoder model.

    The cross-encoder scores each (query, document) pair jointly, giving more
    accurate relevance estimates than bi-encoder similarity at the cost of speed.
    Intended to be applied on top-k candidates from the hybrid fusion step.

    Usage::

        reranker = CrossEncoderReranker()
        reranked = reranker.rerank("Who founded Apple?", docs, top_k=5)
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _load_model(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder
        if self._model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = CrossEncoder(self.model_name, device=device)

    def rerank(
        self, query: str, docs: List[dict], top_k: int | None = None
    ) -> List[dict]:
        """Re-rank docs by cross-encoder relevance score.

        Args:
            query:  The input query string.
            docs:   List of dicts with keys ``doc_id``, ``text``, ``score``
                    (as returned by QATRFPipeline.retrieve).
            top_k:  If set, return only the top-k results after re-ranking.
                    Defaults to returning all docs.

        Returns:
            List of dicts with same keys, ``score`` replaced by cross-encoder
            score, sorted descending.
        """
        if not docs:
            return docs

        self._load_model()

        pairs = [(query, doc["text"]) for doc in docs]
        ce_scores = self._model.predict(pairs)

        reranked = [
            {"doc_id": doc["doc_id"], "text": doc["text"], "score": float(score)}
            for doc, score in zip(docs, ce_scores)
        ]
        reranked.sort(key=lambda x: x["score"], reverse=True)

        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked
