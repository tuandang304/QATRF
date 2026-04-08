from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    score: float


class BM25Retriever:
    """Lexical retrieval using BM25Okapi."""

    def __init__(self, tokenizer=str.split):
        self.tokenizer = tokenizer
        self._corpus: List[str] = []
        self._doc_ids: List[str] = []
        self._bm25: BM25Okapi | None = None

    def index(self, documents: List[str], doc_ids: List[str] | None = None) -> None:
        """Build BM25 index from a list of document strings."""
        self._corpus = documents
        self._doc_ids = doc_ids if doc_ids is not None else [str(i) for i in range(len(documents))]
        tokenized = [self.tokenizer(doc.lower()) for doc in documents]
        self._bm25 = BM25Okapi(tokenized)

    def save(self, path: str) -> None:
        """Persist the BM25 index to disk.

        Args:
            path: File path (e.g. ``cache/bm25.pkl``). Parent dirs are created automatically.
        """
        if self._bm25 is None:
            raise RuntimeError("Nothing to save — call .index() first.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"bm25": self._bm25, "corpus": self._corpus, "doc_ids": self._doc_ids}, f
            )

    def load(self, path: str) -> None:
        """Load a previously saved BM25 index from disk.

        Args:
            path: File path written by :meth:`save`.
        """
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._bm25    = state["bm25"]
        self._corpus  = state["corpus"]
        self._doc_ids = state["doc_ids"]

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDoc]:
        """Retrieve top-k documents for a query."""
        if self._bm25 is None:
            raise RuntimeError("Index not built. Call .index() first.")

        tokens = self.tokenizer(query.lower())
        scores = self._bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [
            RetrievedDoc(
                doc_id=self._doc_ids[i],
                text=self._corpus[i],
                score=float(scores[i]),
            )
            for i in top_indices
        ]
