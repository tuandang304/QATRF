from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    score: float


class GraphRetriever:
    """Graph-based retrieval using personalized PageRank over a document graph.

    Nodes  = documents (identified by doc_id).
    Edges  = semantic or co-citation relationships (added via add_edge).
    """

    def __init__(self, alpha: float = 0.85, max_hops: int = 2):
        """
        Args:
            alpha: Damping factor for personalized PageRank.
            max_hops: Maximum expansion depth from seed nodes.
        """
        self.alpha = alpha
        self.max_hops = max_hops
        self._graph: nx.DiGraph = nx.DiGraph()
        self._texts: Dict[str, str] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        self._graph.add_node(doc_id)
        self._texts[doc_id] = text

    def add_edge(self, src_id: str, dst_id: str, weight: float = 1.0) -> None:
        self._graph.add_edge(src_id, dst_id, weight=weight)

    def build_from_similarity(
        self,
        doc_ids: List[str],
        texts: List[str],
        embeddings: np.ndarray,
        threshold: float = 0.75,
        batch_size: int = 512,
    ) -> None:
        """Auto-build graph edges from cosine similarity between document embeddings.

        Uses batched computation to avoid materializing the full N×N matrix —
        required for large corpora (e.g. 899k docs would need ~2.94 TiB otherwise).
        Only rows of the similarity matrix above ``threshold`` are retained.
        """
        for doc_id, text in zip(doc_ids, texts):
            self.add_document(doc_id, text)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normed = (embeddings / (norms + 1e-9)).astype(np.float32)
        n = len(doc_ids)

        from tqdm import tqdm
        for start in tqdm(range(0, n, batch_size), desc="  Building graph edges", leave=False):
            end = min(start + batch_size, n)
            # sim_batch: [batch_size, n] — only this slice is in memory at once
            sim_batch = normed[start:end] @ normed.T
            rows, cols = np.where(sim_batch >= threshold)
            for local_i, j in zip(rows, cols):
                i = start + local_i
                if i != j:
                    self.add_edge(doc_ids[i], doc_ids[j], weight=float(sim_batch[local_i, j]))

    def save(self, path: str) -> None:
        """Persist the graph and document texts to disk.

        Args:
            path: File path (e.g. ``cache/graph.pkl``). Parent dirs are created automatically.
        """
        if len(self._graph.nodes) == 0:
            raise RuntimeError("Nothing to save — call .build_from_similarity() or add_edge() first.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"graph": self._graph, "texts": self._texts}, f)

    def load(self, path: str) -> None:
        """Load a previously saved graph from disk.

        Args:
            path: File path written by :meth:`save`.
        """
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._graph = state["graph"]
        self._texts = state["texts"]

    def retrieve(
        self,
        seed_doc_ids: List[str],
        top_k: int = 10,
        fast: bool = False,
    ) -> List[RetrievedDoc]:
        """Retrieve top-k documents from seed nodes.

        Args:
            seed_doc_ids: Starting node IDs for graph traversal.
            top_k: Number of documents to return.
            fast: If True, use 2-hop neighbor aggregation instead of full
                personalized PageRank.  ~1000x faster on large graphs; suitable
                for training where exact PageRank is not required.
        """
        if len(self._graph.nodes) == 0:
            return []

        if fast:
            return self._retrieve_neighbors(seed_doc_ids, top_k)

        # Personalization vector: uniform over seeds
        personalization = {node: 0.0 for node in self._graph.nodes}
        for doc_id in seed_doc_ids:
            if doc_id in personalization:
                personalization[doc_id] = 1.0 / max(len(seed_doc_ids), 1)

        if all(v == 0.0 for v in personalization.values()):
            return []

        scores = nx.pagerank(
            self._graph,
            alpha=self.alpha,
            personalization=personalization,
            weight="weight",
        )

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            RetrievedDoc(
                doc_id=doc_id,
                text=self._texts.get(doc_id, ""),
                score=score,
            )
            for doc_id, score in sorted_docs
        ]

    def _retrieve_neighbors(
        self,
        seed_doc_ids: List[str],
        top_k: int = 10,
    ) -> List[RetrievedDoc]:
        """Fast 2-hop neighbor aggregation — O(seeds × avg_degree) vs O(|V| × iters).

        Accumulates weighted edge scores from 1-hop and 2-hop neighbors of seeds.
        1-hop neighbors get full weight; 2-hop get (1 - alpha)-discounted weight.
        """
        seed_weight = 1.0 / max(len(seed_doc_ids), 1)
        scores: Dict[str, float] = {}

        for seed in seed_doc_ids:
            if seed not in self._graph:
                continue
            for nbr, data in self._graph[seed].items():
                w = data.get("weight", 1.0) * seed_weight * self.alpha
                scores[nbr] = scores.get(nbr, 0.0) + w
                # 2-hop
                for nbr2, data2 in self._graph[nbr].items():
                    w2 = data2.get("weight", 1.0) * seed_weight * (1.0 - self.alpha)
                    scores[nbr2] = scores.get(nbr2, 0.0) + w2

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RetrievedDoc(
                doc_id=doc_id,
                text=self._texts.get(doc_id, ""),
                score=score,
            )
            for doc_id, score in sorted_docs
        ]
