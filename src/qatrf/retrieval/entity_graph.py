"""Entity-based Graph Retriever.

Builds a bipartite knowledge graph (Document ↔ Entity ↔ Document) using
spaCy NER. Documents sharing named entities are connected, enabling
multi-hop retrieval that finds documents linked through entity chains.

This replaces the cosine-similarity graph which was redundant with the
Dense retriever (both used the same embeddings).
"""
from __future__ import annotations

import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    score: float


class EntityGraphRetriever:
    """Graph retriever using named-entity co-occurrence edges.

    Nodes are of two types:
      - Document nodes (doc_id strings)
      - Entity nodes  (prefixed ``ent:<entity_text>``)

    Edges connect documents to their entities (bipartite), so two documents
    that share an entity are reachable via a 2-hop path.

    Query-time retrieval:
      1. Extract entities from the query via spaCy NER.
      2. Find document nodes linked to those entities (1-hop).
      3. Expand via shared entities to 2-hop neighbor documents.
      4. Score with Personalized PageRank seeded from query entity nodes.
    """

    # Entity labels worth extracting (skip DATE, CARDINAL, ORDINAL, etc.)
    USEFUL_LABELS = {
        "PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "EVENT",
        "WORK_OF_ART", "LAW", "PRODUCT", "LANGUAGE",
    }

    def __init__(self, alpha: float = 0.85, max_hops: int = 2):
        self.alpha = alpha
        self.max_hops = max_hops
        self._graph: nx.DiGraph = nx.DiGraph()
        self._texts: Dict[str, str] = {}
        self._doc_entities: Dict[str, Set[str]] = {}  # doc_id → set of entity keys
        self._nlp = None

    # ── spaCy model ───────────────────────────────────────────────────────

    def _load_nlp(self):
        """Lazy-load spaCy model."""
        if self._nlp is None:
            import spacy
            try:
                self._nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
            except OSError:
                print("  Downloading spaCy model en_core_web_sm...")
                from spacy.cli import download
                download("en_core_web_sm")
                self._nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        return self._nlp

    def _extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """Extract named entities from text.

        Returns:
            List of (entity_text_lower, entity_label) tuples.
        """
        nlp = self._load_nlp()
        doc = nlp(text)
        entities = []
        seen = set()
        for ent in doc.ents:
            if ent.label_ not in self.USEFUL_LABELS:
                continue
            key = ent.text.lower().strip()
            if len(key) < 2 or key in seen:
                continue
            seen.add(key)
            entities.append((key, ent.label_))
        return entities

    def _extract_entities_batch(
        self, texts: List[str], batch_size: int = 512
    ) -> List[List[Tuple[str, str]]]:
        """Batch-extract entities for performance on large corpora."""
        nlp = self._load_nlp()
        results = []
        from tqdm import tqdm

        for doc in tqdm(
            nlp.pipe(texts, batch_size=batch_size, n_process=1),
            total=len(texts),
            desc="  Extracting entities",
            leave=False,
        ):
            entities = []
            seen = set()
            for ent in doc.ents:
                if ent.label_ not in self.USEFUL_LABELS:
                    continue
                key = ent.text.lower().strip()
                if len(key) < 2 or key in seen:
                    continue
                seen.add(key)
                entities.append((key, ent.label_))
            results.append(entities)
        return results

    # ── Graph building ────────────────────────────────────────────────────

    def build_from_entities(
        self,
        doc_ids: List[str],
        texts: List[str],
        titles: Optional[List[str]] = None,
    ) -> None:
        """Build the entity knowledge graph from documents.

        Args:
            doc_ids: Document identifiers.
            texts: Document texts.
            titles: Optional document titles --- used to add title-mention
                edges (doc A mentions doc B's title → strong link).
        """
        n = len(doc_ids)
        assert len(texts) == n

        # Step 1: Add doc nodes
        for doc_id, text in zip(doc_ids, texts):
            self._graph.add_node(doc_id, type="doc")
            self._texts[doc_id] = text

        # Step 2: Extract entities for all docs (batched)
        print(f"  Extracting entities from {n:,} documents...")
        all_entities = self._extract_entities_batch(texts)

        # Count entity frequency for IDF-like weighting
        entity_doc_count: Counter = Counter()
        for ents in all_entities:
            for ent_text, _ in ents:
                entity_doc_count[ent_text] += 1

        # Step 3: Build bipartite edges (doc ↔ entity)
        n_edges = 0
        for doc_id, doc_ents in zip(doc_ids, all_entities):
            ent_keys = set()
            for ent_text, ent_label in doc_ents:
                ent_key = f"ent:{ent_text}"
                ent_keys.add(ent_key)

                if ent_key not in self._graph:
                    self._graph.add_node(ent_key, type="entity", label=ent_label)

                # Weight: inverse document frequency (rarer entities = stronger signal)
                idf = np.log(n / max(entity_doc_count[ent_text], 1))
                weight = max(idf, 0.1)  # floor to avoid zero-weight edges

                self._graph.add_edge(doc_id, ent_key, weight=weight)
                self._graph.add_edge(ent_key, doc_id, weight=weight)
                n_edges += 2

            self._doc_entities[doc_id] = ent_keys

        # Step 4: Title-mention edges (optional, very powerful for HotpotQA)
        n_mention_edges = 0
        if titles is not None:
            title_to_id = {}
            for doc_id, title in zip(doc_ids, titles):
                if title:
                    title_to_id[title.lower().strip()] = doc_id

            for doc_id, text in zip(doc_ids, texts):
                text_lower = text.lower()
                for title_lower, target_id in title_to_id.items():
                    if target_id != doc_id and title_lower in text_lower:
                        self._graph.add_edge(doc_id, target_id, weight=3.0)
                        n_mention_edges += 1

        n_doc_nodes = sum(1 for _, d in self._graph.nodes(data=True) if d.get("type") == "doc")
        n_ent_nodes = sum(1 for _, d in self._graph.nodes(data=True) if d.get("type") == "entity")
        n_isolated_docs = sum(
            1 for doc_id in doc_ids if self._graph.degree(doc_id) == 0
        )

        print(f"  Graph: {n_doc_nodes} doc nodes, {n_ent_nodes} entity nodes")
        print(f"  Edges: {n_edges:,} entity edges + {n_mention_edges:,} title-mention edges")
        print(f"  Isolated docs: {n_isolated_docs} ({n_isolated_docs/max(n,1)*100:.1f}%)")

    # ── Retrieval ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        seed_doc_ids: Optional[List[str]] = None,
        fast: bool = False,
    ) -> List[RetrievedDoc]:
        """Retrieve documents using entity-based graph traversal.

        Args:
            query: The query text — entities are extracted automatically.
            top_k: Number of documents to return.
            seed_doc_ids: Optional fallback seeds if no query entities found.
            fast: Use fast 2-hop neighbor aggregation instead of PageRank.
        """
        if len(self._graph.nodes) == 0:
            return []

        # Extract entities from query
        if not isinstance(query, str):
            print(f"\n[DEBUG] INVALID QUERY TYPE: {type(query)} -> {query}\n")
        query_entities = self._extract_entities(query)
        query_ent_keys = [f"ent:{e[0]}" for e in query_entities]

        # Filter to entities that exist in the graph
        valid_ent_keys = [k for k in query_ent_keys if k in self._graph]

        # If no entities found in graph, fall back to seed docs
        if not valid_ent_keys:
            if seed_doc_ids:
                valid_ent_keys = [sid for sid in seed_doc_ids if sid in self._graph]
            if not valid_ent_keys:
                return []

        if fast:
            return self._retrieve_neighbors(valid_ent_keys, top_k)

        return self._retrieve_pagerank(valid_ent_keys, top_k)

    def _retrieve_pagerank(
        self, seed_keys: List[str], top_k: int
    ) -> List[RetrievedDoc]:
        """Personalized PageRank from seed nodes, return doc nodes only."""
        personalization = {node: 0.0 for node in self._graph.nodes}
        seed_weight = 1.0 / max(len(seed_keys), 1)
        for key in seed_keys:
            if key in personalization:
                personalization[key] = seed_weight

        if all(v == 0.0 for v in personalization.values()):
            return []

        try:
            scores = nx.pagerank(
                self._graph,
                alpha=self.alpha,
                personalization=personalization,
                weight="weight",
                max_iter=100,
            )
        except nx.PowerIterationFailedConvergence:
            scores = nx.pagerank(
                self._graph,
                alpha=self.alpha,
                personalization=personalization,
                weight="weight",
                max_iter=200,
                tol=1e-4,
            )

        # Filter to doc nodes only
        doc_scores = {
            node: score
            for node, score in scores.items()
            if not node.startswith("ent:")
        }

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]

        return [
            RetrievedDoc(
                doc_id=doc_id,
                text=self._texts.get(doc_id, ""),
                score=score,
            )
            for doc_id, score in sorted_docs
        ]

    def _retrieve_neighbors(
        self, seed_keys: List[str], top_k: int
    ) -> List[RetrievedDoc]:
        """Fast 2-hop neighbor aggregation.

        From seed entity nodes:
          - 1-hop: find connected doc nodes
          - 2-hop: from those docs, find shared entities → more docs
        """
        seed_weight = 1.0 / max(len(seed_keys), 1)
        scores: Dict[str, float] = {}

        for seed in seed_keys:
            if seed not in self._graph:
                continue
            for nbr, data in self._graph[seed].items():
                if nbr.startswith("ent:"):
                    continue  # skip entity-to-entity (shouldn't exist but be safe)
                w = data.get("weight", 1.0) * seed_weight * self.alpha
                scores[nbr] = scores.get(nbr, 0.0) + w

                # 2-hop: from doc → entities → more docs
                for nbr2, data2 in self._graph[nbr].items():
                    if nbr2.startswith("ent:"):
                        # 3-hop through another entity
                        for nbr3, data3 in self._graph[nbr2].items():
                            if not nbr3.startswith("ent:") and nbr3 != nbr:
                                w3 = (
                                    data2.get("weight", 1.0)
                                    * data3.get("weight", 1.0)
                                    * seed_weight
                                    * (1.0 - self.alpha)
                                )
                                scores[nbr3] = scores.get(nbr3, 0.0) + w3
                    elif nbr2 != seed:
                        # Direct doc-to-doc edge (title mention)
                        w2 = data2.get("weight", 1.0) * seed_weight * self.alpha
                        scores[nbr2] = scores.get(nbr2, 0.0) + w2

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]
        return [
            RetrievedDoc(
                doc_id=doc_id,
                text=self._texts.get(doc_id, ""),
                score=score,
            )
            for doc_id, score in sorted_docs
        ]

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save graph, texts, and entity mappings to disk."""
        if len(self._graph.nodes) == 0:
            raise RuntimeError("Nothing to save — call build_from_entities() first.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "graph": self._graph,
                    "texts": self._texts,
                    "doc_entities": self._doc_entities,
                },
                f,
            )
        print(f"  EntityGraph saved → {path}")

    def load(self, path: str) -> None:
        """Load a previously saved entity graph."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._graph = state["graph"]
        self._texts = state["texts"]
        self._doc_entities = state.get("doc_entities", {})
        print(f"  EntityGraph loaded ← {path}")

    # ── Compatibility with old GraphRetriever interface ────────────────────

    def build_from_similarity(self, doc_ids, texts, embeddings, **kwargs):
        """Backward-compatible stub — redirects to entity-based building."""
        print("  [WARN] build_from_similarity called on EntityGraphRetriever — "
              "using build_from_entities instead (embeddings ignored).")
        self.build_from_entities(doc_ids, texts)
