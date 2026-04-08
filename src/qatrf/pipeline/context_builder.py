from __future__ import annotations

from typing import List, Optional


class ContextBuilder:
    """Assembles retrieved documents and graph facts into a prompt context string.

    Usage::

        builder = ContextBuilder(max_chars=3000)
        context = builder.build(query, retrieved_docs, graph_facts)
        prompt  = builder.build_prompt(query, retrieved_docs, graph_facts)
    """

    def __init__(self, max_chars: int = 4000, doc_separator: str = "\n\n"):
        """
        Args:
            max_chars:      Hard character budget for the context block (excludes
                            the query line). Truncates documents that exceed it.
            doc_separator:  String placed between documents in the context.
        """
        self.max_chars = max_chars
        self.doc_separator = doc_separator

    def build(
        self,
        retrieved_docs: List[dict],
        graph_facts: Optional[List[str]] = None,
    ) -> str:
        """Build the context string from retrieved docs and optional graph facts.

        Args:
            retrieved_docs: List of dicts with keys ``doc_id``, ``text``, ``score``.
            graph_facts:    Optional list of free-text facts derived from the graph
                            (e.g. entity-relation-entity triples or path summaries).

        Returns:
            A single context string ready to be inserted into a prompt.
        """
        sections: List[str] = []
        chars_used = 0

        # --- Retrieved passages ---
        for i, doc in enumerate(retrieved_docs, start=1):
            header = f"[{i}] (score={doc['score']:.3f})"
            text = doc["text"].strip()
            chunk = f"{header}\n{text}"

            if chars_used + len(chunk) > self.max_chars:
                remaining = self.max_chars - chars_used
                if remaining > len(header) + 20:
                    chunk = f"{header}\n{text[:remaining - len(header) - 1]}"
                    sections.append(chunk)
                break

            sections.append(chunk)
            chars_used += len(chunk)

        context = self.doc_separator.join(sections)

        # --- Graph facts (appended after passages if budget allows) ---
        if graph_facts:
            facts_block = "Graph facts:\n" + "\n".join(f"- {f}" for f in graph_facts)
            if chars_used + len(facts_block) <= self.max_chars:
                context = context + self.doc_separator + facts_block

        return context

    def build_prompt(
        self,
        query: str,
        retrieved_docs: List[dict],
        graph_facts: Optional[List[str]] = None,
    ) -> str:
        """Build a full LLM prompt from the query and retrieved context.

        Args:
            query:          The user query string.
            retrieved_docs: List of dicts with keys ``doc_id``, ``text``, ``score``.
            graph_facts:    Optional graph-derived facts.

        Returns:
            A complete prompt string ready to be sent to an LLM.
        """
        context = self.build(retrieved_docs, graph_facts)
        return (
            f"Answer the question strictly based on the context below.\n"
            f"CRITICAL INSTRUCTION: You must extract and write EXACTLY the answer string. Do not write full sentences, do not explain. Use maximum 5 words.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
