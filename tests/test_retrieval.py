import pytest
from qatrf.retrieval.bm25_retriever import BM25Retriever
from qatrf.retrieval.graph_retriever import GraphRetriever
from qatrf.retrieval.reranker import CrossEncoderReranker


CORPUS = [
    "Apple was founded by Steve Jobs and Steve Wozniak.",
    "Microsoft was founded by Bill Gates and Paul Allen.",
    "Google was founded by Larry Page and Sergey Brin.",
    "Amazon was founded by Jeff Bezos.",
]
DOC_IDS = ["d0", "d1", "d2", "d3"]


class TestBM25Retriever:
    def setup_method(self):
        self.retriever = BM25Retriever()
        self.retriever.index(CORPUS, DOC_IDS)

    def test_returns_results(self):
        results = self.retriever.retrieve("Who founded Apple?", top_k=2)
        assert len(results) == 2

    def test_apple_query_top_result(self):
        results = self.retriever.retrieve("Apple Steve Jobs", top_k=1)
        assert results[0].doc_id == "d0"

    def test_scores_non_negative(self):
        results = self.retriever.retrieve("founders", top_k=4)
        assert all(r.score >= 0 for r in results)


class TestGraphRetriever:
    def setup_method(self):
        self.retriever = GraphRetriever()
        for doc_id, text in zip(DOC_IDS, CORPUS):
            self.retriever.add_document(doc_id, text)
        self.retriever.add_edge("d0", "d1", weight=0.5)
        self.retriever.add_edge("d1", "d2", weight=0.5)

    def test_returns_results_from_seed(self):
        results = self.retriever.retrieve(seed_doc_ids=["d0"], top_k=3)
        assert len(results) >= 1

    def test_empty_seed_returns_empty(self):
        results = self.retriever.retrieve(seed_doc_ids=["nonexistent"], top_k=5)
        assert results == []


class TestCrossEncoderReranker:
    DOCS = [
        {"doc_id": "d0", "text": "Apple was founded by Steve Jobs and Steve Wozniak.", "score": 0.5},
        {"doc_id": "d1", "text": "Microsoft was founded by Bill Gates and Paul Allen.", "score": 0.4},
        {"doc_id": "d2", "text": "Google was founded by Larry Page and Sergey Brin.", "score": 0.3},
    ]

    def setup_method(self):
        self.reranker = CrossEncoderReranker()

    def test_returns_all_docs_by_default(self):
        result = self.reranker.rerank("Who founded Apple?", self.DOCS)
        assert len(result) == len(self.DOCS)

    def test_top_k_truncates(self):
        result = self.reranker.rerank("Who founded Apple?", self.DOCS, top_k=2)
        assert len(result) == 2

    def test_sorted_descending(self):
        result = self.reranker.rerank("Who founded Apple?", self.DOCS)
        scores = [r["score"] for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_apple_query_top_result(self):
        result = self.reranker.rerank("Who founded Apple?", self.DOCS, top_k=1)
        assert result[0]["doc_id"] == "d0"

    def test_empty_input(self):
        result = self.reranker.rerank("query", [])
        assert result == []
