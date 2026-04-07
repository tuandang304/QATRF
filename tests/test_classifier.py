import pytest
from qatrf.classifier.query_classifier import QueryClassifier, QueryType


class TestHeuristicClassifier:
    def test_multi_hop_query(self):
        probs = QueryClassifier.heuristic_classify("How did the French Revolution connect to Napoleon?")
        assert probs[QueryType.MULTI_HOP] > probs[QueryType.LEXICAL]
        assert probs[QueryType.MULTI_HOP] > probs[QueryType.SEMANTIC]

    def test_lexical_query(self):
        probs = QueryClassifier.heuristic_classify("Who is the president of France?")
        assert probs[QueryType.LEXICAL] > probs[QueryType.SEMANTIC]

    def test_semantic_query(self):
        probs = QueryClassifier.heuristic_classify("What is the concept of entropy?")
        assert probs[QueryType.SEMANTIC] > probs[QueryType.MULTI_HOP]

    def test_probs_sum_to_one(self):
        probs = QueryClassifier.heuristic_classify("Tell me about machine learning.")
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-6
