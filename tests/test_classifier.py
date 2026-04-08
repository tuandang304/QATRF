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


def test_llm_classifier_mock_parsing():
    from qatrf.classifier.query_classifier import LLMQueryClassifier

    class MockMessage:
        def __init__(self, content):
            self.content = content
            
    class MockChoice:
        def __init__(self, content):
            self.message = MockMessage(content)
            
    class MockResponse:
        def __init__(self, content):
            self.choices = [MockChoice(content)]

    class MockCompletions:
        def create(self, **kwargs):
            return MockResponse('{"lexical": 0.8, "semantic": 0.1, "multi_hop": 0.1}')

    class MockChat:
        def __init__(self):
            self.completions = MockCompletions()

    class MockClient:
        def __init__(self):
            self.chat = MockChat()

    classifier = LLMQueryClassifier()
    classifier._client = MockClient()

    probs = classifier.classify("Mock query")
    assert probs["lexical"] == 0.8
    assert probs["semantic"] == 0.1
    assert probs["multi_hop"] == 0.1
