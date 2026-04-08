import pytest
from qatrf.pipeline.context_builder import ContextBuilder


DOCS = [
    {"doc_id": "d0", "text": "Apple was founded by Steve Jobs.", "score": 0.9},
    {"doc_id": "d1", "text": "Microsoft was founded by Bill Gates.", "score": 0.7},
    {"doc_id": "d2", "text": "Google was founded by Larry Page.", "score": 0.5},
]


class TestContextBuilder:
    def setup_method(self):
        self.builder = ContextBuilder()

    def test_build_contains_doc_text(self):
        context = self.builder.build(DOCS)
        assert "Apple was founded by Steve Jobs." in context
        assert "Microsoft was founded by Bill Gates." in context

    def test_build_contains_scores(self):
        context = self.builder.build(DOCS)
        assert "0.900" in context

    def test_graph_facts_appended(self):
        context = self.builder.build(DOCS, graph_facts=["Apple → founded_by → Steve Jobs"])
        assert "Graph facts:" in context
        assert "Apple → founded_by → Steve Jobs" in context

    def test_max_chars_truncates(self):
        builder = ContextBuilder(max_chars=50)
        context = builder.build(DOCS)
        assert len(context) <= 50 + 20  # small slack for header

    def test_empty_docs(self):
        context = self.builder.build([])
        assert context == ""

    def test_build_prompt_contains_question(self):
        prompt = self.builder.build_prompt("Who founded Apple?", DOCS)
        assert "Question: Who founded Apple?" in prompt
        assert "Answer:" in prompt
        assert "Context:" in prompt
