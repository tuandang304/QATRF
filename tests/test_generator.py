import pytest
from qatrf.pipeline.generator import LLMGenerator


DOCS = [
    {"doc_id": "d0", "text": "Apple was founded by Steve Jobs.", "score": 0.9},
    {"doc_id": "d1", "text": "Microsoft was founded by Bill Gates.", "score": 0.7},
]


class TestLLMGeneratorMock:
    def setup_method(self):
        self.gen = LLMGenerator(mock=True)

    def test_generate_returns_string(self):
        result = self.gen.generate("Some prompt")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_generate_returns_mock_stub(self):
        result = self.gen.generate("Some prompt")
        assert result == "[mock answer]"

    def test_generate_from_docs_returns_string(self):
        result = self.gen.generate_from_docs("Who founded Apple?", DOCS)
        assert isinstance(result, str)

    def test_default_model_is_deepseek(self):
        gen = LLMGenerator()
        assert "deepseek" in gen.model

    def test_default_base_url_is_ollama(self):
        gen = LLMGenerator()
        assert "11434" in gen.base_url

    def test_custom_model_and_url(self):
        gen = LLMGenerator(model="llama3.3:70b", base_url="http://localhost:1234/v1")
        assert gen.model == "llama3.3:70b"
        assert gen.base_url == "http://localhost:1234/v1"
