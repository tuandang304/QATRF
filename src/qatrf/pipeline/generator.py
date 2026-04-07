from __future__ import annotations

from typing import Optional


class LLMGenerator:
    """Generates answers from a prompt using any OpenAI-compatible local server.

    Designed for Ollama (default) but works with LM Studio, vLLM, or any
    server that exposes an OpenAI-compatible ``/v1/chat/completions`` endpoint.

    To switch models, change ``model`` and ``base_url`` — no code changes needed.

    Usage::

        # Ollama with DeepSeek-R1 14B (default)
        gen = LLMGenerator()
        answer = gen.generate(prompt)

        # Different model
        gen = LLMGenerator(model="llama3.3:70b")
        answer = gen.generate(prompt)

    For offline testing pass ``mock=True`` to get a stub response without
    a running server.
    """

    DEFAULT_MODEL = "deepseek-r1:14b"
    DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        max_tokens: int = 256,
        temperature: float = 0.0,
        mock: bool = False,
    ):
        """
        Args:
            model:       Model name as registered in Ollama (e.g. ``deepseek-r1:14b``).
            base_url:    Base URL of the OpenAI-compatible server.
                         Ollama default: ``http://localhost:11434/v1``.
            max_tokens:  Maximum tokens in the generated answer.
            temperature: Sampling temperature (0 = deterministic).
            mock:        If True, skip the server call and return a stub answer.
                         Useful for unit tests and offline runs.
        """
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.mock = mock
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            # Ollama doesn't require a real API key; use a placeholder.
            self._client = OpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def generate(self, prompt: str) -> str:
        """Generate an answer from a prompt string.

        Args:
            prompt: The full prompt (e.g. from ContextBuilder.build_prompt).

        Returns:
            The generated answer as a string.
        """
        if self.mock:
            return "[mock answer]"

        client = self._get_client()
        response = client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()

    def generate_from_docs(
        self,
        query: str,
        retrieved_docs: list[dict],
        graph_facts: Optional[list[str]] = None,
    ) -> str:
        """Convenience method: build prompt internally then generate.

        Args:
            query:          The user query string.
            retrieved_docs: List of dicts with keys ``doc_id``, ``text``, ``score``.
            graph_facts:    Optional graph-derived facts to append to context.

        Returns:
            The generated answer as a string.
        """
        from qatrf.pipeline.context_builder import ContextBuilder
        prompt = ContextBuilder().build_prompt(query, retrieved_docs, graph_facts)
        return self.generate(prompt)
