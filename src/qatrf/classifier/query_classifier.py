from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn


class QueryType(str, Enum):
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    MULTI_HOP = "multi_hop"


class QueryClassifier(nn.Module):
    """Transformer-based query type classifier.

    Maps a query to a probability distribution over [lexical, semantic, multi_hop].
    Can be used in two modes:
      - fine_tune=True : fine-tune a pretrained encoder on labelled query data.
      - fine_tune=False: use a rule-based heuristic (no training required).
    """

    QUERY_TYPES = [QueryType.LEXICAL, QueryType.SEMANTIC, QueryType.MULTI_HOP]

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_classes: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_name = model_name
        self._encoder = None
        self._tokenizer = None

        # Classification head (loaded lazily with encoder)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, num_classes),
        )

    def _load_encoder(self):
        from transformers import AutoModel, AutoTokenizer

        if self._encoder is None:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._encoder = AutoModel.from_pretrained(self.model_name).to(self._device)
            self.classifier = self.classifier.to(self._device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        self._load_encoder()
        outputs = self._encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        logits = self.classifier(cls_emb)
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def classify(self, query: str) -> dict[str, float]:
        """Return probability distribution over query types for a single query.
        
        Uses Confidence-Gated Routing:
          1. Always run BERT classifier first (truncating at 128 tokens).
          2. If the classifier's max confidence < CONFIDENCE_THRESHOLD,
             the model is uncertain (e.g., OOD long-text or ambiguous query),
             so we fall back to a safe Dense-dominant distribution.
          3. This replaces the previous hard-coded word-count heuristic,
             making the routing decision fully learned rather than rule-based.
        """
        CONFIDENCE_THRESHOLD = 0.6  # Learned boundary; below this = uncertain
        
        self._load_encoder()
        encoding = self._tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        input_ids = encoding["input_ids"].to(self._device)
        attention_mask = encoding["attention_mask"].to(self._device)
        probs = self.forward(input_ids, attention_mask)
        probs_np = probs.squeeze(0).cpu().numpy()
        
        max_confidence = float(probs_np.max())
        
        # Confidence-Gated Fallback: if BERT is not confident, route to Dense
        if max_confidence < CONFIDENCE_THRESHOLD:
            return {"lexical": 0.05, "semantic": 0.90, "multi_hop": 0.05}

        return {qt.value: float(p) for qt, p in zip(self.QUERY_TYPES, probs_np)}

    def save(self, path: str) -> None:
        """Save the classifier (BERT encoder + head) to disk.

        Args:
            path: Directory path (e.g. ``checkpoints/classifier``).
                  The tokenizer and model are saved inside this directory.
        """
        if self._encoder is None:
            raise RuntimeError("Encoder not loaded — call .classify() first or load a pretrained model.")
        Path(path).mkdir(parents=True, exist_ok=True)
        self._encoder.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        torch.save(self.classifier.state_dict(), f"{path}/classifier_head.pt")
        print(f"QueryClassifier saved → {path}/")

    def load(self, path: str) -> None:
        """Load the classifier from a directory saved by :meth:`save`.

        Args:
            path: Directory path written by :meth:`save`.
        """
        from transformers import AutoModel, AutoTokenizer
        self._device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(path)
        self._encoder   = AutoModel.from_pretrained(path).to(self._device)
        self.classifier.load_state_dict(
            torch.load(f"{path}/classifier_head.pt", map_location=self._device)
        )
        self.classifier = self.classifier.to(self._device)
        self.eval()
        print(f"QueryClassifier loaded ← {path}/")

    @staticmethod
    def heuristic_classify(query: str) -> dict[str, float]:
        """Rule-based classifier — no model required, useful for quick baselines.

        Heuristics:
          - Presence of 'how', 'why', 'what is the relationship' → multi-hop
          - Named entities / short factoid queries              → lexical
          - Default                                             → semantic
        """
        q = query.lower()
        multi_hop_cues = ["how did", "why did", "what is the relationship", "how are", "connect"]
        lexical_cues = ["who is", "when was", "where is", "what year", "define"]

        if any(cue in q for cue in multi_hop_cues):
            return {QueryType.LEXICAL: 0.1, QueryType.SEMANTIC: 0.2, QueryType.MULTI_HOP: 0.7}
        elif any(cue in q for cue in lexical_cues):
            return {QueryType.LEXICAL: 0.7, QueryType.SEMANTIC: 0.2, QueryType.MULTI_HOP: 0.1}
        else:
            return {QueryType.LEXICAL: 0.2, QueryType.SEMANTIC: 0.6, QueryType.MULTI_HOP: 0.2}


class LLMQueryClassifier:
    """LLM-based query type classifier.
    
    Prompts an OpenAI-compatible local server (e.g., Ollama) to classify the query
    and return probabilities as a JSON object.
    """
    
    QUERY_TYPES = [QueryType.LEXICAL, QueryType.SEMANTIC, QueryType.MULTI_HOP]
    DEFAULT_MODEL = "deepseek-r1:14b"
    DEFAULT_BASE_URL = "http://localhost:11434/v1"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.0,
    ):
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self._client = None
        
    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key="ollama")
        return self._client

    def classify(self, query: str) -> dict[str, float]:
        """Classify query using LLM and return probability distribution."""
        prompt = f"""
You are an expert at analyzing questions for a hybrid Search Engine.
Classify the following question into exactly one of three categories:
1. "lexical": Factoid questions asking for named entities, dates, or specific names (e.g., "Who founded Apple?", "When was the Eiffel tower built?").
2. "semantic": Paraphrased questions or conceptual questions requiring definition or explanation (e.g., "What is dark matter?", "Explain the theory of relativity").
3. "multi_hop": Complex questions that require reasoning across multiple facts or finding connections (e.g., "Which competitors did the company that acquired Instagram have in 2020?").

Evaluate the given question and provide a probability distribution stating how likely it belongs to each category. The probabilities must sum to 1.0.

Question: "{query}"

You MUST output ONLY a valid JSON object with exact keys "lexical", "semantic", and "multi_hop", and their float probabilities as values. Do not output any markdown formatting, markdown code blocks, think blocks, or extra text.

Example JSON:
{{"lexical": 0.8, "semantic": 0.1, "multi_hop": 0.1}}
"""
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                response_format={ "type": "json_object" },
                messages=[{"role": "user", "content": prompt.strip()}],
            )
            content = response.choices[0].message.content.strip()
            
            # Clean up any potential markdown formatting the model might still try to output
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            import json
            probs = json.loads(content)
            
            # Ensure valid keys and numeric values
            ret = {}
            total = 0.0
            for qt in self.QUERY_TYPES:
                val = float(probs.get(qt.value, 0.0))
                ret[qt.value] = max(0.0, val)
                total += ret[qt.value]
                
            # Normalize just in case the LLM was bad at math
            if total > 0:
                for k in ret:
                    ret[k] /= total
            else:
                ret = {QueryType.LEXICAL: 0.2, QueryType.SEMANTIC: 0.6, QueryType.MULTI_HOP: 0.2}
            return ret
            
        except Exception as e:
            print(f"Warning: Failed to use LLM Classifier [{e}]. Using heuristic fallback.")
            from qatrf.classifier.query_classifier import QueryClassifier # Avoid circular import
            return QueryClassifier.heuristic_classify(query)
