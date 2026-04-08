from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


class AdaptiveFusion(nn.Module):
    """Generates adaptive fusion weights w1, w2, w3 from query type probabilities.

    Architecture: small MLP that maps [p_lex, p_sem, p_multi] → [w_bm25, w_dense, w_graph]
    Weights are softmax-normalized so they sum to 1.
    """

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, type_probs: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
        """
        Args:
            type_probs: Tensor of shape (batch, 3) — [p_lex, p_sem, p_multi]
            temperature: Float, defaults to 0.1 for sharp routing (bypassing noise from weaker retrievers)
        Returns:
            weights: Tensor of shape (batch, 3) — [w_bm25, w_dense, w_graph]
        """
        logits = self.mlp(type_probs)
        return torch.softmax(logits / temperature, dim=-1)

    def save(self, path: str) -> None:
        """Save model weights to disk.

        Args:
            path: File path (e.g. ``checkpoints/adaptive_fusion.pt``).
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "hidden_dim": self.mlp[0].out_features}, path)
        print(f"AdaptiveFusion saved → {path}")

    def load(self, path: str) -> None:
        """Load model weights from disk.

        Args:
            path: File path written by :meth:`save`.
        """
        checkpoint = torch.load(path, map_location="cpu")
        self.load_state_dict(checkpoint["state_dict"])
        self.eval()
        print(f"AdaptiveFusion loaded ← {path}")

    @torch.no_grad()
    def get_weights(self, type_probs: dict[str, float]) -> dict[str, float]:
        """Convert query-type probability dict to fusion weight dict."""
        probs_tensor = torch.tensor(
            [[type_probs["lexical"], type_probs["semantic"], type_probs["multi_hop"]]],
            dtype=torch.float32,
        )
        weights = self.forward(probs_tensor).squeeze(0).cpu().numpy()
        return {"bm25": float(weights[0]), "dense": float(weights[1]), "graph": float(weights[2])}


def fuse_scores(
    bm25_scores: dict[str, float],
    dense_scores: dict[str, float],
    graph_scores: dict[str, float],
    weights: dict[str, float],
) -> dict[str, float]:
    """Linearly combine retrieval scores from the three sources.

    Args:
        bm25_scores:  {doc_id: score}
        dense_scores: {doc_id: score}
        graph_scores: {doc_id: score}
        weights:      {"bm25": w1, "dense": w2, "graph": w3}

    Returns:
        fused_scores: {doc_id: fused_score}
    """
    all_doc_ids = set(bm25_scores) | set(dense_scores) | set(graph_scores)

    # Min-max normalize each score dict independently
    def normalize(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        vals = np.array(list(scores.values()), dtype=float)
        mn, mx = vals.min(), vals.max()
        if mx - mn < 1e-9:
            return {k: 0.0 for k in scores}
        return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}

    bm25_norm = normalize(bm25_scores)
    dense_norm = normalize(dense_scores)
    graph_norm = normalize(graph_scores)

    fused: dict[str, float] = {}
    for doc_id in all_doc_ids:
        fused[doc_id] = (
            weights["bm25"] * bm25_norm.get(doc_id, 0.0)
            + weights["dense"] * dense_norm.get(doc_id, 0.0)
            + weights["graph"] * graph_norm.get(doc_id, 0.0)
        )

    return fused
