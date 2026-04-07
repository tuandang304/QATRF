from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    score: float


class DenseRetriever:
    """Dense retrieval using sentence-transformers + FAISS."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        encode_batch_size: int = 256,
        fp16: bool = False,
        faiss_use_gpu: bool = False,
    ):
        self.model_name = model_name
        self.encode_batch_size = encode_batch_size
        self.fp16 = fp16
        self.faiss_use_gpu = faiss_use_gpu
        self._model = None
        self._index = None
        self._corpus: List[str] = []
        self._doc_ids: List[str] = []

    def _load_model(self):
        import torch
        from sentence_transformers import SentenceTransformer
        if self._model is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = SentenceTransformer(self.model_name, device=self._device)

    def _encode(self, texts: List[str]) -> np.ndarray:
        import torch
        use_fp16 = self.fp16 and getattr(self, "_device", "cpu") == "cuda"
        with torch.autocast("cuda", enabled=use_fp16):
            emb = self._model.encode(
                texts,
                batch_size=self.encode_batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
        return np.array(emb, dtype=np.float32)

    def index(self, documents: List[str], doc_ids: List[str] | None = None) -> None:
        """Encode documents and build FAISS index."""
        import faiss

        self._load_model()
        self._corpus = documents
        self._doc_ids = doc_ids if doc_ids is not None else [str(i) for i in range(len(documents))]

        embeddings = self._encode(documents)

        dim = embeddings.shape[1]
        cpu_index = faiss.IndexFlatIP(dim)  # inner product == cosine on normalized vecs
        cpu_index.add(embeddings)
        if self.faiss_use_gpu and faiss.get_num_gpus() > 0:
            self._index = faiss.index_cpu_to_all_gpus(cpu_index)
        else:
            self._index = cpu_index

    def save(self, path: str) -> None:
        """Persist the FAISS index and metadata to disk.

        Writes two files:
          - ``<path>.faiss`` — the FAISS index (vectors)
          - ``<path>.pkl``   — corpus texts and doc_ids

        Args:
            path: Base path without extension (e.g. ``cache/dense``).
        """
        import faiss
        if self._index is None:
            raise RuntimeError("Nothing to save — call .index() first.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, f"{path}.faiss")
        with open(f"{path}.pkl", "wb") as f:
            pickle.dump({"corpus": self._corpus, "doc_ids": self._doc_ids}, f)

    def load(self, path: str) -> None:
        """Load a previously saved FAISS index from disk.

        Args:
            path: Base path used in :meth:`save` (without extension).
        """
        import faiss
        self._index = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.pkl", "rb") as f:
            state = pickle.load(f)
        self._corpus  = state["corpus"]
        self._doc_ids = state["doc_ids"]

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievedDoc]:
        """Retrieve top-k documents by semantic similarity."""
        if self._index is None:
            raise RuntimeError("Index not built. Call .index() first.")

        self._load_model()
        q_emb = self._encode([query])

        scores, indices = self._index.search(q_emb, top_k)

        return [
            RetrievedDoc(
                doc_id=self._doc_ids[idx],
                text=self._corpus[idx],
                score=float(scores[0][rank]),
            )
            for rank, idx in enumerate(indices[0])
            if idx < len(self._corpus)
        ]
