"""Pluggable embedding backends.

The default backend is a deterministic hashing vectorizer (scikit-learn),
so the skeleton installs and runs in seconds with no model download. Flip
EMBEDDING_BACKEND=sentence-transformers in .env once you want real semantic
embeddings -- the output dimension (384) matches all-MiniLM-L6-v2 exactly,
so the swap never requires a Qdrant schema migration, only a re-embed of
the FAQ corpus (handled automatically on first run against a fresh
collection).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from src.config import EMBEDDING_DIM


class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, EMBEDDING_DIM) float32 array."""


class HashingEmbedder(BaseEmbedder):
    """Default backend: no model download, deterministic, fixed-width output."""

    def __init__(self, n_features: int = EMBEDDING_DIM) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=n_features, alternate_sign=False, norm="l2"
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = self._vectorizer.transform(texts)
        return np.asarray(matrix.todense(), dtype=np.float32)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Real semantic embeddings. Imported lazily so the base install stays light."""

    _model = None

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        if SentenceTransformerEmbedder._model is None:
            from sentence_transformers import SentenceTransformer

            SentenceTransformerEmbedder._model = SentenceTransformer(model_name)
        self._model = SentenceTransformerEmbedder._model

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(backend: str) -> BaseEmbedder:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder()
    return HashingEmbedder()
