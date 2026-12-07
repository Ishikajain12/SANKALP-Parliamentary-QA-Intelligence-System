"""Replaceable local embedding-model adapter."""
from __future__ import annotations

from functools import lru_cache
from typing import Protocol

from app.config.settings import settings


class EmbeddingModel(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbeddingModel:
    """Lazy local Sentence Transformers adapter; model download occurs on first use."""

    def __init__(self, model_name: str, local_files_only: bool = True) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._model = None

    def encode(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, local_files_only=self.local_files_only)
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vector.tolist() for vector in vectors]


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformerEmbeddingModel:
    return SentenceTransformerEmbeddingModel(settings.embedding_model)


def get_embedding_generation_model() -> SentenceTransformerEmbeddingModel:
    """Allow the explicit generation command to download a model on first use."""
    return SentenceTransformerEmbeddingModel(settings.embedding_model, local_files_only=False)
