from __future__ import annotations

from app.config.settings import settings
from app.database.repositories.embedding_repository import EmbeddingRepository
from app.search.embedding_model import EmbeddingModel, get_embedding_model
from app.search.semantic_search import SemanticSearch


class SemanticSearchService:
    def __init__(self, database, model: EmbeddingModel | None = None) -> None:
        self.searcher = SemanticSearch(
            database.parliament_questions,
            EmbeddingRepository(database.document_embeddings),
            model or get_embedding_model(),
            settings.semantic_min_score,
        )

    def search(self, query: str, limit: int):
        return self.searcher.search(query, limit)
