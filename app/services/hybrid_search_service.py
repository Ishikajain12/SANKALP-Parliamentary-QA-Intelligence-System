from __future__ import annotations

from app.config.settings import settings
from app.database.repositories.embedding_repository import EmbeddingRepository
from app.database.repositories.search_repository import SearchRepository
from app.search.embedding_model import EmbeddingModel, get_embedding_model
from app.search.hybrid_search import HybridSearch
from app.search.keyword_search import KeywordSearch
from app.search.semantic_search import SemanticSearch


class HybridSearchService:
    def __init__(self, database, model: EmbeddingModel | None = None) -> None:
        keyword_search = KeywordSearch(SearchRepository(database.parliament_questions))
        semantic_search = SemanticSearch(
            database.parliament_questions,
            EmbeddingRepository(database.document_embeddings),
            model or get_embedding_model(),
            settings.semantic_min_score,
        )
        self.searcher = HybridSearch(
            keyword_search,
            semantic_search,
            settings.hybrid_keyword_weight,
            settings.hybrid_semantic_weight,
        )

    def search(self, query: str, limit: int):
        return self.searcher.search(query, limit)
