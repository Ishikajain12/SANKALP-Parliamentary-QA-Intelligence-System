from __future__ import annotations

from app.config.settings import settings
from app.rag.evidence_builder import Evidence, EvidenceBuilder
from app.services.hybrid_search_service import HybridSearchService


class RagService:
    def __init__(self, database, model=None) -> None:
        self.hybrid_search = HybridSearchService(database, model=model)
        self.builder = EvidenceBuilder(settings.rag_min_score)
        self.top_k = settings.rag_top_k

    def retrieve(self, query: str, limit: int | None = None) -> list[Evidence]:
        query = query.strip()
        if not query:
            return []
        top_k = limit or self.top_k
        records = self.hybrid_search.search(query, top_k)
        return self.builder.build(records, top_k)
