from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas.search_schema import HybridSearchResponse, HybridSearchResult, SearchRequest
from app.database.mongodb import get_database
from app.services.hybrid_search_service import HybridSearchService

router = APIRouter(prefix="/api/v1/search", tags=["hybrid-search"])


def get_hybrid_search_service() -> HybridSearchService:
    return HybridSearchService(get_database())


@router.post("/hybrid", response_model=HybridSearchResponse)
def hybrid_search(
    request: SearchRequest, service: HybridSearchService = Depends(get_hybrid_search_service)
) -> HybridSearchResponse:
    records = service.search(request.query, request.limit)
    return HybridSearchResponse(
        query=request.query,
        results=[
            HybridSearchResult(
                question_number=record.get("question_number"), title=record.get("title"),
                question_text=record.get("question_text"), answer_text=record.get("answer_text"),
                answered_on=record.get("answered_on"), source_file=record["source_file"],
                question_pages=record.get("question_pages", []), answer_pages=record.get("answer_pages", []),
                keyword_score=record.get("keyword_score", 0.0),
                semantic_score=record.get("semantic_score", 0.0),
                hybrid_score=record.get("hybrid_score", 0.0),
            ) for record in records
        ],
    )
