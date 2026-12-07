from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas.search_schema import SemanticSearchResponse, SemanticSearchResult, SearchRequest
from app.database.mongodb import get_database
from app.services.semantic_search_service import SemanticSearchService

router = APIRouter(prefix="/api/v1/search", tags=["semantic-search"])


def get_semantic_search_service() -> SemanticSearchService:
    return SemanticSearchService(get_database())


@router.post("/semantic", response_model=SemanticSearchResponse)
def semantic_search(
    request: SearchRequest, service: SemanticSearchService = Depends(get_semantic_search_service)
) -> SemanticSearchResponse:
    records = service.search(request.query, request.limit)
    return SemanticSearchResponse(
        query=request.query,
        results=[
            SemanticSearchResult(
                question_number=record.get("question_number"), title=record.get("title"),
                question_text=record.get("question_text"), answer_text=record.get("answer_text"),
                answered_on=record.get("answered_on"), source_file=record["source_file"],
                question_pages=record.get("question_pages", []), answer_pages=record.get("answer_pages", []),
                semantic_score=record["semantic_score"],
            ) for record in records
        ],
    )
