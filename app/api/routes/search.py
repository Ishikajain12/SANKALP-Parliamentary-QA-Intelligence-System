from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas.search_schema import SearchRequest, SearchResponse, SearchResult
from app.database.mongodb import get_database
from app.services.search_service import SearchService

router = APIRouter(prefix="/api/v1", tags=["search"])


def get_search_service() -> SearchService:
    return SearchService(get_database())


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, service: SearchService = Depends(get_search_service)) -> SearchResponse:
    records = service.search(request.query, request.limit)
    return SearchResponse(
        query=request.query,
        results=[
            SearchResult(
                question_number=record.get("question_number"), title=record.get("title"),
                question_text=record.get("question_text"), answer_text=record.get("answer_text"),
                answered_on=record.get("answered_on"), source_file=record["source_file"],
                question_pages=record.get("question_pages", []), answer_pages=record.get("answer_pages", []),
                score=record.get("score"),
            ) for record in records
        ],
    )
