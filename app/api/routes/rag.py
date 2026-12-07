from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas.search_schema import EvidenceResponse, RagRequest, RagResponse
from app.database.mongodb import get_database
from app.services.rag_service import RagService

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


def get_rag_service() -> RagService:
    return RagService(get_database())


@router.post("/retrieve", response_model=RagResponse)
def retrieve(request: RagRequest, service: RagService = Depends(get_rag_service)) -> RagResponse:
    evidence = service.retrieve(request.query, request.limit)
    return RagResponse(
        query=request.query,
        evidence=[EvidenceResponse(**item.model_dump()) for item in evidence],
    )
