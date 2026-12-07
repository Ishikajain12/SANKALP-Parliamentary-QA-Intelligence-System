from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.schemas.search_schema import AskRequest, AskResponse
from app.database.mongodb import get_database
from app.services.ask_service import AskService

router = APIRouter(prefix="/api/v1", tags=["ask"])


def get_ask_service() -> AskService:
    return AskService(get_database())


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, service: AskService = Depends(get_ask_service)) -> AskResponse:
    return AskResponse(query=request.query, **service.ask(request.query))
