from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas.search_schema import (
    AskResponse, ConversationAskRequest, ConversationCreateResponse, ConversationResponse,
)
from app.database.mongodb import get_database
from app.services.conversation_service import ConversationNotFoundError, ConversationService

router = APIRouter(prefix="/api/v1/conversations", tags=["conversations"])


def get_conversation_service() -> ConversationService:
    return ConversationService(get_database())


@router.post("", response_model=ConversationCreateResponse)
def create_conversation(service: ConversationService = Depends(get_conversation_service)):
    return ConversationCreateResponse(conversation_id=service.create()["conversation_id"], status="created")


@router.get("/{conversation_id}", response_model=ConversationResponse)
def get_conversation(conversation_id: str, service: ConversationService = Depends(get_conversation_service)):
    try:
        value = service.get(conversation_id)
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    for field in ("created_at", "updated_at"):
        if isinstance(value.get(field), datetime):
            value[field] = value[field].isoformat()
    return ConversationResponse(**value)


@router.post("/{conversation_id}/ask", response_model=AskResponse)
def ask_conversation(
    conversation_id: str,
    request: ConversationAskRequest,
    service: ConversationService = Depends(get_conversation_service),
):
    try:
        return AskResponse(query=request.query, **service.ask(conversation_id, request.query))
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
