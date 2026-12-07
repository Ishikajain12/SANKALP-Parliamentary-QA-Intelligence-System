from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=5, ge=1, le=50)


class SearchResult(BaseModel):
    question_number: str | None
    title: str | None
    question_text: str | None
    answer_text: str | None
    answered_on: str | None
    source_file: str
    question_pages: list[int]
    answer_pages: list[int]
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


class SemanticSearchResult(SearchResult):
    semantic_score: float


class SemanticSearchResponse(BaseModel):
    query: str
    results: list[SemanticSearchResult]


class HybridSearchResult(SearchResult):
    keyword_score: float
    semantic_score: float
    hybrid_score: float


class HybridSearchResponse(BaseModel):
    query: str
    results: list[HybridSearchResult]


class RagRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    limit: int | None = Field(default=None, ge=1, le=50)


class EvidenceResponse(BaseModel):
    record_id: str | None
    question_number: str | None
    title: str | None
    question_text: str | None
    answer_text: str | None
    answered_on: str | None
    source_file: str
    question_pages: list[int]
    answer_pages: list[int]
    keyword_score: float
    semantic_score: float
    hybrid_score: float


class RagResponse(BaseModel):
    query: str
    evidence: list[EvidenceResponse]


class SourceResponse(BaseModel):
    question_number: str | None
    answered_on: str | None
    source_file: str
    question_pages: list[int]
    answer_pages: list[int]


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    query: str
    official_answer: str | None
    ai_summary: str | None
    sources: list[SourceResponse]
    status: str
    error: str | None = None
    conversation_id: str | None = None


class ConversationAskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class ConversationCreateResponse(BaseModel):
    conversation_id: str
    status: str


class ConversationResponse(BaseModel):
    conversation_id: str
    created_at: str | None = None
    updated_at: str | None = None
    context: dict
    messages: list[dict]
