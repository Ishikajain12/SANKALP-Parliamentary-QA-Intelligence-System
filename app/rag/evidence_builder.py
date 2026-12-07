from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    record_id: str | None = None
    question_number: str | None = None
    title: str | None = None
    question_text: str | None = None
    answer_text: str | None = None
    answered_on: str | None = None
    source_file: str
    question_pages: list[int] = Field(default_factory=list)
    answer_pages: list[int] = Field(default_factory=list)
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    hybrid_score: float = 0.0


class EvidenceBuilder:
    def __init__(self, min_score: float) -> None:
        if not 0 <= min_score <= 1:
            raise ValueError("RAG minimum score must be between 0 and 1")
        self.min_score = min_score

    def build(self, records: list[dict[str, Any]], top_k: int) -> list[Evidence]:
        if top_k < 1:
            raise ValueError("RAG top_k must be at least 1")
        return [
            Evidence(
                record_id=record.get("record_id"),
                question_number=record.get("question_number"),
                title=record.get("title"),
                question_text=record.get("question_text"),
                answer_text=record.get("answer_text"),
                answered_on=record.get("answered_on"),
                source_file=record["source_file"],
                question_pages=record.get("question_pages", []),
                answer_pages=record.get("answer_pages", []),
                keyword_score=record.get("keyword_score", 0.0),
                semantic_score=record.get("semantic_score", 0.0),
                hybrid_score=record.get("hybrid_score", 0.0),
            )
            for record in records
            if float(record.get("hybrid_score") or 0.0) >= self.min_score
        ][:top_k]
