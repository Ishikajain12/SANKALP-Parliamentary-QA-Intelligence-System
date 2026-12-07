"""Generation of derived embeddings; official question records are never changed."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
from typing import Literal

from pydantic import BaseModel

from app.database.repositories.embedding_repository import EmbeddingRepository
from app.search.embedding_model import EmbeddingModel


class EmbeddingResult(BaseModel):
    question_number: str | None
    status: Literal["generated", "skipped"]


class EmbeddingService:
    def __init__(self, database, model: EmbeddingModel) -> None:
        self.questions = database.parliament_questions
        self.embeddings = EmbeddingRepository(database.document_embeddings)
        self.model = model

    def generate_all(self, rebuild: bool = False) -> list[EmbeddingResult]:
        records = list(self.questions.find({}))
        results: list[EmbeddingResult] = []
        for record in records:
            semantic_text = self.build_semantic_text(record)
            text_hash = hashlib.sha256(semantic_text.encode("utf-8")).hexdigest()
            existing = self.embeddings.get(record["record_id"])
            if not rebuild and existing and existing.get("model_name") == self.model.model_name and existing.get("semantic_text_hash") == text_hash:
                results.append(EmbeddingResult(question_number=record.get("question_number"), status="skipped"))
                continue
            vector = self.model.encode([semantic_text])[0]
            self.embeddings.save({
                "record_id": record["record_id"],
                "model_name": self.model.model_name,
                "semantic_text_hash": text_hash,
                "embedding": vector,
                "dimensions": len(vector),
                "created_at": datetime.now(UTC),
            })
            results.append(EmbeddingResult(question_number=record.get("question_number"), status="generated"))
        return results

    @staticmethod
    def build_semantic_text(record: dict) -> str:
        """Only searchable content is embedded; source metadata and paths are excluded."""
        return "\n\n".join((
            f"Title:\n{record.get('title') or ''}",
            f"Question:\n{record.get('question_text') or ''}",
            f"Answer:\n{record.get('answer_text') or ''}",
        ))
