"""Application-side cosine similarity over locally generated embeddings."""
from __future__ import annotations

from typing import Any

from app.database.repositories.embedding_repository import EmbeddingRepository
from app.search.embedding_model import EmbeddingModel


class SemanticSearch:
    def __init__(self, questions, embeddings: EmbeddingRepository, model: EmbeddingModel, min_score: float) -> None:
        self.questions = questions
        self.embeddings = embeddings
        self.model = model
        self.min_score = min_score

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        query_vector = self.model.encode([query.strip()])[0]
        candidates = self.embeddings.for_model(self.model.model_name)
        ranked = [
            (self._cosine_similarity(query_vector, item["embedding"]), item["record_id"])
            for item in candidates
            if len(item.get("embedding", [])) == len(query_vector)
        ]
        ranked = [(score, record_id) for score, record_id in ranked if score >= self.min_score]
        ranked.sort(reverse=True)
        questions = {
            item["record_id"]: item
            for item in self.questions.find({"record_id": {"$in": [record_id for _, record_id in ranked]}})
        }
        results: list[dict[str, Any]] = []
        for score, record_id in ranked[:limit]:
            record = questions.get(record_id)
            if record:
                record["semantic_score"] = score
                results.append(record)
        return results

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        """Dot product of normalized vectors; normalization is also handled defensively."""
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = sum(a * a for a in left) ** 0.5
        right_norm = sum(b * b for b in right) ** 0.5
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0
