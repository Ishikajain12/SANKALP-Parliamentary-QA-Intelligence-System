"""Merge keyword and semantic search results into one transparent ranking."""
from __future__ import annotations

from typing import Any, Protocol


class Searcher(Protocol):
    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        ...


class HybridSearch:
    """Combine scores without mixing incompatible keyword and cosine scales.

    Keyword scores are normalized against the largest keyword score in the
    current result set. Semantic scores are cosine similarities already in the
    normalized range used by SemanticSearch (and are clamped defensively).
    """

    def __init__(self, keyword_search: Searcher, semantic_search: Searcher,
                 keyword_weight: float, semantic_weight: float) -> None:
        if keyword_weight < 0 or semantic_weight < 0 or keyword_weight + semantic_weight <= 0:
            raise ValueError("Hybrid search weights must be non-negative and have a positive sum")
        total = keyword_weight + semantic_weight
        self.keyword_search = keyword_search
        self.semantic_search = semantic_search
        self.keyword_weight = keyword_weight / total
        self.semantic_weight = semantic_weight / total

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []

        keyword_results = self.keyword_search.search(query, limit)
        semantic_results = self.semantic_search.search(query, limit)
        keyword_max = max((float(item.get("score") or 0.0) for item in keyword_results), default=0.0)

        merged: dict[str, dict[str, Any]] = {}
        for item in keyword_results:
            key = self._record_key(item)
            result = merged.setdefault(key, dict(item))
            result["keyword_score"] = float(item.get("score") or 0.0)
        for item in semantic_results:
            key = self._record_key(item)
            result = merged.setdefault(key, dict(item))
            result.update({field: value for field, value in item.items() if field not in {"semantic_score"}})
            result["semantic_score"] = float(item.get("semantic_score") or 0.0)

        for result in merged.values():
            keyword_score = float(result.get("keyword_score") or 0.0)
            semantic_score = max(0.0, min(1.0, float(result.get("semantic_score") or 0.0)))
            normalized_keyword = keyword_score / keyword_max if keyword_max > 0 else 0.0
            result["keyword_score"] = keyword_score
            result["semantic_score"] = semantic_score
            result["hybrid_score"] = (
                self.keyword_weight * normalized_keyword
                + self.semantic_weight * semantic_score
            )

        return sorted(merged.values(), key=lambda item: item["hybrid_score"], reverse=True)[:limit]

    @staticmethod
    def _record_key(record: dict[str, Any]) -> str:
        return str(record.get("record_id") or record.get("question_number") or record.get("_id"))
