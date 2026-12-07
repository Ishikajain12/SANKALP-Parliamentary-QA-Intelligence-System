from __future__ import annotations

import re
from typing import Any

from pymongo.collection import Collection


class SearchRepository:
    """Mongo text search, with a small compatibility fallback for test databases."""

    _STOP_WORDS = {"about", "and", "are", "been", "for", "from", "has", "have", "is", "of", "the", "to", "what", "with"}

    def __init__(self, collection: Collection) -> None:
        self.collection = collection

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        try:
            return list(
                self.collection.find(
                    {"$text": {"$search": query}}, {"score": {"$meta": "textScore"}}
                ).sort([("score", {"$meta": "textScore"})]).limit(limit)
            )
        except Exception:
            return self._fallback_search(query, limit)

    def _fallback_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        terms = [term for term in re.findall(r"[a-z0-9]+", query.lower()) if term not in self._STOP_WORDS]
        if not terms:
            return []
        results: list[dict[str, Any]] = []
        for record in self.collection.find({}):
            title = str(record.get("title") or "").lower()
            question = str(record.get("question_text") or "").lower()
            answer = str(record.get("answer_text") or "").lower()
            number = str(record.get("question_number") or "").lower()
            score = sum(
                4 if term in title else 3 if term in number else 2 if term in question else 1
                for term in terms if term in f"{title} {question} {answer} {number}"
            )
            if score:
                record["score"] = float(score)
                results.append(record)
        return sorted(results, key=lambda value: value["score"], reverse=True)[:limit]
