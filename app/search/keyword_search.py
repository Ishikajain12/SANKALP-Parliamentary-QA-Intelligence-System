"""Basic MongoDB-backed keyword search. No semantic or AI behavior is included."""
from __future__ import annotations

from typing import Any

from app.database.repositories.search_repository import SearchRepository


class KeywordSearch:
    def __init__(self, repository: SearchRepository) -> None:
        self.repository = repository

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        return self.repository.search(query.strip(), limit)
