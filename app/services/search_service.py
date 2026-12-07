from __future__ import annotations

from app.database.repositories.search_repository import SearchRepository
from app.search.keyword_search import KeywordSearch


class SearchService:
    def __init__(self, database) -> None:
        self.searcher = KeywordSearch(SearchRepository(database.parliament_questions))

    def search(self, query: str, limit: int):
        return self.searcher.search(query, limit)
