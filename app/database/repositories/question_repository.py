from __future__ import annotations

from typing import Any

from pymongo.collection import Collection


class QuestionRepository:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection

    def upsert(self, record: dict[str, Any]) -> str:
        """Insert or replace the same source question without producing duplicates."""
        existing = self.collection.find_one({"record_id": record["record_id"]}, {"_id": 1})
        if existing:
            self.collection.replace_one({"_id": existing["_id"]}, record)
            return "duplicate"
        self.collection.insert_one(record)
        return "inserted"
