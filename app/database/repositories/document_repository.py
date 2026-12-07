from __future__ import annotations

from typing import Any

from pymongo.collection import Collection


class DocumentRepository:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection

    def upsert(self, document: dict[str, Any]) -> str:
        """Insert one document by its immutable source hash, or mark it duplicate."""
        if self.collection.find_one({"file_hash": document["file_hash"]}, {"_id": 1}):
            return "duplicate"
        self.collection.insert_one(document)
        return "inserted"
