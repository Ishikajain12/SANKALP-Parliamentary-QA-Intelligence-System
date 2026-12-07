"""Persistence for derived, non-official embedding data."""
from __future__ import annotations

from typing import Any

from pymongo.collection import Collection


class EmbeddingRepository:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        self.collection.create_index("record_id", unique=True, name="unique_embedding_record")
        self.collection.create_index("model_name", name="embedding_model")

    def get(self, record_id: str) -> dict[str, Any] | None:
        return self.collection.find_one({"record_id": record_id})

    def save(self, embedding_record: dict[str, Any]) -> None:
        self.collection.replace_one(
            {"record_id": embedding_record["record_id"]}, embedding_record, upsert=True
        )

    def for_model(self, model_name: str) -> list[dict[str, Any]]:
        return list(self.collection.find({"model_name": model_name}))
