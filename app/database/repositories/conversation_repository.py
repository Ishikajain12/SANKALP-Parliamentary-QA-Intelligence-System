from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pymongo.collection import Collection


class ConversationRepository:
    def __init__(self, collection: Collection) -> None:
        self.collection = collection
        self.collection.create_index("conversation_id", unique=True)

    def create(self, conversation: dict[str, Any]) -> dict[str, Any]:
        self.collection.insert_one(conversation)
        return conversation

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        return self.collection.find_one({"conversation_id": conversation_id}, {"_id": 0})

    def update(self, conversation_id: str, context: dict[str, Any], message: dict[str, Any]) -> None:
        self.collection.update_one(
            {"conversation_id": conversation_id},
            {"$set": {"context": context, "updated_at": datetime.now(UTC)}, "$push": {"messages": message}},
        )
