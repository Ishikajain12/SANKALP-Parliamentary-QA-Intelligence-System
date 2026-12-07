from __future__ import annotations

from datetime import UTC, datetime
import re
from uuid import uuid4

from app.services.ask_service import AskService


class ConversationNotFoundError(LookupError):
    pass


class ConversationService:
    def __init__(self, database, ask_service: AskService | None = None) -> None:
        from app.database.repositories.conversation_repository import ConversationRepository
        self.repository = ConversationRepository(database.conversations)
        self.ask_service = ask_service or AskService(database)

    def create(self) -> dict:
        now = datetime.now(UTC)
        conversation = {
            "conversation_id": str(uuid4()),
            "created_at": now,
            "updated_at": now,
            "context": self._empty_context(),
            "messages": [],
        }
        return self.repository.create(conversation)

    def get(self, conversation_id: str) -> dict:
        conversation = self.repository.get(conversation_id)
        if not conversation:
            raise ConversationNotFoundError(conversation_id)
        return conversation

    def ask(self, conversation_id: str, query: str) -> dict:
        conversation = self.get(conversation_id)
        context = conversation["context"]
        evidence = context.get("last_results", [])
        lowered = query.lower()

        if evidence and ("answer date" in lowered or "date" in lowered) and "what" in lowered:
            result = self._context_answer("The answer date is ", evidence, "answered_on")
        elif evidence and "source" in lowered and ("pdf" in lowered or "file" in lowered):
            result = self._context_answer("The source PDF is ", evidence, "source_file")
        elif evidence and "question number" in lowered:
            result = self._context_answer("The question number is ", evidence, "question_number")
        else:
            enriched = f"{query} {context.get('topic', '')} {' '.join(context.get('entities', []))}".strip()
            result = self.ask_service.ask(enriched)

        new_context = self._build_context(query, result, context)
        timestamp = datetime.now(UTC)
        self.repository.update(
            conversation_id,
            new_context,
            {"role": "user", "content": query, "timestamp": timestamp},
        )
        self.repository.update(
            conversation_id,
            new_context,
            {"role": "assistant", "content": result.get("ai_summary") or result.get("official_answer") or "", "timestamp": timestamp},
        )
        result["conversation_id"] = conversation_id
        return result

    @staticmethod
    def _empty_context() -> dict:
        return {
            "last_query": None, "recent_queries": [], "topic": None, "entities": [],
            "locations": [], "question_numbers": [], "record_ids": [],
            "last_results": [], "last_selected_source": None,
        }

    def _build_context(self, query: str, result: dict, previous: dict) -> dict:
        sources = result.get("sources", [])
        context = dict(previous)
        context["last_query"] = query
        context["recent_queries"] = (previous.get("recent_queries", []) + [query])[-5:]
        context["question_numbers"] = [item.get("question_number") for item in sources if item.get("question_number")]
        context["record_ids"] = []
        context["last_results"] = sources
        context["last_selected_source"] = sources[0] if sources else None
        context["topic"] = query
        context["entities"] = re.findall(r"[A-Za-z][A-Za-z-]{3,}", query)
        return context

    @staticmethod
    def _context_answer(prefix: str, evidence: list[dict], field: str) -> dict:
        value = evidence[0].get(field)
        if not value:
            return {"official_answer": None, "ai_summary": "No sufficiently relevant official evidence was found.",
                    "sources": [], "status": "no_evidence", "error": None}
        return {"official_answer": str(value), "ai_summary": prefix + str(value),
                "sources": evidence, "status": "ok", "error": None}
