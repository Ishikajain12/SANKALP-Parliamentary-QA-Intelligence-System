from __future__ import annotations

from app.llm.client import LLMClient, LLMUnavailableError
from app.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from app.rag.evidence_builder import Evidence


class AnswerGenerator:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def generate(self, query: str, evidence: list[Evidence]) -> tuple[str | None, str | None]:
        if not evidence:
            return "No sufficiently relevant official evidence was found.", None
        try:
            return self.client.generate(SYSTEM_PROMPT, build_user_prompt(query, evidence)), None
        except LLMUnavailableError as exc:
            return None, str(exc)
