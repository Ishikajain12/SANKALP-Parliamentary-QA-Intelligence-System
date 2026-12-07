from __future__ import annotations

import math
import re

from app.config.settings import settings
from app.llm.answer_generator import AnswerGenerator
from app.llm.client import ConfiguredLLMClient
from app.rag.evidence_builder import Evidence
from app.services.rag_service import RagService


class AskService:
    _QUESTION_NUMBER = re.compile(
        r"\b(?:question\s*(?:no\.?|number)\s*#?\s*|q\s*#?\s*)(\d{2,5})\b", re.I
    )
    _SUBQUESTION = re.compile(r"\(([a-z])\)", re.I)
    _ANSWER_PART = re.compile(
        r"(?ims)^\s*\(([a-z])\)(?:\s*&\s*\(([a-z])\))?\s*:?\s*"
    )
    _ANSWER_END = re.compile(r"(?im)^\s*(?:\*{3,}|annexure\b)")
    _TITLE_TERM = re.compile(r"[a-z0-9]+", re.I)
    _STOP_WORDS = {
        "about", "after", "also", "and", "are", "as", "been", "being", "does",
        "for", "from", "has", "have", "how", "into", "that", "the", "their",
        "these", "this", "those", "what", "when", "which", "with", "would",
    }

    def __init__(self, database, rag_service: RagService | None = None, generator: AnswerGenerator | None = None) -> None:
        self.database = database
        self.rag = rag_service or RagService(database)
        self.generator = generator or AnswerGenerator(
            ConfiguredLLMClient(
                settings.llm_provider,
                settings.llm_model,
                settings.llm_api_key,
                settings.llm_timeout_seconds,
            )
        )

    def ask(self, query: str) -> dict:
        number_match = self._QUESTION_NUMBER.search(query)
        evidence = (
            self._exact_question_evidence(number_match.group(1))
            if number_match
            else self._exact_title_evidence(query)
            or self._question_text_evidence(query)
            or self.rag.retrieve(query)
        )
        evidence = self._select_requested_subquestion(query, evidence)
        if not evidence:
            return {
                "official_answer": None,
                "ai_summary": "No sufficiently relevant official evidence was found.",
                "sources": [],
                "status": "no_evidence",
                "error": None,
            }

        # Keep the generated summary, official answer, and citations tied to
        # the same record. Additional semantic hits are not interchangeable
        # official answers.
        evidence = evidence[:1]
        ai_summary, error = self.generator.generate(query, evidence)
        return {
            "official_answer": evidence[0].answer_text,
            "ai_summary": ai_summary,
            "sources": [self._source(item) for item in evidence],
            "status": "ok" if ai_summary is not None else "llm_unavailable",
            "error": error,
        }

    def _exact_question_evidence(self, number: str) -> list[Evidence]:
        """Use the indexed question number instead of approximate ranking."""
        records = self.database.parliament_questions.find({"question_number": number})
        return self._evidence_from_records(records)

    def _exact_title_evidence(self, query: str) -> list[Evidence]:
        """Prefer a record when the query explicitly contains its official title."""
        query_terms = set(self._TITLE_TERM.findall(query.lower()))
        if not query_terms:
            return []
        matches = []
        for record in self.database.parliament_questions.find({}):
            title = str(record.get("title") or "")
            title_terms = set(self._TITLE_TERM.findall(title.lower()))
            if title_terms and title_terms <= query_terms:
                matches.append((len(title_terms), record))
        if not matches:
            return []
        # Identical titles can belong to different parliamentary questions.
        # Do not choose arbitrarily when the query contains no disambiguator.
        if len(matches) > 1:
            return []
        matches.sort(key=lambda item: item[0], reverse=True)
        return self._evidence_from_records([matches[0][1]])

    def _question_text_evidence(self, query: str) -> list[Evidence]:
        """Match a detailed user question against official question text first."""
        query_terms = self._terms(query)
        if len(query_terms) < 3:
            return []

        records = list(self.database.parliament_questions.find({}))
        document_frequency: dict[str, int] = {}
        record_terms: list[tuple[dict, set[str]]] = []
        for record in records:
            question_terms = self._terms(
                f"{record.get('title') or ''} {record.get('question_text') or ''}"
            )
            record_terms.append((record, question_terms))
            for term in question_terms:
                document_frequency[term] = document_frequency.get(term, 0) + 1

        def weight(term: str) -> float:
            return math.log((len(records) + 1) / (document_frequency.get(term, 0) + 1)) + 1

        query_weight = sum(weight(term) for term in query_terms)
        candidates: list[tuple[float, int, dict]] = []
        for record, question_terms in record_terms:
            overlap = query_terms & question_terms
            if len(overlap) < 3:
                continue
            score = sum(weight(term) for term in overlap) / query_weight
            if score >= 0.25:
                candidates.append((score, len(overlap), record))

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return self._evidence_from_records([candidates[0][2]]) if candidates else []

    @classmethod
    def _terms(cls, text: str) -> set[str]:
        return {
            term
            for term in cls._TITLE_TERM.findall(text.lower())
            if term not in cls._STOP_WORDS and len(term) >= 3
        }

    @staticmethod
    def _evidence_from_records(records) -> list[Evidence]:
        return [
            Evidence(
                record_id=record.get("record_id"),
                question_number=record.get("question_number"),
                title=record.get("title"),
                question_text=record.get("question_text"),
                answer_text=record.get("answer_text"),
                answered_on=record.get("answered_on"),
                source_file=record["source_file"],
                question_pages=record.get("question_pages", []),
                answer_pages=record.get("answer_pages", []),
                keyword_score=0.0,
                semantic_score=0.0,
                hybrid_score=1.0,
            )
            for record in records
        ]

    def _select_requested_subquestion(self, query: str, evidence: list[Evidence]) -> list[Evidence]:
        """Limit official answer and LLM evidence to an explicitly requested part."""
        part_match = self._SUBQUESTION.search(query)
        if not part_match:
            return evidence
        part = part_match.group(1).lower()
        selected: list[Evidence] = []
        for item in evidence:
            answer = self._extract_answer_part(item.answer_text, part)
            if answer is not None:
                selected.append(item.model_copy(update={"answer_text": answer}))
            else:
                selected.append(item)
        return selected

    @classmethod
    def _extract_answer_part(cls, answer: str | None, part: str) -> str | None:
        if not answer:
            return None
        matches = list(cls._ANSWER_PART.finditer(answer))
        for index, match in enumerate(matches):
            labels = {match.group(1).lower()}
            if match.group(2):
                labels.add(match.group(2).lower())
            if part not in labels:
                continue
            end = len(answer)
            if index + 1 < len(matches):
                end = matches[index + 1].start()
            annexure_or_end = cls._ANSWER_END.search(answer, match.end(), end)
            if annexure_or_end:
                end = annexure_or_end.start()
            value = answer[match.start():end].strip()
            return value or None
        return None

    @staticmethod
    def _source(item: Evidence) -> dict:
        return {
            "question_number": item.question_number,
            "answered_on": item.answered_on,
            "source_file": item.source_file,
            "question_pages": item.question_pages,
            "answer_pages": item.answer_pages,
        }
