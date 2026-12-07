"""Structured, source-traceable extraction of Rajya Sabha Q&A records.

This module deliberately does not correct, summarize, or infer official content.
Every text field comes directly from the text extracted from an official PDF.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re

from app.ingestion.pdf_processor import ExtractedPdf
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Subquestion:
    label: str
    text: str
    pages: list[int]


@dataclass(frozen=True, slots=True)
class Annexure:
    title: str
    text: str
    pages: list[int]


@dataclass(frozen=True, slots=True)
class ParliamentaryQaRecord:
    """A structured record with exact text and page-level provenance."""

    question_number: str | None
    question_title: str | None
    house: str | None
    ministry: str | None
    language: str
    question_type: str | None
    answer_date: str | None
    question_text: str | None
    subquestions: list[Subquestion]
    answer_text: str | None
    minister_name: str | None
    annexures: list[Annexure]
    source_filename: str
    question_pages: list[int]
    answer_pages: list[int]
    minister_pages: list[int]

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready data without changing any official wording."""
        return asdict(self)


class QaExtractor:
    """Extract known Rajya Sabha question-answer layouts without guessing."""

    _QUESTION_NUMBER = re.compile(r"\b(?:STARRED|UNSTARRED)\s+QUESTION\s+NO\.?\s*(\d+)\b", re.I)
    _QUESTION_TYPE = re.compile(r"\b(STARRED|UNSTARRED)\s+QUESTION\b", re.I)
    _ANSWER_DATE = re.compile(
        r"^\s*(?:TO\s+BE\s+)?ANSWERED\s+ON\s*:?\s*(.+?)\s*$", re.I | re.M
    )
    _ANNEXURE = re.compile(r"^\s*ANNEXURE\s*(?:[-–—]\s*)?([IVXLCDM]+)\b", re.I | re.M)
    _PART = re.compile(r"^\s*\(([a-z])\)\s*", re.M)
    _MINISTER_NAME = re.compile(r"^\s*\(([^\n]+)\)\s*$", re.M)

    def extract(self, source: ExtractedPdf) -> ParliamentaryQaRecord:
        """Turn one extracted PDF into one record, warning for unavailable fields."""
        first_page = source.pages[0] if source.pages else ""
        question_number = self._first_group(self._QUESTION_NUMBER, first_page, "question number", source.filename)
        question_type = self._first_group(self._QUESTION_TYPE, first_page, "question type", source.filename)
        house = self._header_line(first_page, "RAJYA SABHA", "house", source.filename)
        ministry = self._line_after_label(first_page, "MINISTRY OF", "ministry", source.filename)
        answer_date = self._first_group(self._ANSWER_DATE, first_page, "answer date", source.filename)

        answer_location = self._find_line(source.pages, re.compile(r"^ANSWER\s*$", re.I | re.M))
        if answer_location is None:
            logger.warning("%s: could not confidently find ANSWER boundary", source.filename)
            return ParliamentaryQaRecord(
                question_number, None, house, ministry, "English", question_type, answer_date,
                None, [], None, None, self._extract_annexures(source), source.filename,
                [], [], [],
            )

        answer_page, answer_start = answer_location
        title = self._title_before_question(source.pages[0], question_number, source.filename)
        question_text, question_pages = self._question_text(source.pages, answer_page, answer_start, question_number)
        subquestions = self._subquestions(question_text, question_pages)
        answer_text, answer_pages, minister_name, minister_pages = self._answer_text(
            source.pages, answer_page, answer_start, source.filename
        )
        return ParliamentaryQaRecord(
            question_number=question_number,
            question_title=title,
            house=house,
            ministry=ministry,
            language="English",
            question_type=question_type,
            answer_date=answer_date,
            question_text=question_text or None,
            subquestions=subquestions,
            answer_text=answer_text or None,
            minister_name=minister_name,
            annexures=self._extract_annexures(source),
            source_filename=source.filename,
            question_pages=question_pages,
            answer_pages=answer_pages,
            minister_pages=minister_pages,
        )

    def _question_text(
        self, pages: tuple[str, ...], answer_page: int, answer_start: int, question_number: str | None
    ) -> tuple[str, list[int]]:
        parts: list[str] = []
        used_pages: list[int] = []
        for page_index in range(answer_page + 1):
            page = pages[page_index]
            text = page[:answer_start] if page_index == answer_page else page
            if page_index == 0:
                match = (
                    self._question_body_start(text, question_number)
                    if question_number is not None else None
                )
                # The question body begins at its printed number; headers stay metadata only.
                if match:
                    text = text[match.start():]
                else:
                    logger.warning("Could not confidently find question body start on page 1")
                    text = ""
            text = text.strip()
            if text:
                parts.append(text)
                used_pages.append(page_index + 1)
        return "\n".join(parts), used_pages

    def _answer_text(
        self, pages: tuple[str, ...], answer_page: int, answer_start: int, filename: str
    ) -> tuple[str, list[int], str | None, list[int]]:
        parts: list[str] = []
        used_pages: list[int] = []
        minister_name: str | None = None
        minister_pages: list[int] = []
        for page_index in range(answer_page, len(pages)):
            page = pages[page_index]
            text = page[answer_start + len("ANSWER"):] if page_index == answer_page else page
            text = self._drop_page_number(text)
            annexure = self._ANNEXURE.search(text)
            if annexure:
                text = text[:annexure.start()]
                stop_after_this_page = True
            else:
                stop_after_this_page = False
            if page_index == answer_page:
                lines = text.strip().splitlines()
                if lines and lines[0].upper().startswith("THE MINISTER"):
                    heading = lines.pop(0)
                    minister_match = self._MINISTER_NAME.match(lines[0]) if lines else None
                    if minister_match:
                        minister_name = minister_match.group(1).strip()
                        minister_pages = [page_index + 1]
                        lines.pop(0)
                    else:
                        logger.warning("%s: minister name was unavailable after %r", filename, heading)
                    text = "\n".join(lines)
                else:
                    logger.warning("%s: minister heading was unavailable after ANSWER", filename)
            text = text.strip()
            if text:
                parts.append(text)
                used_pages.append(page_index + 1)
            if stop_after_this_page:
                break
        return "\n".join(parts), used_pages, minister_name, minister_pages

    def _extract_annexures(self, source: ExtractedPdf) -> list[Annexure]:
        annexures: list[Annexure] = []
        active_title: str | None = None
        active_parts: list[str] = []
        active_pages: list[int] = []
        for page_number, page in enumerate(source.pages, 1):
            page = self._drop_page_number(page)
            match = self._ANNEXURE.search(page)
            if match:
                if active_title is not None:
                    annexures.append(Annexure(active_title, "\n".join(active_parts).strip(), active_pages))
                active_title = f"Annexure-{match.group(1).upper()}"
                active_parts = [page[match.start():].strip()]
                active_pages = [page_number]
            elif active_title is not None:
                active_parts.append(page.strip())
                active_pages.append(page_number)
        if active_title is not None:
            annexures.append(Annexure(active_title, "\n".join(active_parts).strip(), active_pages))
        return annexures

    def _subquestions(self, question_text: str, pages: list[int]) -> list[Subquestion]:
        matches = list(self._PART.finditer(question_text))
        result: list[Subquestion] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(question_text)
            result.append(Subquestion(f"({match.group(1)})", question_text[match.start():end].strip(), pages.copy()))
        return result

    @staticmethod
    def _drop_page_number(text: str) -> str:
        """Exclude a standalone printed page number from derived content fields."""
        return re.sub(r"^\s*\d+\s*\n", "", text, count=1)

    def _title_before_question(self, page: str, number: str | None, filename: str) -> str | None:
        if number is None:
            return None
        header = self._ANSWER_DATE.search(page)
        body = self._question_body_start(page, number)
        if not header or not body:
            logger.warning("%s: question title was unavailable", filename)
            return None
        title = page[header.end():body.start()].strip()
        return title or None

    @staticmethod
    def _question_body_start(page: str, number: str) -> re.Match[str] | None:
        """Find printed question numbers with common punctuation variants."""
        return re.search(
            rf"^\s*{re.escape(number)}(?=\D)(?:\s*\.\s*#?|\s*#)?\s*(?=\S)",
            page,
            re.M,
        )

    @staticmethod
    def _find_line(pages: tuple[str, ...], pattern: re.Pattern[str]) -> tuple[int, int] | None:
        for page_index, page in enumerate(pages):
            match = pattern.search(page)
            if match:
                return page_index, match.start()
        return None

    @staticmethod
    def _first_group(pattern: re.Pattern[str], text: str, field: str, filename: str) -> str | None:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
        logger.warning("%s: %s was unavailable", filename, field)
        return None

    @staticmethod
    def _header_line(text: str, expected: str, field: str, filename: str) -> str | None:
        for line in text.splitlines():
            if line.strip().upper() == expected:
                return line.strip()
        logger.warning("%s: %s was unavailable", filename, field)
        return None

    @staticmethod
    def _line_after_label(text: str, label: str, field: str, filename: str) -> str | None:
        for line in text.splitlines():
            if line.strip().upper().startswith(label):
                return line.strip()
        logger.warning("%s: %s was unavailable", filename, field)
        return None
