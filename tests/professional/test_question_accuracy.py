from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

import mongomock
import pytest

from app.ingestion.ingestion_service import IngestionService
from app.llm.answer_generator import AnswerGenerator
from app.services.ask_service import AskService
from app.services.rag_service import RagService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
JSON_DIR = PROJECT_ROOT / "data" / "processed" / "json"
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw" / "pdfs"


class ZeroEmbeddingModel:
    """Keep this accuracy suite deterministic and independent of model downloads."""

    model_name = "professional-accuracy-test-model"

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0] for _ in texts]


class RecordingLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Test summary generated from supplied official evidence."


def _load_records() -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(JSON_DIR.glob("*.json"))
    ]


def _answer_part(answer: str | None, part: str) -> str | None:
    return AskService._extract_answer_part(answer, part)


def _build_exact_cases(records: list[dict]) -> list[tuple[str, str, tuple[str, ...], tuple[str, ...]]]:
    grouped: defaultdict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("question_number"):
            grouped[str(record["question_number"])].append(record)
    return [
        (
            f"question no {number}",
            number,
            tuple(record["answer_text"] for record in group if record.get("answer_text")),
            tuple(record["source_filename"] for record in group),
        )
        for number, group in sorted(grouped.items(), key=lambda item: int(item[0]))
        if all(record.get("answer_text") for record in group)
    ]


def _build_subquestion_cases(
    records: list[dict],
) -> list[tuple[str, str, str, str, str]]:
    grouped: defaultdict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record.get("question_number"):
            grouped[str(record["question_number"])].append(record)

    cases = []
    for number, group in sorted(grouped.items(), key=lambda item: int(item[0])):
        for record in group:
            for subquestion in record.get("subquestions", []):
                label = str(subquestion.get("label", "")).lower()
                match = re.fullmatch(r"\(([a-z])\)", label)
                expected = _answer_part(record.get("answer_text"), match.group(1)) if match else None
                if expected:
                    cases.append(
                        (
                            f"question no {number} {label}",
                            number,
                            label,
                            expected,
                            record["source_filename"],
                        )
                    )
            if cases and cases[-1][1] == number:
                break
    return cases


RECORDS = _load_records()
EXACT_CASES = _build_exact_cases(RECORDS)
SUBQUESTION_CASES = _build_subquestion_cases(RECORDS)


@pytest.fixture(scope="module")
def ask_service() -> AskService:
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, RAW_PDF_DIR)
    for path in sorted(JSON_DIR.glob("*.json")):
        ingestion.ingest_json_file(path)
    rag = RagService(database, model=ZeroEmbeddingModel())
    return AskService(
        database,
        rag_service=rag,
        generator=AnswerGenerator(RecordingLLM()),
    )


def test_professional_dataset_has_expected_volume() -> None:
    assert len(RECORDS) >= 50
    assert len({record["question_number"] for record in RECORDS}) >= 45
    assert len(EXACT_CASES) + len(SUBQUESTION_CASES) >= 90


@pytest.mark.parametrize(
    ("query", "question_number", "expected_answers", "expected_sources"),
    EXACT_CASES,
    ids=[case[1] for case in EXACT_CASES],
)
def test_exact_question_returns_matching_official_answer(
    ask_service: AskService,
    query: str,
    question_number: str,
    expected_answers: tuple[str, ...],
    expected_sources: tuple[str, ...],
) -> None:
    result = ask_service.ask(query)

    assert result["status"] == "ok"
    assert result["official_answer"] in expected_answers
    assert result["sources"]
    assert all(source["question_number"] == question_number for source in result["sources"])
    assert all(source["source_file"] in expected_sources for source in result["sources"])


@pytest.mark.parametrize(
    ("query", "question_number", "label", "expected_answer", "expected_source"),
    SUBQUESTION_CASES,
    ids=[f"{case[1]}-{case[2]}" for case in SUBQUESTION_CASES],
)
def test_subquestion_returns_only_requested_answer_part(
    ask_service: AskService,
    query: str,
    question_number: str,
    label: str,
    expected_answer: str,
    expected_source: str,
) -> None:
    result = ask_service.ask(query)

    assert result["status"] == "ok"
    assert result["sources"][0]["question_number"] == question_number
    assert result["sources"][0]["source_file"] == expected_source
    assert result["official_answer"] == expected_answer
    answer_label = re.match(
        r"\s*\([a-z]\)(?:\s*(?:&|to)\s*\([a-z]\))*",
        result["official_answer"],
        re.I,
    )
    assert answer_label is not None
    assert label in answer_label.group(0).lower()


def test_unknown_question_number_never_returns_another_question() -> None:
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, RAW_PDF_DIR)
    for path in sorted(JSON_DIR.glob("*.json")):
        ingestion.ingest_json_file(path)
    ask = AskService(
        database,
        rag_service=RagService(database, model=ZeroEmbeddingModel()),
        generator=AnswerGenerator(RecordingLLM()),
    )

    result = ask.ask("question no 99999 (c)")

    assert result["status"] == "no_evidence"
    assert result["official_answer"] is None
    assert result["sources"] == []


def test_question_242_title_returns_its_official_answer_and_source(ask_service: AskService) -> None:
    result = ask_service.ask("What is the minimum educational criteria in Panchayat Raj elections?")

    assert result["status"] == "ok"
    assert result["official_answer"] == "(a) No, Sir.\n(b) Does not arise.\n_____"
    assert result["sources"] == [
        {
            "question_number": "242",
            "answered_on": "- 24.07.2024",
            "source_file": "AU242_wy6n4a.pdf",
            "question_pages": [1],
            "answer_pages": [1],
        }
    ]
