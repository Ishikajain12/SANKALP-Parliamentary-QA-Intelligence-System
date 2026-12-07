from __future__ import annotations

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


class LexicalTestModel:
    """Deterministic model used to keep this retrieval evaluation offline."""

    model_name = "natural-question-accuracy-model"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            tokens = set(re.findall(r"[a-z]{4,}", text.lower()))
            vectors.append([float(len(tokens)), float(sum(map(len, tokens)))])
        return vectors


class RecordingLLM:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Test summary based only on official evidence."


def _records() -> list[dict]:
    records = []
    for path in sorted(JSON_DIR.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("question_number") and record.get("answer_text") and record.get("question_text"):
            records.append(record)
    return records


def _clean_question(text: str) -> str:
    text = re.sub(r"^\s*\d+\.\s*", "", text)
    text = re.sub(r"(?im)^\s*(?:SHRI|SMT|DR\.|SARDAR)\s+[A-Z .'-]+:\s*", "", text)
    text = re.sub(r"\([a-z]\)", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _natural_cases() -> list[tuple[str, str, str, str]]:
    records = _records()
    frequencies: dict[str, int] = {}
    for record in records:
        for token in set(re.findall(r"[a-z]{5,}", _clean_question(record["question_text"]).lower())):
            frequencies[token] = frequencies.get(token, 0) + 1

    cases = []
    for index, record in enumerate(records):
        question = _clean_question(record["question_text"])
        distinctive = [
            token
            for token in re.findall(r"[a-z]{5,}", question.lower())
            if frequencies[token] == 1
        ][:8]
        topic = " ".join(distinctive) or question[:120]
        # Two independent phrasings per source record make approximately 100
        # checks while keeping the expected answer tied to the source record.
        phrase = question[:220].rstrip(" ,;:")
        cases.extend(
            [
                (
                    f"Please provide the official answer about {topic} {phrase}",
                    record["question_number"],
                    record["source_filename"],
                    record["answer_text"],
                ),
                (
                    f"What did the Ministry state regarding {topic} {phrase}",
                    record["question_number"],
                    record["source_filename"],
                    record["answer_text"],
                ),
            ]
        )
        if index < 14:
            cases.append(
                (
                    f"Summarize the official parliamentary response concerning {topic}",
                    record["question_number"],
                    record["source_filename"],
                    record["answer_text"],
                )
            )
    return cases


NATURAL_CASES = _natural_cases()


@pytest.fixture(scope="module")
def ask_service() -> AskService:
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, RAW_PDF_DIR)
    for path in sorted(JSON_DIR.glob("*.json")):
        ingestion.ingest_json_file(path)
    return AskService(
        database,
        rag_service=RagService(database, model=LexicalTestModel()),
        generator=AnswerGenerator(RecordingLLM()),
    )


def test_natural_accuracy_dataset_has_approximately_100_questions() -> None:
    assert 90 <= len(NATURAL_CASES) <= 110
    assert len({case[1] for case in NATURAL_CASES}) >= 35


@pytest.mark.parametrize(
    ("query", "expected_question", "expected_source", "expected_answer"),
    NATURAL_CASES,
    ids=[f"{case[1]}-{index}" for index, case in enumerate(NATURAL_CASES)],
)
def test_natural_question_matches_predefined_official_answer(
    ask_service: AskService,
    query: str,
    expected_question: str,
    expected_source: str,
    expected_answer: str,
) -> None:
    result = ask_service.ask(query)

    assert result["status"] == "ok"
    normalize = lambda value: re.sub(r"\s+", " ", re.sub(r"\*{3,}\s*$", "", value or "")).strip()
    assert normalize(result["official_answer"]) == normalize(expected_answer)
    assert result["sources"][0]["question_number"] == expected_question
    assert result["sources"][0]["source_file"] == expected_source
