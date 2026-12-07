"""Validated, idempotent persistence of Phase 2 JSON records."""
from __future__ import annotations

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pymongo.database import Database

from app.database.indexes import create_indexes
from app.database.repositories.document_repository import DocumentRepository
from app.database.repositories.question_repository import QuestionRepository


class QaJsonRecord(BaseModel):
    question_number: str | None
    question_title: str | None
    house: str | None
    ministry: str | None
    language: str = "English"
    question_type: str | None
    answer_date: str | None
    question_text: str | None
    subquestions: list[dict] = Field(default_factory=list)
    answer_text: str | None
    minister_name: str | None
    annexures: list[dict] = Field(default_factory=list)
    source_filename: str
    question_pages: list[int] = Field(default_factory=list)
    answer_pages: list[int] = Field(default_factory=list)


class IngestionResult(BaseModel):
    source_filename: str
    document_status: Literal["inserted", "duplicate"]
    question_status: Literal["inserted", "duplicate"]


class IngestionService:
    def __init__(self, database: Database, raw_pdf_dir: Path) -> None:
        create_indexes(database)
        self.documents = DocumentRepository(database.parliament_documents)
        self.questions = QuestionRepository(database.parliament_questions)
        self.raw_pdf_dir = raw_pdf_dir

    def ingest_json_file(self, json_path: Path) -> IngestionResult:
        """Validate one JSON file and persist its document and question safely."""
        record = QaJsonRecord.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
        pdf_path = self.raw_pdf_dir / record.source_filename
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Source PDF required for hash was not found: {pdf_path}")
        file_hash = self._sha256(pdf_path)
        processed_at = datetime.now(UTC)
        document = {
            "file_name": record.source_filename,
            "file_path": str(pdf_path.resolve()),
            "file_hash": file_hash,
            "house": record.house,
            "ministry": record.ministry,
            "language": record.language,
            "question_number": record.question_number,
            "title": record.question_title,
            "question_type": record.question_type,
            "answered_on": record.answer_date,
            "total_pages": max(
                record.question_pages + record.answer_pages
                + [page for annexure in record.annexures for page in annexure.get("pages", [])] + [0]
            ),
            "processing_status": "completed",
            "processed_at": processed_at,
        }
        record_id = self._record_id(record, file_hash)
        question = {
            "record_id": record_id,
            "question_number": record.question_number,
            "title": record.question_title,
            "house": record.house,
            "ministry": record.ministry,
            "language": record.language,
            "question_type": record.question_type,
            "answered_on": record.answer_date,
            "question_text": record.question_text,
            "sub_questions": record.subquestions,
            "answer_text": record.answer_text,
            "minister_name": record.minister_name,
            "annexures": record.annexures,
            "source_file": record.source_filename,
            "file_hash": file_hash,
            "question_pages": record.question_pages,
            "answer_pages": record.answer_pages,
        }
        return IngestionResult(
            source_filename=record.source_filename,
            document_status=self.documents.upsert(document),
            question_status=self.questions.upsert(question),
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _record_id(record: QaJsonRecord, file_hash: str) -> str:
        key = f"{file_hash}|{record.house}|{record.question_number}".encode("utf-8")
        return hashlib.sha256(key).hexdigest()
