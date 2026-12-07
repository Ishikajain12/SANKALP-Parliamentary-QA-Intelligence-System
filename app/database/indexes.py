"""Indexes required for idempotent ingestion and text search."""
from __future__ import annotations

from pymongo.database import Database


def create_indexes(database: Database) -> None:
    documents = database.parliament_documents
    questions = database.parliament_questions
    documents.create_index("file_hash", unique=True, name="unique_file_hash")
    documents.create_index("question_number", name="document_question_number")
    documents.create_index("answered_on", name="document_answered_on")
    documents.create_index("title", name="document_title")
    documents.create_index("ministry", name="document_ministry")
    documents.create_index("house", name="document_house")
    documents.create_index("language", name="document_language")

    questions.create_index("record_id", unique=True, name="unique_question_record")
    questions.create_index("question_number", name="question_number")
    questions.create_index("answered_on", name="question_answered_on")
    questions.create_index("title", name="question_title")
    questions.create_index("ministry", name="question_ministry")
    questions.create_index("house", name="question_house")
    questions.create_index("language", name="question_language")
    questions.create_index(
        [("title", "text"), ("question_text", "text"), ("answer_text", "text"), ("question_number", "text")],
        name="question_keyword_text",
        default_language="english",
    )
