from __future__ import annotations

from pathlib import Path

import mongomock
import pytest
from fastapi.testclient import TestClient

from app.api.routes.semantic_search import get_semantic_search_service
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.main import app
from app.search.semantic_search import SemanticSearch
from app.services.semantic_search_service import SemanticSearchService


class FakeSemanticModel:
    """Small deterministic stand-in; real model is tested by the generation script."""

    model_name = "test-local-model"

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            value = text.lower()
            if any(term in value for term in ("carbon", "renewable energy", "gram urja")):
                vectors.append([0.0, 1.0])
            elif any(term in value for term in ("e-gramswaraj", "egramswaraj", "digital governance", "digitizing")):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([-1.0, -1.0])
        return vectors


@pytest.fixture()
def database():
    db = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(db, Path("data/raw/pdfs"))
    for json_file in sorted(Path("data/processed/json").glob("*.json")):
        ingestion.ingest_json_file(json_file)
    return db


@pytest.fixture()
def semantic_service(database):
    model = FakeSemanticModel()
    EmbeddingService(database, model).generate_all()
    return SemanticSearchService(database, model=model)


def test_embedding_generation_is_idempotent_and_does_not_change_official_text(database) -> None:
    model = FakeSemanticModel()
    original_answer = database.parliament_questions.find_one({"question_number": "1527"})["answer_text"]
    service = EmbeddingService(database, model)
    assert [item.status for item in service.generate_all()] == ["generated", "generated"]
    assert [item.status for item in service.generate_all()] == ["skipped", "skipped"]
    assert database.document_embeddings.count_documents({}) == 2
    assert database.parliament_questions.find_one({"question_number": "1527"})["answer_text"] == original_answer


@pytest.mark.parametrize(
    ("query", "expected_question"),
    [
        ("e-GramSwaraj", "1527"),
        ("How is the Government improving digital governance in Panchayats?", "1527"),
        ("Carbon neutral villages and Panchayats", "1528"),
        ("Renewable energy and carbon neutrality in Panchayats", "1528"),
    ],
)
def test_semantic_search_returns_conceptually_relevant_record(semantic_service, query, expected_question) -> None:
    results = semantic_service.search(query, limit=5)
    assert results[0]["question_number"] == expected_question
    assert results[0]["semantic_score"] >= 0.30


def test_semantic_search_applies_threshold_and_api_returns_score(database, semantic_service) -> None:
    assert semantic_service.search("completely unrelated xyz topic", limit=5) == []
    app.dependency_overrides[get_semantic_search_service] = lambda: semantic_service
    try:
        response = TestClient(app).post("/api/v1/search/semantic", json={"query": "e-GramSwaraj", "limit": 1})
        assert response.status_code == 200
        item = response.json()["results"][0]
        assert item["question_number"] == "1527"
        assert item["semantic_score"] == 1.0
        assert item["answer_pages"] == [1, 2]
    finally:
        app.dependency_overrides.clear()
