from __future__ import annotations

from pathlib import Path

import mongomock
import pytest
from fastapi.testclient import TestClient

from app.api.routes.search import get_search_service
from app.ingestion.ingestion_service import IngestionService
from app.main import app
from app.services.search_service import SearchService


@pytest.fixture()
def database():
    return mongomock.MongoClient().mopr_parliament_qa


@pytest.fixture()
def service(database):
    return IngestionService(database, Path("data/raw/pdfs"))


def ingest_samples(service: IngestionService) -> None:
    for json_file in sorted(Path("data/processed/json").glob("*.json")):
        service.ingest_json_file(json_file)


def test_mongodb_connection_and_required_collections(database, service) -> None:
    # Constructing the service creates indexes and therefore both intended collections.
    assert database.name == "mopr_parliament_qa"
    assert set(database.list_collection_names()) == {"parliament_documents", "parliament_questions"}


def test_json_ingestion_creates_document_and_question_with_source_pages(database, service) -> None:
    result = service.ingest_json_file(Path("data/processed/json/AU1527_O6kJQX.json"))
    document = database.parliament_documents.find_one({"file_name": "AU1527_O6kJQX.pdf"})
    question = database.parliament_questions.find_one({"question_number": "1527"})
    assert result.document_status == result.question_status == "inserted"
    assert document["file_hash"] and document["total_pages"] == 4
    assert question["answer_pages"] == [1, 2]
    assert question["question_pages"] == [1]
    assert "Under the Digital India Programme" in question["answer_text"]


def test_repeated_ingestion_does_not_create_duplicates(database, service) -> None:
    source = Path("data/processed/json/AU1528_HMZfRH.json")
    service.ingest_json_file(source)
    repeated = service.ingest_json_file(source)
    assert repeated.document_status == repeated.question_status == "duplicate"
    assert database.parliament_documents.count_documents({}) == 1
    assert database.parliament_questions.count_documents({}) == 1


@pytest.mark.parametrize(
    ("query", "number"),
    [
        ("e-GramSwaraj", "1527"),
        ("Carbon Neutral Panchayat", "1528"),
        ("Gram Urja Swaraj", "1528"),
    ],
)
def test_keyword_search_finds_expected_official_record(database, service, query, number) -> None:
    ingest_samples(service)
    results = SearchService(database).search(query, limit=5)
    assert any(result["question_number"] == number for result in results)


def test_keyword_search_returns_no_results_for_unknown_term(database, service) -> None:
    ingest_samples(service)
    assert SearchService(database).search("nonexistentxyz123", limit=5) == []


def test_search_limit_and_api_empty_query_validation(database, service) -> None:
    ingest_samples(service)
    app.dependency_overrides[get_search_service] = lambda: SearchService(database)
    try:
        client = TestClient(app)
        response = client.post("/api/v1/search", json={"query": "Panchayat", "limit": 1})
        assert response.status_code == 200
        assert len(response.json()["results"]) == 1
        assert response.json()["results"][0]["source_file"]
        assert client.post("/api/v1/search", json={"query": "", "limit": 5}).status_code == 422
    finally:
        app.dependency_overrides.clear()
