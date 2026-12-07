from pathlib import Path

import mongomock
import pytest
from fastapi.testclient import TestClient

from app.api.routes.hybrid_search import get_hybrid_search_service
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.main import app
from app.search.hybrid_search import HybridSearch
from app.services.hybrid_search_service import HybridSearchService


class StubSearcher:
    def __init__(self, results):
        self.results = results

    def search(self, query, limit):
        return self.results[:limit]


def record(number, **scores):
    return {
        "record_id": f"record-{number}",
        "question_number": number,
        "source_file": "source.pdf",
        "question_pages": [1],
        "answer_pages": [2],
        **scores,
    }


def test_hybrid_normalizes_scores_deduplicates_and_ranks() -> None:
    keyword = StubSearcher([record("1", score=10), record("2", score=5)])
    semantic = StubSearcher([record("1", semantic_score=0.5), record("3", semantic_score=1.0)])

    results = HybridSearch(keyword, semantic, 0.4, 0.6).search("query", 5)

    assert [item["question_number"] for item in results] == ["1", "3", "2"]
    assert results[0]["keyword_score"] == 10
    assert results[0]["semantic_score"] == 0.5
    assert results[0]["hybrid_score"] == pytest.approx(0.7)
    assert results[1]["hybrid_score"] == pytest.approx(0.6)
    assert len(results) == 3


def test_hybrid_supports_keyword_only_semantic_only_empty_and_limit() -> None:
    keyword_only = HybridSearch(StubSearcher([record("1", score=4)]), StubSearcher([]), 0.4, 0.6)
    semantic_only = HybridSearch(StubSearcher([]), StubSearcher([record("2", semantic_score=0.8)]), 0.4, 0.6)

    assert keyword_only.search("query", 5)[0]["question_number"] == "1"
    assert semantic_only.search("query", 5)[0]["question_number"] == "2"
    assert keyword_only.search("", 5) == []
    assert len(HybridSearch(
        StubSearcher([record("1", score=4), record("2", score=3)]),
        StubSearcher([]), 0.4, 0.6,
    ).search("query", 1)) == 1


class FakeSemanticModel:
    model_name = "hybrid-test-model"

    def encode(self, texts):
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
def hybrid_service():
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, Path("data/raw/pdfs"))
    for json_file in sorted(Path("data/processed/json").glob("*.json")):
        ingestion.ingest_json_file(json_file)
    EmbeddingService(database, FakeSemanticModel()).generate_all()
    return database, HybridSearchService(database, model=FakeSemanticModel())


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("e-GramSwaraj", "1527"),
        ("How is the government improving digital governance in Panchayats?", "1527"),
        ("Carbon neutral villages and Panchayats", "1528"),
        ("Renewable energy and carbon neutrality in Panchayats", "1528"),
        ("Gram Urja Swaraj", "1528"),
    ],
)
def test_hybrid_search_returns_expected_sample_record(hybrid_service, query, expected) -> None:
    _, service = hybrid_service
    results = service.search(query, 5)
    assert results[0]["question_number"] == expected
    assert 0.0 <= results[0]["hybrid_score"] <= 1.0


def test_hybrid_no_result_and_api_preserve_scores_and_pages(hybrid_service) -> None:
    database, service = hybrid_service
    assert service.search("completely unrelated xyz123 topic", 5) == []
    app.dependency_overrides[get_hybrid_search_service] = lambda: service
    try:
        response = TestClient(app).post(
            "/api/v1/search/hybrid",
            json={"query": "How is the Government digitizing Panchayats?", "limit": 1},
        )
        assert response.status_code == 200
        item = response.json()["results"][0]
        assert item["question_number"] == "1527"
        assert item["question_pages"] == [1]
        assert item["answer_pages"] == [1, 2]
        assert item["keyword_score"] >= 0
        assert item["semantic_score"] >= 0.3
        assert item["hybrid_score"] >= 0
        assert database.parliament_questions.find_one({"question_number": "1527"})["answer_text"]
    finally:
        app.dependency_overrides.clear()
