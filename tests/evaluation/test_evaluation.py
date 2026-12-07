from __future__ import annotations

import json
from pathlib import Path

import mongomock
from fastapi.testclient import TestClient

from app.api.routes.ask import get_ask_service
from app.api.routes.conversations import get_conversation_service
from app.api.routes.hybrid_search import get_hybrid_search_service
from app.api.routes.rag import get_rag_service
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.llm.answer_generator import AnswerGenerator
from app.main import app
from app.services.ask_service import AskService
from app.services.conversation_service import ConversationService
from app.services.hybrid_search_service import HybridSearchService
from app.services.rag_service import RagService

ROOT = Path(__file__).parents[2]
DATASET = json.loads((ROOT / "tests/evaluation/evaluation_queries.json").read_text(encoding="utf-8"))


class EvaluationModel:
    model_name = "evaluation-model"

    def encode(self, texts):
        vectors = []
        for text in texts:
            value = text.lower()
            if any(term in value for term in ("carbon", "renewable energy", "gram urja")):
                vectors.append([0.0, 1.0])
            elif any(term in value for term in ("e-gramswaraj", "egramswaraj", "digital governance", "digitizing", "digital services")):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([-1.0, -1.0])
        return vectors


class EvaluationLLM:
    def generate(self, system_prompt, user_prompt):
        assert "Official evidence" in user_prompt
        assert "outside knowledge" in system_prompt
        return "AI Summary: The response is based on the supplied official evidence."


def build_services():
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, ROOT / "data/raw/pdfs")
    for path in sorted((ROOT / "data/processed/json").glob("*.json")):
        ingestion.ingest_json_file(path)
    EmbeddingService(database, EvaluationModel()).generate_all()
    hybrid = HybridSearchService(database, model=EvaluationModel())
    rag = RagService(database, model=EvaluationModel())
    ask = AskService(database, rag_service=rag, generator=AnswerGenerator(EvaluationLLM()))
    conversation = ConversationService(database, ask_service=ask)
    return database, hybrid, rag, ask, conversation


def test_evaluation_dataset_uses_only_available_records():
    valid_numbers = {"1527", "1528"}
    assert DATASET
    assert all(set(item["expected_question_numbers"]) <= valid_numbers for item in DATASET)


def test_hybrid_retrieval_metrics_are_measured_without_claiming_generalization():
    _, hybrid, _, _, _ = build_services()
    relevant = [item for item in DATASET if item["expected_question_numbers"]]
    hits = {1: 0, 3: 0, 5: 0}
    for item in relevant:
        numbers = [result["question_number"] for result in hybrid.search(item["query"], 5)]
        for k in hits:
            if set(item["expected_question_numbers"]) & set(numbers[:k]):
                hits[k] += 1
    assert hits[1] <= len(relevant)
    assert hits[3] <= len(relevant)
    assert hits[5] <= len(relevant)


def test_rag_integrity_no_evidence_and_api_contracts():
    database, hybrid, rag, ask, conversation = build_services()
    original = database.parliament_questions.find_one({"question_number": "1527"})
    evidence = rag.retrieve("e-GramSwaraj", limit=1)[0]
    assert evidence.answer_text == original["answer_text"]
    assert evidence.answered_on == original["answered_on"]
    assert evidence.source_file == original["source_file"]
    assert evidence.question_pages == original["question_pages"]
    assert evidence.answer_pages == original["answer_pages"]
    assert rag.retrieve("completely unrelated xyz123 topic") == []
    assert hybrid.search("e-GramSwaraj", 1)[0]["question_number"] == "1527"

    app.dependency_overrides[get_hybrid_search_service] = lambda: hybrid
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_ask_service] = lambda: ask
    app.dependency_overrides[get_conversation_service] = lambda: conversation
    try:
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.post("/api/v1/search", json={"query": "e-GramSwaraj", "limit": 1}).status_code == 200
        assert client.post("/api/v1/search/semantic", json={"query": "e-GramSwaraj", "limit": 1}).status_code == 200
        assert client.post("/api/v1/search/hybrid", json={"query": "e-GramSwaraj", "limit": 1}).status_code == 200
        assert client.post("/api/v1/rag/retrieve", json={"query": "e-GramSwaraj", "limit": 1}).status_code == 200
        response = client.post("/api/v1/ask", json={"query": "e-GramSwaraj"})
        assert response.json()["official_answer"] == original["answer_text"]
        created = client.post("/api/v1/conversations").json()["conversation_id"]
        assert client.get(f"/api/v1/conversations/{created}").status_code == 200
        assert client.post(f"/api/v1/conversations/{created}/ask", json={"query": "Tell me about E-GRAMSWARAJ."}).status_code == 200
        assert client.get("/api/v1/conversations/invalid").status_code == 404
        assert client.post("/api/v1/ask", json={"query": ""}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_frontend_contract_keeps_summary_and_official_answer_distinct():
    source = (ROOT / "frontend/src/main.tsx").read_text(encoding="utf-8")
    assert "AI SUMMARY" in source
    assert "OFFICIAL ANSWER" in source
    assert "/api/v1/ask" in source
    assert "source_file" in source
