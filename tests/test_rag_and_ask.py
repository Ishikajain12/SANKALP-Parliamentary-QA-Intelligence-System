from pathlib import Path

import mongomock
from fastapi.testclient import TestClient

from app.api.routes.ask import get_ask_service
from app.api.routes.rag import get_rag_service
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.llm.answer_generator import AnswerGenerator
from app.main import app
from app.services.ask_service import AskService
from app.services.rag_service import RagService


class FakeSemanticModel:
    model_name = "rag-test-model"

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


class FakeLLMClient:
    def __init__(self):
        self.system_prompt = ""
        self.user_prompt = ""

    def generate(self, system_prompt, user_prompt):
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return "AI Summary: The official evidence describes the reported initiatives."


def create_services():
    database = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(database, Path("data/raw/pdfs"))
    for json_file in sorted(Path("data/processed/json").glob("*.json")):
        ingestion.ingest_json_file(json_file)
    EmbeddingService(database, FakeSemanticModel()).generate_all()
    rag = RagService(database, model=FakeSemanticModel())
    client = FakeLLMClient()
    ask = AskService(database, rag_service=rag, generator=AnswerGenerator(client))
    return database, rag, ask, client


def test_rag_filters_and_preserves_evidence_fields():
    database, rag, _, _ = create_services()
    evidence = rag.retrieve("How is the government improving digital governance in Panchayats?", limit=1)
    assert evidence[0].question_number == "1527"
    assert evidence[0].answer_text == database.parliament_questions.find_one({"question_number": "1527"})["answer_text"]
    assert evidence[0].source_file == "AU1527_O6kJQX.pdf"
    assert evidence[0].question_pages == [1]
    assert evidence[0].answer_pages == [1, 2]


def test_rag_top_k_and_no_evidence():
    _, rag, _, _ = create_services()
    assert len(rag.retrieve("Panchayats", limit=1)) == 1
    assert rag.retrieve("completely unrelated xyz123 topic") == []


def test_ask_preserves_exact_answer_and_sources_and_uses_only_evidence():
    database, _, ask, client = create_services()
    original = database.parliament_questions.find_one({"question_number": "1527"})["answer_text"]
    result = ask.ask("e-GramSwaraj")
    assert result["official_answer"] == original
    assert result["sources"][0]["question_number"] == "1527"
    assert result["sources"][0]["answer_pages"] == [1, 2]
    assert "Official evidence" in client.user_prompt
    assert result["status"] == "ok"


def test_ask_keeps_official_answer_and_summary_source_on_same_record():
    _, _, ask, client = create_services()
    result = ask.ask(
        "total number of villages in the Country as on date and the number "
        "of gram panchayats covering these villages"
    )

    assert result["official_answer"].startswith("(a) to (c) As per information available")
    assert result["sources"] == [
        {
            "question_number": "1046",
            "answered_on": "31/07/2024",
            "source_file": "AU1046_jPLzLA.pdf",
            "question_pages": [1],
            "answer_pages": [1],
        }
    ]
    assert "6.65" in client.user_prompt
    assert "e-GramSwaraj" not in result["official_answer"]


def test_ask_handles_no_evidence_and_llm_failure():
    _, _, ask, _ = create_services()
    no_evidence = ask.ask("completely unrelated xyz123 topic")
    assert no_evidence == {
        "official_answer": None,
        "ai_summary": "No sufficiently relevant official evidence was found.",
        "sources": [],
        "status": "no_evidence",
        "error": None,
    }

    class FailingClient:
        def generate(self, system_prompt, user_prompt):
            from app.llm.client import LLMUnavailableError
            raise LLMUnavailableError("missing API key")

    database, rag, _, _ = create_services()
    fallback = AskService(database, rag_service=rag, generator=AnswerGenerator(FailingClient()))
    result = fallback.ask("e-GramSwaraj")
    assert result["official_answer"] == database.parliament_questions.find_one({"question_number": "1527"})["answer_text"]
    assert result["ai_summary"] is None
    assert result["status"] == "llm_unavailable"
    assert result["error"] == "missing API key"


def test_ask_returns_requested_question_subpart_only():
    _, _, ask, client = create_services()
    result = ask.ask("question no 1837 (c)")

    assert result["sources"][0]["question_number"] == "1837"
    assert result["official_answer"].startswith("(c)")
    assert "There is no provision of direct funding" in result["official_answer"]
    assert "(a) & (b)" not in result["official_answer"]
    assert "There is no provision of direct funding" in client.user_prompt
    assert "(a) & (b)" not in client.user_prompt


def test_ask_does_not_fallback_to_another_question_number():
    _, _, ask, _ = create_services()
    result = ask.ask("question no 9999 (c)")

    assert result["status"] == "no_evidence"
    assert result["official_answer"] is None
    assert result["sources"] == []


def test_rag_and_ask_api_endpoints():
    _, rag, ask, _ = create_services()
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_ask_service] = lambda: ask
    try:
        client = TestClient(app)
        retrieval = client.post("/api/v1/rag/retrieve", json={"query": "Gram Urja Swaraj", "limit": 1})
        assert retrieval.status_code == 200
        assert retrieval.json()["evidence"][0]["question_number"] == "1528"

        response = client.post("/api/v1/ask", json={"query": "e-GramSwaraj"})
        assert response.status_code == 200
        assert response.json()["official_answer"]
        assert response.json()["sources"][0]["source_file"] == "AU1527_O6kJQX.pdf"
    finally:
        app.dependency_overrides.clear()
