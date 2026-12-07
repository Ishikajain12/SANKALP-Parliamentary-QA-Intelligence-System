from pathlib import Path

import mongomock
from fastapi.testclient import TestClient

from app.api.routes.conversations import get_conversation_service
from app.ingestion.embedding_service import EmbeddingService
from app.ingestion.ingestion_service import IngestionService
from app.main import app
from app.services.ask_service import AskService
from app.services.conversation_service import ConversationService
from app.services.rag_service import RagService
from app.llm.answer_generator import AnswerGenerator


class Model:
    model_name = "conversation-test"
    def encode(self, texts):
        values = []
        for text in texts:
            value = text.lower()
            values.append([0, 1] if any(x in value for x in ("carbon", "gram urja")) else [1, 0] if any(x in value for x in ("e-gramswaraj", "digital governance")) else [-1, -1])
        return values


class LLM:
    def generate(self, system_prompt, user_prompt):
        return "AI Summary based only on official evidence."


def service():
    db = mongomock.MongoClient().mopr_parliament_qa
    ingestion = IngestionService(db, Path("data/raw/pdfs"))
    for path in sorted(Path("data/processed/json").glob("*.json")):
        ingestion.ingest_json_file(path)
    EmbeddingService(db, Model()).generate_all()
    rag = RagService(db, model=Model())
    ask = AskService(db, rag_service=rag, generator=AnswerGenerator(LLM()))
    return ConversationService(db, ask_service=ask)


def test_conversation_lifecycle_and_structured_followups():
    conversation = service()
    created = conversation.create()
    conversation_id = created["conversation_id"]
    first = conversation.ask(conversation_id, "Tell me about E-GRAMSWARAJ.")
    assert first["sources"][0]["question_number"] == "1527"
    assert conversation.ask(conversation_id, "What was the answer date?")["ai_summary"] == "The answer date is 12.03.2025"
    assert conversation.ask(conversation_id, "What is the source PDF?")["ai_summary"] == "The source PDF is AU1527_O6kJQX.pdf"
    assert conversation.ask(conversation_id, "Which question number was this?")["ai_summary"] == "The question number is 1527"
    switched = conversation.ask(conversation_id, "Now tell me about carbon neutrality.")
    assert switched["sources"][0]["question_number"] == "1528"


def test_conversation_api_health_and_not_found():
    conversation = service()
    app.dependency_overrides[get_conversation_service] = lambda: conversation
    try:
        client = TestClient(app)
        assert client.get("/health").json()["status"] == "ok"
        created = client.post("/api/v1/conversations").json()
        conversation_id = created["conversation_id"]
        assert client.get(f"/api/v1/conversations/{conversation_id}").status_code == 200
        assert client.post(f"/api/v1/conversations/{conversation_id}/ask", json={"query": "Tell me about E-GRAMSWARAJ."}).status_code == 200
        assert client.get("/api/v1/conversations/not-a-real-id").status_code == 404
    finally:
        app.dependency_overrides.clear()
