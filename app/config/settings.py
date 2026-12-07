"""Central, environment-based application settings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()


def _csv_to_list(raw_value: str, fallback: list[str]) -> list[str]:
    """Parse a CSV environment variable into a clean list of strings."""
    if not raw_value or not raw_value.strip():
        return list(fallback)
    return [value.strip() for value in raw_value.split(",") if value.strip()]


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings with safe defaults for local and production use."""

    app_name: str = os.getenv("APP_NAME", "SANKALP - Parliamentary Q&A Intelligence System")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    raw_pdf_dir: Path = Path(os.getenv("RAW_PDF_DIR", "data/raw/pdfs"))
    processed_text_dir: Path = Path(os.getenv("PROCESSED_TEXT_DIR", "data/processed/text"))
    processed_json_dir: Path = Path(os.getenv("PROCESSED_JSON_DIR", "data/processed/json"))
    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    mongodb_database: str = os.getenv("MONGODB_DATABASE", "mopr_parliament_qa")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    semantic_min_score: float = float(os.getenv("SEMANTIC_MIN_SCORE", "0.30"))
    hybrid_keyword_weight: float = float(os.getenv("HYBRID_KEYWORD_WEIGHT", "0.4"))
    hybrid_semantic_weight: float = float(os.getenv("HYBRID_SEMANTIC_WEIGHT", "0.6"))
    rag_min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.30"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "5"))
    llm_provider: str = os.getenv("LLM_PROVIDER", "")
    llm_model: str = os.getenv("LLM_MODEL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_timeout_seconds: int = int(os.getenv("LLM_TIMEOUT_SECONDS", "300"))
    cors_enabled: bool = os.getenv("CORS_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
    cors_allowed_origins: list[str] = field(
        default_factory=lambda: _csv_to_list(
            os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173"),
            ["http://localhost:3000", "http://localhost:5173"],
        )
    )
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))


settings = Settings()
