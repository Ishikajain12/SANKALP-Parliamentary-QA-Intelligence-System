"""Validate Phase 2 JSON records and persist them in MongoDB."""
from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import settings
from app.database.mongodb import get_database
from app.ingestion.ingestion_service import IngestionService


def main() -> int:
    paths = sorted(settings.processed_json_dir.glob("*.json"))
    print(f"Found {len(paths)} JSON record(s).")
    try:
        database = get_database()
        database.client.admin.command("ping")
        service = IngestionService(database, settings.raw_pdf_dir)
    except Exception as exc:
        print(f"ERROR: Could not connect to MongoDB at {settings.mongodb_uri}: {exc}")
        return 1
    inserted_documents = inserted_questions = duplicates = failures = 0
    for path in paths:
        try:
            result = service.ingest_json_file(path)
            inserted_documents += result.document_status == "inserted"
            inserted_questions += result.question_status == "inserted"
            duplicates += result.document_status == "duplicate" or result.question_status == "duplicate"
            print(f"{path.stem}: Document: {result.document_status}; Question: {result.question_status}")
        except Exception as exc:
            failures += 1
            print(f"ERROR {path.name}: {exc}")
    print("Summary:")
    print(f"{len(paths)} documents processed")
    print(f"{inserted_questions} questions inserted")
    print(f"{duplicates} duplicates")
    print(f"{failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
