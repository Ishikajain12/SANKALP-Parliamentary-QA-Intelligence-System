"""Generate or rebuild local embeddings for existing MongoDB question records."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database.mongodb import get_database
from app.ingestion.embedding_service import EmbeddingService
from app.search.embedding_model import get_embedding_generation_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Create local semantic embeddings for MongoDB questions.")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate every embedding with the configured model")
    args = parser.parse_args()
    try:
        database = get_database()
        database.client.admin.command("ping")
        model = get_embedding_generation_model()
        service = EmbeddingService(database, model)
        results = service.generate_all(rebuild=args.rebuild)
    except Exception as exc:
        print(f"ERROR: Could not create embeddings: {exc}")
        return 1
    print(f"Found {len(results)} records.")
    for result in results:
        print(f"{result.question_number or 'unknown'}: Embedding {result.status}.")
    print(f"Completed: {sum(r.status == 'generated' for r in results)} processed, "
          f"{sum(r.status == 'skipped' for r in results)} skipped, 0 failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
