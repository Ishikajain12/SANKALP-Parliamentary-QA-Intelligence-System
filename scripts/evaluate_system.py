from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from fastapi.testclient import TestClient

from app.api.routes.ask import get_ask_service
from app.api.routes.hybrid_search import get_hybrid_search_service
from app.api.routes.rag import get_rag_service
from app.main import app
from tests.evaluation.test_evaluation import DATASET, build_services


def rank(results: list[dict], expected: list[str]) -> int | None:
    for index, result in enumerate(results, 1):
        if result.get("question_number") in expected:
            return index
    return None


def metric(rows: list[dict], key: str, k: int) -> float:
    relevant = [row for row in rows if row["expected"]]
    return sum(row[key] is not None and row[key] <= k for row in relevant) / len(relevant)


def main() -> None:
    _, hybrid, rag, ask, _ = build_services()
    keyword = hybrid.searcher.keyword_search
    semantic = hybrid.searcher.semantic_search

    rows = []
    for item in DATASET:
        if not item["expected_question_numbers"]:
            continue
        rows.append({
            "query": item["query"],
            "category": item["category"],
            "expected": item["expected_question_numbers"],
            "keyword": rank(keyword.search(item["query"], 5), item["expected_question_numbers"]),
            "semantic": rank(semantic.search(item["query"], 5), item["expected_question_numbers"]),
            "hybrid": rank(hybrid.search(item["query"], 5), item["expected_question_numbers"]),
        })

    irrelevant = [item for item in DATASET if not item["expected_question_numbers"]]
    no_result = sum(not hybrid.search(item["query"], 5) for item in irrelevant) / len(irrelevant)

    app.dependency_overrides[get_hybrid_search_service] = lambda: hybrid
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_ask_service] = lambda: ask
    client = TestClient(app)
    try:
        calls = {
            "keyword": lambda: client.post("/api/v1/search", json={"query": "e-GramSwaraj", "limit": 5}),
            "semantic": lambda: client.post("/api/v1/search/semantic", json={"query": "digital governance Panchayats", "limit": 5}),
            "hybrid": lambda: client.post("/api/v1/search/hybrid", json={"query": "e-GramSwaraj", "limit": 5}),
            "rag": lambda: client.post("/api/v1/rag/retrieve", json={"query": "e-GramSwaraj", "limit": 5}),
            "ask": lambda: client.post("/api/v1/ask", json={"query": "e-GramSwaraj"}),
        }
        performance = {}
        for name, call in calls.items():
            samples = []
            for _ in range(5):
                started = perf_counter()
                response = call()
                response.raise_for_status()
                samples.append((perf_counter() - started) * 1000)
            performance[name] = {"average_ms": round(mean(samples), 2), "minimum_ms": round(min(samples), 2), "maximum_ms": round(max(samples), 2)}
    finally:
        app.dependency_overrides.clear()

    report = {
        "dataset_size": len(DATASET),
        "relevant_query_count": len(rows),
        "rows": rows,
        "recall": {
            engine: {f"recall_at_{k}": round(metric(rows, engine, k), 3) for k in (1, 3, 5)}
            for engine in ("keyword", "semantic", "hybrid")
        },
        "no_result_accuracy": round(no_result, 3),
        "performance": performance,
    }
    print(json.dumps(report, indent=2))
    output = Path(__file__).parents[1] / "evaluation-results.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
