from fastapi.testclient import TestClient

from bhrag.api import create_app
from bhrag.models import IngestRequest


def test_query_pipeline_returns_grounded_answer(populated_service, passphrase) -> None:
    client = TestClient(create_app(populated_service))

    response = client.post(
        "/query",
        headers={"X-BHRAG-Passphrase": passphrase},
        json={
            "question": "What was that article about LoRA quantization I read in March?",
            "engine": "local",
            "top_k": 4,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "LoRA Quantization in Practice" in payload["answer"]
    assert payload["citations"][0]["url"] == "https://example.com/lora-quantization"


def test_timeline_groups_topics_by_week(populated_service, passphrase) -> None:
    client = TestClient(create_app(populated_service))

    response = client.get("/timeline?weeks=12", headers={"X-BHRAG-Passphrase": passphrase})

    assert response.status_code == 200
    payload = response.json()
    assert payload["weeks"]
    assert any(topic["count"] >= 1 for week in payload["weeks"] for topic in week["topics"])


def test_duplicate_ingest_returns_existing_page_without_reindexing(service, corpus, passphrase) -> None:
    entry = corpus[0]
    request = IngestRequest(**entry)

    first = service.ingest(request, passphrase=passphrase)
    second = service.ingest(request, passphrase=passphrase)

    assert second.duplicated is True
    assert second.page_id == first.page_id
    assert second.chunks_indexed == 0
    assert service.stats_response(passphrase=passphrase).pages == 1


def test_query_without_matches_does_not_call_answerer(service, passphrase) -> None:
    client = TestClient(create_app(service))

    response = client.post(
        "/query",
        headers={"X-BHRAG-Passphrase": passphrase},
        json={"question": "anything about nonexistent material", "engine": "local"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "I couldn't find a relevant page in your local history yet.",
        "citations": [],
    }
