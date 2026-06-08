from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from bhrag.config import AppSettings
from bhrag.models import IngestRequest
from bhrag.service import BrowserHistoryRAGService
from bhrag.storage import EncryptedSQLiteStore
from bhrag.testing import FakeEmbeddingProvider, FakeLLMRouter, FakeReranker, FakeVectorStore


@pytest.fixture()
def passphrase() -> str:
    return "correct horse battery staple"


@pytest.fixture()
def service(tmp_path, passphrase: str) -> BrowserHistoryRAGService:
    settings = AppSettings(
        data_root=tmp_path / "data",
        config_root=tmp_path / "config",
        allow_plain_sqlite=True,
    )
    svc = BrowserHistoryRAGService(
        settings=settings,
        storage=EncryptedSQLiteStore(settings),
        embedder=FakeEmbeddingProvider(),
        reranker=FakeReranker(),
        vector_store=FakeVectorStore(),
        llm_router=FakeLLMRouter(),
    )
    svc.setup(passphrase)
    return svc


@pytest.fixture()
def corpus() -> list[dict[str, str]]:
    fixture_path = Path(__file__).resolve().parent.parent / "fixtures" / "corpus.json"
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture()
def populated_service(service: BrowserHistoryRAGService, corpus: list[dict[str, str]], passphrase: str) -> BrowserHistoryRAGService:
    for entry in corpus:
        service.ingest(
            IngestRequest(
                url=entry["url"],
                title=entry["title"],
                content=entry["content"],
                timestamp=datetime.fromisoformat(entry["timestamp"]),
            ),
            passphrase=passphrase,
        )
    return service
