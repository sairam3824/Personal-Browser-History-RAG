from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime
from urllib.parse import urlparse

from bhrag.answering import LLMRouter
from bhrag.chunking import chunk_text, normalize_text
from bhrag.config import AppSettings, RuntimeConfig, load_runtime_config, load_settings, save_runtime_config
from bhrag.embeddings import BGECrossEncoderReranker, ChromaVectorStore, SentenceTransformerEmbeddingProvider, average_embedding
from bhrag.models import (
    ChunkRecord,
    Citation,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StatsResponse,
    StatusResponse,
    TimelineResponse,
    WipeResponse,
)
from bhrag.retrieval import HybridRetriever
from bhrag.security import generate_salt, hash_passphrase, verify_passphrase
from bhrag.storage import EncryptedSQLiteStore, StorageError
from bhrag.timeline import build_timeline


class BrowserHistoryRAGService:
    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        storage: EncryptedSQLiteStore | None = None,
        embedder=None,
        reranker=None,
        vector_store=None,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.runtime_config: RuntimeConfig = load_runtime_config(self.settings)
        self.storage = storage or EncryptedSQLiteStore(self.settings)
        self.embedder = embedder or SentenceTransformerEmbeddingProvider(self.settings)
        self.reranker = reranker or BGECrossEncoderReranker(self.settings)
        self.vector_store = vector_store or ChromaVectorStore(self.settings)
        self.llm_router = llm_router or LLMRouter(self.settings)
        self.retriever = HybridRetriever(
            storage=self.storage,
            vector_store=self.vector_store,
            embedder=self.embedder,
            reranker=self.reranker,
        )

    def status(self, passphrase: str | None = None) -> StatusResponse:
        stats = {"pages": 0, "chunks": 0, "top_domains": []}
        if self.runtime_config.configured and passphrase:
            try:
                self._ensure_passphrase(passphrase)
                stats = self.storage.stats(passphrase)
            except Exception:
                stats = {"pages": 0, "chunks": 0, "top_domains": []}
        return StatusResponse(
            configured=self.runtime_config.configured,
            sqlcipher_enabled=self.storage.sqlcipher_enabled,
            data_root=str(self.settings.data_root),
            pages=int(stats["pages"]),
            chunks=int(stats["chunks"]),
        )

    def setup(self, passphrase: str) -> StatusResponse:
        if self.runtime_config.configured:
            self._ensure_passphrase(passphrase)
            return self.status(passphrase)

        salt = generate_salt()
        next_config = RuntimeConfig(
            configured=True,
            passphrase_salt=salt,
            passphrase_hash=hash_passphrase(passphrase, salt),
        )
        self.storage.validate_passphrase(passphrase)
        self.runtime_config = next_config
        save_runtime_config(self.settings, self.runtime_config)
        return self.status(passphrase)

    def ingest(self, request: IngestRequest, *, passphrase: str) -> IngestResponse:
        self._ensure_passphrase(passphrase)
        cleaned = normalize_text(request.content)
        page_chunks = chunk_text(cleaned)
        if not page_chunks:
            raise ValueError("No readable text content found to index.")

        content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        existing_page_id = self.storage.find_page_by_url_hash(
            passphrase,
            url=request.url,
            content_hash=content_hash,
        )
        if existing_page_id:
            return IngestResponse(page_id=existing_page_id, chunks_indexed=0, duplicated=True)

        page_id = str(uuid.uuid4())
        chunk_records: list[ChunkRecord] = []
        for chunk in page_chunks:
            chunk_records.append(
                ChunkRecord(
                    id=str(uuid.uuid4()),
                    page_id=page_id,
                    url=request.url,
                    title=request.title,
                    text=chunk.text,
                    timestamp=request.timestamp,
                    token_count=chunk.token_count,
                    domain=urlparse(request.url).netloc,
                )
            )

        chunk_embeddings = self.embedder.embed_texts([chunk.text for chunk in chunk_records])
        self.storage.store_page(
            passphrase,
            url=request.url,
            title=request.title,
            content=cleaned,
            timestamp=request.timestamp.astimezone(UTC),
            content_hash=content_hash,
            page_embedding=average_embedding(chunk_embeddings),
            chunks=chunk_records,
        )
        self.vector_store.upsert(
            ids=[chunk.id for chunk in chunk_records],
            documents=[chunk.text for chunk in chunk_records],
            embeddings=chunk_embeddings,
            metadatas=[
                {
                    "page_id": chunk.page_id,
                    "url": chunk.url,
                    "title": chunk.title,
                    "timestamp": chunk.timestamp.isoformat(),
                }
                for chunk in chunk_records
            ],
        )

        return IngestResponse(page_id=page_id, chunks_indexed=len(chunk_records), duplicated=False)

    def query(self, request: QueryRequest, *, passphrase: str) -> QueryResponse:
        self._ensure_passphrase(passphrase)
        chunks = self.retriever.retrieve(passphrase=passphrase, query=request.question, top_k=request.top_k)
        if not chunks:
            return QueryResponse(answer="I couldn't find a relevant page in your local history yet.", citations=[])
        citations = [
            Citation(
                url=chunk.url,
                title=chunk.title,
                snippet=chunk.snippet,
                retrieved_at=chunk.retrieved_at,
            )
            for chunk in chunks
        ]
        answer = self.llm_router.answer(
            engine=request.engine,
            question=request.question,
            chunks=chunks,
            citations=citations,
            anthropic_api_key=request.anthropic_api_key,
        )
        return QueryResponse(answer=answer, citations=citations)

    def timeline(self, *, passphrase: str, weeks: int = 12, anthropic_api_key: str | None = None) -> TimelineResponse:
        self._ensure_passphrase(passphrase)
        pages = self.storage.load_pages_for_timeline(passphrase, weeks)
        return build_timeline(pages=pages, llm_router=self.llm_router, anthropic_api_key=anthropic_api_key)

    def stats_response(self, *, passphrase: str) -> StatsResponse:
        self._ensure_passphrase(passphrase)
        stats = self.storage.stats(passphrase)
        return StatsResponse(**stats)

    def wipe(self, *, passphrase: str) -> WipeResponse:
        self._ensure_passphrase(passphrase)
        self.storage.wipe(passphrase)
        self.vector_store.wipe()
        return WipeResponse(deleted=True)

    def _ensure_passphrase(self, passphrase: str) -> None:
        if not self.runtime_config.configured:
            raise StorageError("Server has not been configured. Call /setup first.")
        if not self.runtime_config.passphrase_salt or not self.runtime_config.passphrase_hash:
            raise StorageError("Runtime config is missing passphrase metadata.")
        if not verify_passphrase(passphrase, self.runtime_config.passphrase_salt, self.runtime_config.passphrase_hash):
            raise StorageError("Invalid passphrase.")
        self.storage.validate_passphrase(passphrase)
