from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable

from bhrag.embeddings import EmbeddingProvider, Reranker, VectorStore
from bhrag.models import RetrievedChunk
from bhrag.storage import EncryptedSQLiteStore


def _reciprocal_rank(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def _make_snippet(text: str, query: str, width: int = 220) -> str:
    lowered = text.lower()
    for term in re.findall(r"[a-zA-Z0-9]{3,}", query.lower()):
        index = lowered.find(term)
        if index >= 0:
            start = max(0, index - width // 3)
            end = min(len(text), start + width)
            return text[start:end].strip()
    return text[:width].strip()


class HybridRetriever:
    def __init__(
        self,
        *,
        storage: EncryptedSQLiteStore,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        reranker: Reranker,
    ) -> None:
        self.storage = storage
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, *, passphrase: str, query: str, top_k: int) -> list[RetrievedChunk]:
        initial_k = max(12, top_k * 3)
        hybrid_scores: dict[str, float] = defaultdict(float)

        bm25_hits = self.storage.bm25_search(passphrase, query, limit=initial_k)
        for rank, (chunk_id, _score) in enumerate(bm25_hits, start=1):
            hybrid_scores[chunk_id] += _reciprocal_rank(rank)

        dense_hits = self.vector_store.query(self.embedder.embed_query(query), n_results=initial_k)
        for rank, hit in enumerate(dense_hits, start=1):
            hybrid_scores[hit.chunk_id] += _reciprocal_rank(rank) + max(0.0, hit.score) * 0.25

        ranked_ids = [chunk_id for chunk_id, _score in sorted(hybrid_scores.items(), key=lambda item: item[1], reverse=True)]
        chunks = self.storage.fetch_chunks(passphrase, ranked_ids[:initial_k])
        by_id = {chunk.id: chunk for chunk in chunks}
        ordered = [by_id[chunk_id] for chunk_id in ranked_ids if chunk_id in by_id]

        rerank_scores = self.reranker.rerank(query, [chunk.text for chunk in ordered])
        for chunk, score in zip(ordered, rerank_scores):
            chunk.hybrid_score = hybrid_scores.get(chunk.id, 0.0)
            chunk.rerank_score = float(score)
            chunk.snippet = _make_snippet(chunk.text, query)

        ordered.sort(key=lambda chunk: (chunk.rerank_score, chunk.hybrid_score), reverse=True)
        return ordered[:top_k]
