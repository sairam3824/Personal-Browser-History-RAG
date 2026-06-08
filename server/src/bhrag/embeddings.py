from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from bhrag.config import AppSettings


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class Reranker(Protocol):
    def rerank(self, query: str, passages: list[str]) -> list[float]:
        ...


@dataclass(slots=True)
class DenseHit:
    chunk_id: str
    score: float


class VectorStore(Protocol):
    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, str]],
    ) -> None:
        ...

    def query(self, query_embedding: list[float], n_results: int) -> list[DenseHit]:
        ...

    def wipe(self) -> None:
        ...


class SentenceTransformerEmbeddingProvider:
    def __init__(self, settings: AppSettings) -> None:
        self.model_name = settings.embedding_model
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        matrix = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [row.tolist() if hasattr(row, "tolist") else list(row) for row in matrix]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class BGECrossEncoderReranker:
    def __init__(self, settings: AppSettings) -> None:
        self.model_name = settings.reranker_model
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        try:
            model = self._load_model()
            pairs = [[query, passage] for passage in passages]
            scores = model.predict(pairs)
            return [float(score) for score in scores]
        except Exception:
            query_terms = set(query.lower().split())
            return [float(len(query_terms & set(passage.lower().split()))) for passage in passages]


class ChromaVectorStore:
    def __init__(self, settings: AppSettings, collection_name: str = "history_chunks") -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, str]],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)

    def query(self, query_embedding: list[float], n_results: int) -> list[DenseHit]:
        if not query_embedding:
            return []
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["distances"],
        )
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return [DenseHit(chunk_id=chunk_id, score=float(1.0 - distance)) for chunk_id, distance in zip(ids, distances)]

    def wipe(self) -> None:
        items = self.collection.get(include=[])
        ids = items.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)


def average_embedding(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    matrix = np.array(vectors, dtype=float)
    centroid = matrix.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm == 0:
        return centroid.tolist()
    return (centroid / norm).tolist()
