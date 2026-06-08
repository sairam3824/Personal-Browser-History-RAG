from __future__ import annotations

import math
import re
from collections import Counter

from bhrag.answering import LLMRouter
from bhrag.embeddings import DenseHit
from bhrag.models import Citation, RetrievedChunk


class FakeEmbeddingProvider:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}

    def _vectorize(self, text: str) -> list[float]:
        counts = Counter(re.findall(r"[A-Za-z0-9]{2,}", text.lower()))
        for token in counts:
            if token not in self.vocabulary:
                self.vocabulary[token] = len(self.vocabulary)
        vector = [0.0] * len(self.vocabulary)
        for token, count in counts.items():
            vector[self.vocabulary[token]] = float(count)
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


class FakeVectorStore:
    def __init__(self) -> None:
        self.records: dict[str, list[float]] = {}

    def upsert(self, *, ids, documents, embeddings, metadatas) -> None:
        for chunk_id, embedding in zip(ids, embeddings):
            self.records[chunk_id] = embedding

    def query(self, query_embedding: list[float], n_results: int) -> list[DenseHit]:
        hits: list[DenseHit] = []
        for chunk_id, embedding in self.records.items():
            length = max(len(query_embedding), len(embedding))
            left = query_embedding + [0.0] * (length - len(query_embedding))
            right = embedding + [0.0] * (length - len(embedding))
            score = sum(a * b for a, b in zip(left, right))
            hits.append(DenseHit(chunk_id=chunk_id, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:n_results]

    def wipe(self) -> None:
        self.records.clear()


class FakeReranker:
    def rerank(self, query: str, passages: list[str]) -> list[float]:
        query_terms = set(re.findall(r"[A-Za-z0-9]{2,}", query.lower()))
        scores = []
        for passage in passages:
            passage_terms = set(re.findall(r"[A-Za-z0-9]{2,}", passage.lower()))
            scores.append(float(len(query_terms & passage_terms)))
        return scores


class FakeLLMRouter(LLMRouter):
    def __init__(self) -> None:
        pass

    def answer(self, *, engine, question: str, chunks: list[RetrievedChunk], citations: list[Citation], anthropic_api_key=None) -> str:
        if not chunks:
            return "No matches found."
        return f"{chunks[0].title}: {chunks[0].snippet}"

    def label_cluster(self, docs: list[str], *, anthropic_api_key=None) -> str:
        words = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", " ".join(docs).lower())
        return " ".join(words[:3]) if words else "topic"
