from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


AnswerEngine = Literal["local", "anthropic"]


class IngestRequest(BaseModel):
    url: str
    title: str
    content: str = Field(min_length=1)
    timestamp: datetime


class IngestResponse(BaseModel):
    page_id: str
    chunks_indexed: int
    duplicated: bool = False


class QueryRequest(BaseModel):
    question: str = Field(min_length=2)
    top_k: int = Field(default=8, ge=1, le=20)
    engine: AnswerEngine = "local"
    anthropic_api_key: str | None = None


class Citation(BaseModel):
    url: str
    title: str
    snippet: str
    retrieved_at: datetime


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


class TimelineTopic(BaseModel):
    label: str
    count: int
    urls: list[str]
    titles: list[str]


class TimelineWeek(BaseModel):
    week_start: str
    topics: list[TimelineTopic]


class TimelineResponse(BaseModel):
    weeks: list[TimelineWeek]


class StatsResponse(BaseModel):
    pages: int
    chunks: int
    top_domains: list[dict[str, int | str]]


class SetupRequest(BaseModel):
    passphrase: str = Field(min_length=8)


class WipeResponse(BaseModel):
    deleted: bool


class StatusResponse(BaseModel):
    configured: bool
    sqlcipher_enabled: bool
    data_root: str
    pages: int = 0
    chunks: int = 0


@dataclass(slots=True)
class ChunkRecord:
    id: str
    page_id: str
    url: str
    title: str
    text: str
    timestamp: datetime
    token_count: int
    domain: str


@dataclass(slots=True)
class RetrievedChunk:
    id: str
    page_id: str
    url: str
    title: str
    text: str
    snippet: str
    retrieved_at: datetime
    hybrid_score: float = 0.0
    rerank_score: float = 0.0


@dataclass(slots=True)
class StoredPage:
    id: str
    url: str
    title: str
    content: str
    timestamp: datetime
    retrieved_at: datetime
    embedding: list[float]
