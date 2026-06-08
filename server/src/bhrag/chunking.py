from __future__ import annotations

import re
from dataclasses import dataclass


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(slots=True)
class TextChunk:
    index: int
    text: str
    token_count: int


def normalize_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def detokenize(tokens: list[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[TextChunk]:
    normalized = normalize_text(text)
    tokens = tokenize(normalized)
    if not tokens:
        return []

    chunks: list[TextChunk] = []
    start = 0
    step = max(1, chunk_size - overlap)
    index = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        chunks.append(TextChunk(index=index, text=detokenize(window), token_count=len(window)))
        index += 1
        start += step

    return chunks
