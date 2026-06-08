from __future__ import annotations

import re
from collections import Counter

import httpx

from bhrag.config import AppSettings
from bhrag.models import AnswerEngine, Citation, RetrievedChunk


STOPWORDS = {
    "about",
    "after",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "was",
    "with",
}


def _build_context(chunks: list[RetrievedChunk]) -> str:
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(f"[{index}] {chunk.title} ({chunk.url})\n{chunk.text}")
    return "\n\n".join(parts)


def _fallback_extract(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "I couldn't find a relevant page in your local history yet."

    query_terms = {term for term in re.findall(r"[A-Za-z0-9]{3,}", question.lower()) if term not in STOPWORDS}
    best = chunks[0]
    best_score = -1
    best_sentence = ""

    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
        for sentence in sentences:
            lowered = sentence.lower()
            score = sum(term in lowered for term in query_terms)
            if score > best_score:
                best_score = score
                best = chunk
                best_sentence = sentence.strip()

    if best_sentence:
        return f"{best_sentence} Source: {best.title}."
    return f"The closest match is {best.title}, which discusses: {best.snippet}"


class LLMRouter:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def answer(
        self,
        *,
        engine: AnswerEngine,
        question: str,
        chunks: list[RetrievedChunk],
        citations: list[Citation],
        anthropic_api_key: str | None = None,
    ) -> str:
        if engine == "anthropic" and anthropic_api_key:
            try:
                return self._answer_with_anthropic(question, chunks, anthropic_api_key)
            except Exception:
                return _fallback_extract(question, chunks)

        try:
            return self._answer_locally(question, chunks)
        except Exception:
            return _fallback_extract(question, chunks)

    def label_cluster(self, docs: list[str], *, anthropic_api_key: str | None = None) -> str:
        try:
            prompt = (
                "Create a concise 2 to 5 word topic label for these browsing-history notes.\n\n"
                + "\n".join(f"- {doc[:240]}" for doc in docs[:6])
            )
            if anthropic_api_key:
                return self._anthropic_completion(prompt, anthropic_api_key, max_tokens=32)
            return self._local_completion(prompt, max_tokens=32)
        except Exception:
            return self._keyword_label(docs)

    def _answer_locally(self, question: str, chunks: list[RetrievedChunk]) -> str:
        prompt = (
            "Answer the user's question using only the provided browsing-history excerpts. "
            "Be concise, mention uncertainty when needed, and cite titles naturally.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{_build_context(chunks)}"
        )
        return self._local_completion(prompt, max_tokens=400)

    def _answer_with_anthropic(self, question: str, chunks: list[RetrievedChunk], api_key: str) -> str:
        prompt = (
            "Answer the user's question using only the provided browsing-history excerpts. "
            "Be concise and grounded.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{_build_context(chunks)}"
        )
        return self._anthropic_completion(prompt, api_key, max_tokens=400)

    def _local_completion(self, prompt: str, max_tokens: int) -> str:
        backend = self.settings.local_llm_backend
        if backend in {"auto", "ollama"}:
            try:
                return self._ollama_completion(prompt, max_tokens=max_tokens)
            except Exception:
                if backend == "ollama":
                    raise
        if backend in {"auto", "mlx"}:
            return self._mlx_completion(prompt, max_tokens=max_tokens)
        raise RuntimeError("No local backend available.")

    def _ollama_completion(self, prompt: str, *, max_tokens: int) -> str:
        response = httpx.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": self.settings.local_model,
                "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"num_predict": max_tokens},
            },
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"].strip()

    def _mlx_completion(self, prompt: str, *, max_tokens: int) -> str:
        from mlx_lm import generate, load

        model, tokenizer = load(self.settings.local_model)
        result = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens)
        return str(result).strip()

    def _anthropic_completion(self, prompt: str, api_key: str, *, max_tokens: int) -> str:
        from anthropic import Anthropic

        client = Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-3-5-haiku-latest",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text_blocks = [block.text for block in message.content if getattr(block, "type", "") == "text"]
        return "\n".join(text_blocks).strip()

    def _keyword_label(self, docs: list[str]) -> str:
        counter: Counter[str] = Counter()
        for doc in docs:
            for term in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", doc.lower()):
                if term in STOPWORDS:
                    continue
                counter[term] += 1
        top = [term.replace("-", " ") for term, _count in counter.most_common(3)]
        return " / ".join(top) if top else "Browsing topic"
