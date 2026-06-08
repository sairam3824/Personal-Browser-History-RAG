from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np

from bhrag.answering import LLMRouter
from bhrag.models import StoredPage, TimelineResponse, TimelineTopic, TimelineWeek


def _week_start(value: datetime) -> datetime:
    value = value.astimezone(UTC)
    return (value - timedelta(days=value.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    width = max(len(left), len(right))
    left_array = np.array(left + [0.0] * (width - len(left)), dtype=float)
    right_array = np.array(right + [0.0] * (width - len(right)), dtype=float)
    denominator = np.linalg.norm(left_array) * np.linalg.norm(right_array)
    if denominator == 0:
        return 0.0
    return float(np.dot(left_array, right_array) / denominator)


def _mean_embedding(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    width = max(len(vector) for vector in vectors)
    matrix = np.array([vector + [0.0] * (width - len(vector)) for vector in vectors], dtype=float)
    centroid = matrix.mean(axis=0)
    norm = np.linalg.norm(centroid)
    return centroid.tolist() if norm == 0 else (centroid / norm).tolist()


@dataclass(slots=True)
class TopicCluster:
    centroid: list[float]
    pages: list[StoredPage] = field(default_factory=list)


def build_timeline(
    *,
    pages: list[StoredPage],
    llm_router: LLMRouter,
    anthropic_api_key: str | None = None,
    threshold: float = 0.78,
) -> TimelineResponse:
    buckets: dict[str, list[StoredPage]] = defaultdict(list)
    for page in pages:
        buckets[_week_start(page.retrieved_at).date().isoformat()].append(page)

    weeks: list[TimelineWeek] = []
    for week_key in sorted(buckets.keys(), reverse=True):
        clusters: list[TopicCluster] = []
        for page in buckets[week_key]:
            matched = False
            for cluster in clusters:
                if _cosine_similarity(cluster.centroid, page.embedding) >= threshold:
                    cluster.pages.append(page)
                    cluster.centroid = _mean_embedding([item.embedding for item in cluster.pages])
                    matched = True
                    break
            if not matched:
                clusters.append(TopicCluster(centroid=page.embedding, pages=[page]))

        topics: list[TimelineTopic] = []
        for cluster in sorted(clusters, key=lambda item: len(item.pages), reverse=True):
            docs = [f"{page.title}: {page.content[:300]}" for page in cluster.pages]
            label = llm_router.label_cluster(docs, anthropic_api_key=anthropic_api_key)
            topics.append(
                TimelineTopic(
                    label=label,
                    count=len(cluster.pages),
                    urls=[page.url for page in cluster.pages[:5]],
                    titles=[page.title for page in cluster.pages[:5]],
                )
            )

        weeks.append(TimelineWeek(week_start=week_key, topics=topics))

    return TimelineResponse(weeks=weeks)
