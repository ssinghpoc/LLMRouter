"""Embedding-based strategy (requires user-provided embedder)."""

from __future__ import annotations

from typing import Callable, List

from ..models import ModelProfile, RoutingPolicy, TaskProfile
from .base import Strategy


class EmbeddingStrategy(Strategy):
    def __init__(self, embedder: Callable[[str], List[float]], model_centroids: dict[str, List[float]]):
        self.embedder = embedder
        self.model_centroids = model_centroids

    def score(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> float:
        centroid = self.model_centroids.get(model.name)
        if centroid is None:
            return 0.5
        vec = self.embedder(task.prompt)
        if not vec or len(vec) != len(centroid):
            return 0.5
        dot = sum(a * b for a, b in zip(vec, centroid))
        norm_a = sum(a * a for a in vec) ** 0.5
        norm_b = sum(b * b for b in centroid) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.5
        cosine = dot / (norm_a * norm_b)
        return max(0.0, min(1.0, (cosine + 1.0) / 2.0))

    def explain(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> str:
        return "embedding: cosine similarity"
