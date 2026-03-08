"""Threshold-based strategy inspired by weak/strong routing."""

from __future__ import annotations

from ..models import ModelProfile, RoutingPolicy, TaskProfile
from .base import Strategy
from .heuristic import _complexity_score


class ThresholdStrategy(Strategy):
    def __init__(self, quality_key: str = "quality"):
        self.quality_key = quality_key

    def score(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> float:
        complexity = _complexity_score(task)
        quality = float(model.metadata.get(self.quality_key, 0.5))
        return max(0.0, 1.0 - abs(complexity - quality))

    def explain(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> str:
        complexity = _complexity_score(task)
        quality = float(model.metadata.get(self.quality_key, 0.5))
        return f"threshold: complexity={complexity:.2f}, quality={quality:.2f}"
