"""Strategy interface for scoring models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import ModelProfile, RoutingPolicy, TaskProfile


class Strategy(ABC):
    @abstractmethod
    def score(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> float:
        """Return a score in [0, 1]."""

    def explain(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> str:
        return ""
