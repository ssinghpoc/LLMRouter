"""Router orchestrates scoring and decision making."""

from __future__ import annotations

from typing import Iterable, List, Tuple

from .models import Decision, ModelProfile, RoutingPolicy, TaskProfile
from .registry import ModelRegistry
from .strategies.base import Strategy
from .strategies.heuristic import HeuristicStrategy
from .strategies.threshold import ThresholdStrategy


class Router:
    def __init__(
        self,
        registry: ModelRegistry,
        policy: RoutingPolicy,
        strategies: Iterable[Tuple[Strategy, float]] | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        if strategies is None:
            strategies = [
                (HeuristicStrategy(), 0.6),
                (ThresholdStrategy(), 0.4),
            ]
        self.strategies = list(strategies)

    def route(self, task: TaskProfile) -> Decision:
        candidates = self.registry.filter(task, self.policy)
        if not candidates:
            return Decision(
                model="",
                provider="",
                reason="no candidate models after filtering",
                score=0.0,
                fallback_models=[],
            )

        scored: List[tuple[ModelProfile, float, List[str]]] = []
        for model in candidates:
            score, reasons = self._score_model(task, model)
            scored.append((model, score, reasons))

        scored.sort(key=lambda item: item[1], reverse=True)
        best, best_score, best_reasons = scored[0]
        fallback_models = [m.name for m, _, _ in scored[1:]]

        est_cost = self._estimate_cost(task, best)
        est_latency = self._estimate_latency(best)

        return Decision(
            model=best.name,
            provider=best.provider,
            reason="; ".join(best_reasons),
            score=best_score,
            fallback_models=fallback_models,
            estimated_cost=est_cost,
            estimated_latency_ms=est_latency,
        )

    def _score_model(self, task: TaskProfile, model: ModelProfile) -> tuple[float, List[str]]:
        total = 0.0
        weight_sum = 0.0
        reasons: List[str] = []
        for strategy, weight in self.strategies:
            score = strategy.score(task, model, self.policy)
            total += score * weight
            weight_sum += weight
            explanation = strategy.explain(task, model, self.policy)
            if explanation:
                reasons.append(explanation)
        final_score = total / weight_sum if weight_sum else 0.0
        return final_score, reasons

    def _estimate_cost(self, task: TaskProfile, model: ModelProfile) -> float | None:
        if model.cost_per_1k_input == 0 and model.cost_per_1k_output == 0:
            return None
        input_tokens = task.input_tokens or max(1, len(task.prompt) // 4)
        output_tokens = task.expected_output_tokens
        return (input_tokens / 1000) * model.cost_per_1k_input + (
            output_tokens / 1000
        ) * model.cost_per_1k_output

    def _estimate_latency(self, model: ModelProfile) -> int | None:
        tier = model.latency_tier.lower()
        if tier == "low":
            return 700
        if tier == "high":
            return 2500
        return 1500
