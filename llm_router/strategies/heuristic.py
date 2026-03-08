"""Heuristic routing strategy."""

from __future__ import annotations

import math

from ..models import ModelProfile, RoutingPolicy, TaskProfile
from .base import Strategy

_REASONING_MAP = {"low": 0.2, "medium": 0.5, "high": 0.9}
_LATENCY_MAP = {"low": 0.9, "medium": 0.6, "high": 0.3}


def _tier_value(tier: str, mapping: dict[str, float], default: float) -> float:
    return mapping.get(tier.lower(), default)


def _complexity_score(task: TaskProfile) -> float:
    prompt_len = len(task.prompt)
    tokens = task.input_tokens or max(1, prompt_len // 4)
    length_score = min(tokens / 2000, 1.0)
    tool_score = 0.15 if task.tools else 0.0
    output_score = min(task.expected_output_tokens / 1000, 1.0) * 0.2
    keyword_score = 0.0
    lowered = task.prompt.lower()
    if any(k in lowered for k in ["analyze", "prove", "optimize", "reason", "derive", "complex"]):
        keyword_score += 0.2
    if any(k in lowered for k in ["summarize", "list", "extract", "classify"]):
        keyword_score += 0.05
    return min(1.0, length_score * 0.6 + tool_score + output_score + keyword_score)


class HeuristicStrategy(Strategy):
    def score(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> float:
        complexity = _complexity_score(task)
        reasoning = _tier_value(model.reasoning_tier, _REASONING_MAP, 0.5)
        latency = _tier_value(model.latency_tier, _LATENCY_MAP, 0.6)

        # Favor higher reasoning for complex tasks, lower for simple tasks.
        reasoning_fit = 1.0 - abs(complexity - reasoning)
        latency_fit = latency if policy.prefer_latency_tier is None else (
            1.0 - abs(_tier_value(policy.prefer_latency_tier, _LATENCY_MAP, 0.6) - latency)
        )

        tool_bonus = 0.1 if (task.tools and model.supports_tools) else 0.0
        vision_bonus = 0.1 if (task.requires_vision and model.supports_vision) else 0.0
        audio_bonus = 0.1 if (task.requires_audio and model.supports_audio) else 0.0

        raw = (reasoning_fit * 0.6) + (latency_fit * 0.2) + tool_bonus + vision_bonus + audio_bonus
        return max(0.0, min(1.0, raw))

    def explain(self, task: TaskProfile, model: ModelProfile, policy: RoutingPolicy) -> str:
        complexity = _complexity_score(task)
        return (
            f"heuristic: complexity={complexity:.2f}, reasoning_tier={model.reasoning_tier}, "
            f"latency_tier={model.latency_tier}"
        )
