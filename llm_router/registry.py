"""Model registry loading and filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import yaml

from .models import ModelProfile, RoutingPolicy, TaskProfile


class ModelRegistry:
    def __init__(self, models: Iterable[ModelProfile]):
        self._models = list(models)

    @property
    def models(self) -> List[ModelProfile]:
        return list(self._models)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelRegistry":
        data = yaml.safe_load(Path(path).read_text())
        models = [ModelProfile(**item) for item in data.get("models", [])]
        return cls(models)

    def filter(self, task: TaskProfile, policy: RoutingPolicy) -> List[ModelProfile]:
        candidates = []
        for model in self._models:
            if policy.allowed_providers and model.provider not in policy.allowed_providers:
                continue
            if model.provider in policy.blocked_providers:
                continue
            if policy.require_tool_support and not model.supports_tools:
                continue
            if policy.require_vision and not model.supports_vision:
                continue
            if policy.require_audio and not model.supports_audio:
                continue
            if task.requires_vision and not model.supports_vision:
                continue
            if task.requires_audio and not model.supports_audio:
                continue
            if task.tools and not model.supports_tools:
                continue
            if task.input_tokens and task.input_tokens > model.context_window:
                continue
            if policy.max_cost_per_1k_tokens is not None:
                if model.cost_per_1k_input > policy.max_cost_per_1k_tokens:
                    continue
            candidates.append(model)
        return candidates

    def get(self, name: str) -> Optional[ModelProfile]:
        for model in self._models:
            if model.name == name:
                return model
        return None
