"""Server configuration loading."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

import yaml

from ..models import RoutingPolicy
from ..registry import ModelRegistry


def _load_policy(raw: str | None) -> RoutingPolicy:
    if not raw:
        return RoutingPolicy()
    path = Path(raw)
    if path.exists():
        data = yaml.safe_load(path.read_text())
        return RoutingPolicy(**(data or {}))
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return RoutingPolicy()
    return RoutingPolicy(**data)


def load_registry_policy() -> tuple[ModelRegistry, RoutingPolicy]:
    models_path = os.getenv("LLM_ROUTER_MODELS", "models.yaml")
    policy_raw = os.getenv("LLM_ROUTER_POLICY")

    registry = ModelRegistry.from_yaml(models_path)
    policy = _load_policy(policy_raw)
    return registry, policy


def load_provider_defaults() -> Dict[str, Any]:
    return {
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "anthropic_base_url": os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        "anthropic_api_key": os.getenv("ANTHROPIC_API_KEY"),
        "anthropic_version": os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
    }


def load_retry_settings() -> Dict[str, Any]:
    max_fallbacks = int(os.getenv("LLM_ROUTER_MAX_FALLBACKS", "2"))
    retry_statuses_raw = os.getenv("LLM_ROUTER_RETRY_STATUSES", "408,409,425,429,500,502,503,504")
    retry_statuses = []
    for item in retry_statuses_raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            retry_statuses.append(int(item))
        except ValueError:
            continue
    return {
        "max_fallbacks": max(0, max_fallbacks),
        "retry_statuses": set(retry_statuses),
    }


def load_health_settings() -> Dict[str, Any]:
    health_ttl = int(os.getenv("LLM_ROUTER_HEALTH_TTL", "30"))
    health_timeout = float(os.getenv("LLM_ROUTER_HEALTH_TIMEOUT", "3"))
    circuit_breaker_seconds = int(os.getenv("LLM_ROUTER_CIRCUIT_BREAKER_SECONDS", "30"))
    return {
        "health_ttl": max(0, health_ttl),
        "health_timeout": max(0.1, health_timeout),
        "circuit_breaker_seconds": max(0, circuit_breaker_seconds),
    }
