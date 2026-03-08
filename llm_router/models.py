"""Typed models for routing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TaskProfile(BaseModel):
    prompt: str
    tools: List[str] = Field(default_factory=list)
    expected_output_tokens: int = 256
    input_tokens: Optional[int] = None
    requires_vision: bool = False
    requires_audio: bool = False
    latency_sla_ms: Optional[int] = None
    privacy: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ModelProfile(BaseModel):
    name: str
    provider: str
    context_window: int
    supports_tools: bool = False
    supports_vision: bool = False
    supports_audio: bool = False
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    latency_tier: str = "medium"
    reasoning_tier: str = "medium"
    api_variant: str = "openai"  # openai | anthropic | custom
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RoutingPolicy(BaseModel):
    allowed_providers: Optional[List[str]] = None
    blocked_providers: List[str] = Field(default_factory=list)
    max_cost_per_1k_tokens: Optional[float] = None
    max_latency_ms: Optional[int] = None
    require_tool_support: bool = False
    require_vision: bool = False
    require_audio: bool = False
    prefer_reasoning_tier: Optional[str] = None
    prefer_latency_tier: Optional[str] = None
    privacy: Optional[str] = None
    fallback_order: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Decision(BaseModel):
    model: str
    provider: str
    reason: str
    score: float
    fallback_models: List[str] = Field(default_factory=list)
    estimated_cost: Optional[float] = None
    estimated_latency_ms: Optional[int] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
