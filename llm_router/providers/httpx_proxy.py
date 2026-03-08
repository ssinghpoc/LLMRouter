"""HTTP proxy helper for upstream LLM APIs."""

from __future__ import annotations

from typing import Any, Dict

from ..models import ModelProfile


class HttpxProxyProvider:
    def build_headers(self, model: ModelProfile, defaults: Dict[str, Any]) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if model.api_variant == "anthropic":
            api_key = model.metadata.get("api_key") or defaults.get("anthropic_api_key")
            if api_key:
                headers["x-api-key"] = api_key
            headers["anthropic-version"] = model.metadata.get(
                "anthropic_version", defaults.get("anthropic_version")
            )
        else:
            api_key = model.metadata.get("api_key") or defaults.get("openai_api_key")
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def build_base_url(self, model: ModelProfile, defaults: Dict[str, Any]) -> str:
        if model.api_variant == "anthropic":
            return model.metadata.get("base_url") or defaults.get("anthropic_base_url")
        return model.metadata.get("base_url") or defaults.get("openai_base_url")
