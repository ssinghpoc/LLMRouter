"""ADK-friendly client wrapper for the router gateway.

This adapter intentionally avoids hard dependencies on a specific ADK package
and provides a minimal interface (sync + async) you can plug into custom
LLM hooks in ADK.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import httpx


class RouterClient:
    def __init__(
        self,
        base_url: str,
        api_variant: str = "openai",
        api_key: Optional[str] = None,
        mode: str = "route",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_variant = api_variant
        self.api_key = api_key
        self.mode = mode
        self.timeout = timeout

    def _headers(self) -> Dict[str, str]:
        headers = {"X-LLM-Router-Mode": self.mode}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def chat(self, messages: Iterable[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        payload = {"messages": list(messages), **kwargs}
        if self.api_variant == "anthropic":
            url = f"{self.base_url}/v1/messages"
        else:
            url = f"{self.base_url}/v1/chat/completions"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=self._headers(), json=payload)
        resp.raise_for_status()
        return resp.json()

    async def achat(self, messages: Iterable[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
        payload = {"messages": list(messages), **kwargs}
        if self.api_variant == "anthropic":
            url = f"{self.base_url}/v1/messages"
        else:
            url = f"{self.base_url}/v1/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
        resp.raise_for_status()
        return resp.json()
