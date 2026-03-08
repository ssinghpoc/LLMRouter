"""LangGraph integration helpers.

These helpers use the OpenAI-compatible gateway so LangGraph works by just
pointing its model client at the router server.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def make_langgraph_chat_model(
    base_url: str,
    api_key: Optional[str] = None,
    model: str = "router",
    mode: str = "route",
    **kwargs: Any,
):
    """Return a LangChain ChatOpenAI instance configured for the router gateway.

    Requires: langchain-openai.
    """
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Install langchain-openai to use the LangGraph adapter."
        ) from exc

    headers: Dict[str, str] = {"X-LLM-Router-Mode": mode}
    return ChatOpenAI(base_url=base_url, api_key=api_key, model=model, default_headers=headers, **kwargs)


def make_langgraph_anthropic_chat_model(
    base_url: str,
    api_key: Optional[str] = None,
    model: str = "router",
    mode: str = "route",
    **kwargs: Any,
):
    """Return a LangChain ChatAnthropic instance configured for the router gateway.

    Requires: langchain-anthropic.
    """
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Install langchain-anthropic to use the LangGraph adapter."
        ) from exc

    headers: Dict[str, str] = {"X-LLM-Router-Mode": mode}
    return ChatAnthropic(base_url=base_url, api_key=api_key, model=model, default_headers=headers, **kwargs)
