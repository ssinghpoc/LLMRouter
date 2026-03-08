"""FastAPI gateway exposing OpenAI/Anthropic-compatible endpoints."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterable, List

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from fastapi.responses import JSONResponse, StreamingResponse

from ..models import Decision, ModelProfile, TaskProfile
from ..registry import ModelRegistry
from ..router import Router
from ..providers.httpx_proxy import HttpxProxyProvider
from .config import (
    load_health_settings,
    load_provider_defaults,
    load_registry_policy,
    load_retry_settings,
)

app = FastAPI(title="LLM Router", version="0.1.0")

_registry, _policy = load_registry_policy()
_defaults = load_provider_defaults()
_proxy = HttpxProxyProvider()
_retry_settings = load_retry_settings()
_max_fallbacks = _retry_settings["max_fallbacks"]
_retry_statuses = _retry_settings["retry_statuses"]
_health_settings = load_health_settings()
_health_ttl = _health_settings["health_ttl"]
_health_timeout = _health_settings["health_timeout"]
_circuit_breaker_seconds = _health_settings["circuit_breaker_seconds"]
_health_cache: Dict[str, Any] = {"timestamp": 0.0, "payload": None}
_unhealthy_models: Dict[str, Dict[str, Any]] = {}


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/health/config")
async def config_health() -> Dict[str, Any]:
    openai_default = _defaults.get("openai_api_key")
    anthropic_default = _defaults.get("anthropic_api_key")

    openai_inline_models = [
        m.name for m in _registry.models if m.api_variant == "openai" and m.metadata.get("api_key")
    ]
    anthropic_inline_models = [
        m.name for m in _registry.models if m.api_variant == "anthropic" and m.metadata.get("api_key")
    ]

    def _is_set(value: Any) -> bool:
        return bool(value and str(value).strip())

    return {
        "models_path": os.getenv("LLM_ROUTER_MODELS", "models.yaml"),
        "models_total": len(_registry.models),
        "openai": {
            "base_url": _defaults.get("openai_base_url"),
            "default_api_key_configured": _is_set(openai_default),
            "models_with_inline_api_key": openai_inline_models,
            "effective_api_key_configured": _is_set(openai_default) or bool(openai_inline_models),
        },
        "anthropic": {
            "base_url": _defaults.get("anthropic_base_url"),
            "default_api_key_configured": _is_set(anthropic_default),
            "models_with_inline_api_key": anthropic_inline_models,
            "effective_api_key_configured": _is_set(anthropic_default) or bool(anthropic_inline_models),
            "version": _defaults.get("anthropic_version"),
        },
        "note": "Gateway uses server-side keys (env or models.yaml metadata.api_key); request Authorization is not forwarded upstream.",
    }


@app.get("/health/providers")
async def provider_health() -> Dict[str, Any]:
    now = time.time()
    if _health_ttl > 0 and _health_cache["payload"]:
        age = now - float(_health_cache["timestamp"])
        if age <= _health_ttl:
            payload = dict(_health_cache["payload"])
            payload["cached"] = True
            payload["age_seconds"] = round(age, 2)
            return payload

    targets = _provider_targets()
    results = []
    async with httpx.AsyncClient(timeout=_health_timeout) as client:
        for target in targets:
            status_code = None
            reachable = False
            error = None
            try:
                resp = await client.get(target["health_url"])
                status_code = resp.status_code
                reachable = True
            except httpx.RequestError as exc:
                error = str(exc)
            results.append(
                {
                    **target,
                    "reachable": reachable,
                    "status_code": status_code,
                    "error": error,
                    "unhealthy_models": _unhealthy_models_for(target["models"]),
                }
            )
    payload = {"ok": all(item["reachable"] for item in results), "providers": results, "cached": False}
    _health_cache["timestamp"] = now
    _health_cache["payload"] = payload
    payload["age_seconds"] = 0
    return payload


def _messages_to_prompt(messages: Iterable[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
            content = " ".join(text_parts)
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _messages_require_vision(messages: Iterable[Dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") in {"image", "image_url", "input_image"}:
                    return True
                if "image_url" in item:
                    return True
        if isinstance(content, dict) and "image_url" in content:
            return True
    return False


def _response_input_to_prompt(payload: Dict[str, Any]) -> str:
    input_data = payload.get("input")
    if isinstance(input_data, str):
        return input_data
    if isinstance(input_data, list):
        parts: List[str] = []
        for item in input_data:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "content" in item:
                content = item.get("content")
                if isinstance(content, str):
                    parts.append(content)
        return "\n".join(parts)
    return ""


def _extract_tools(payload: Dict[str, Any]) -> List[str]:
    tools = []
    for tool in payload.get("tools", []) or []:
        if isinstance(tool, dict) and "name" in tool:
            tools.append(tool["name"])
    for fn in payload.get("functions", []) or []:
        if isinstance(fn, dict) and "name" in fn:
            tools.append(fn["name"])
    return tools


def _build_task_from_openai(payload: Dict[str, Any]) -> TaskProfile:
    if "messages" in payload:
        messages = payload.get("messages", [])
        prompt = _messages_to_prompt(messages)
        requires_vision = _messages_require_vision(messages)
    else:
        prompt = _response_input_to_prompt(payload)
        requires_vision = False
    tools = _extract_tools(payload)
    expected_output = payload.get("max_tokens") or payload.get("max_output_tokens") or 256
    return TaskProfile(
        prompt=prompt,
        tools=tools,
        expected_output_tokens=int(expected_output),
        requires_vision=requires_vision,
    )


def _build_task_from_anthropic(payload: Dict[str, Any]) -> TaskProfile:
    messages = payload.get("messages", [])
    prompt = _messages_to_prompt(messages)
    requires_vision = _messages_require_vision(messages)
    tools = _extract_tools(payload)
    expected_output = payload.get("max_tokens") or 256
    return TaskProfile(
        prompt=prompt,
        tools=tools,
        expected_output_tokens=int(expected_output),
        requires_vision=requires_vision,
    )


def _now() -> float:
    return time.time()


def _is_model_healthy(model_name: str) -> bool:
    info = _unhealthy_models.get(model_name)
    if not info:
        return True
    if info["until"] <= _now():
        _unhealthy_models.pop(model_name, None)
        return True
    return False


def _unhealthy_models_for(model_names: Iterable[str]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for name in model_names:
        info = _unhealthy_models.get(name)
        if not info:
            continue
        if info["until"] <= _now():
            _unhealthy_models.pop(name, None)
            continue
        results.append({"name": name, "until": info["until"], "reason": info["reason"]})
    return results


def _mark_unhealthy(model_name: str, reason: str, status_code: int | None = None) -> None:
    if _circuit_breaker_seconds <= 0:
        return
    _unhealthy_models[model_name] = {
        "until": _now() + _circuit_breaker_seconds,
        "reason": reason,
        "status_code": status_code,
    }


def _prioritize_healthy(models: List[ModelProfile]) -> List[ModelProfile]:
    healthy = [m for m in models if _is_model_healthy(m.name)]
    if not healthy:
        return models
    healthy_names = {m.name for m in healthy}
    unhealthy = [m for m in models if m.name not in healthy_names]
    return healthy + unhealthy


def _provider_targets() -> List[Dict[str, Any]]:
    targets: Dict[str, Dict[str, Any]] = {}
    for model in _registry.models:
        base_url = _proxy.build_base_url(model, _defaults)
        health_url = model.metadata.get("healthcheck_url") or base_url
        key = f"{model.api_variant}:{health_url}"
        if key not in targets:
            targets[key] = {
                "provider": model.provider,
                "api_variant": model.api_variant,
                "base_url": base_url,
                "health_url": health_url,
                "models": [],
            }
        targets[key]["models"].append(model.name)
    return list(targets.values())


def _select_models(
    payload: Dict[str, Any],
    variant: str,
    mode: str,
) -> tuple[List[ModelProfile], Decision]:
    model_hint = payload.get("model")
    if mode == "passthrough" and model_hint:
        model = _registry.get(model_hint)
        if model and model.api_variant == variant:
            decision = Decision(model=model.name, provider=model.provider, reason="passthrough", score=1.0)
            return [model], decision

    if variant == "anthropic":
        task = _build_task_from_anthropic(payload)
    else:
        task = _build_task_from_openai(payload)

    filtered = [m for m in _registry.models if m.api_variant == variant]
    router = Router(ModelRegistry(filtered), _policy)
    decision = router.route(task)

    if not decision.model:
        raise HTTPException(status_code=400, detail="No suitable models found")

    ordered_names = [decision.model] + list(decision.fallback_models)
    models: List[ModelProfile] = []
    for name in ordered_names:
        model = _registry.get(name)
        if model and model.api_variant == variant:
            models.append(model)

    if not models:
        raise HTTPException(status_code=400, detail="Selected models not in registry")
    return _prioritize_healthy(models), decision


def _upstream_model_name(model: ModelProfile) -> str:
    return model.metadata.get("upstream_model", model.name)


def _join_url(base_url: str, endpoint: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1") and endpoint.startswith("/v1/"):
        base = base[: -len("/v1")]
    return f"{base}{endpoint}"


def _inject_headers(response: JSONResponse, model: ModelProfile, decision: Decision, attempts: int) -> None:
    response.headers["x-llm-router-model"] = model.name
    response.headers["x-llm-router-score"] = f"{decision.score:.3f}"
    response.headers["x-llm-router-attempts"] = str(attempts)
    response.headers["x-llm-router-fallback"] = "true" if attempts > 1 else "false"


def _is_retriable(status_code: int) -> bool:
    if status_code in _retry_statuses:
        return True
    return 500 <= status_code < 600


async def _post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
) -> httpx.Response:
    async with httpx.AsyncClient(timeout=60.0) as client:
        return await client.post(url, headers=headers, json=payload)


async def _post_stream_checked(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
) -> tuple[StreamingResponse | None, int | None, str | None]:
    client = httpx.AsyncClient(timeout=60.0)
    stream_cm = client.stream("POST", url, headers=headers, json=payload)
    resp = await stream_cm.__aenter__()
    if resp.status_code >= 400:
        body = await resp.aread()
        await stream_cm.__aexit__(None, None, None)
        await client.aclose()
        text = None
        try:
            text = body.decode("utf-8")
        except Exception:
            text = None
        return None, resp.status_code, text

    async def iterator():
        async for chunk in resp.aiter_bytes():
            yield chunk
        await stream_cm.__aexit__(None, None, None)
        await client.aclose()

    response = StreamingResponse(iterator(), media_type="text/event-stream", status_code=resp.status_code)
    return response, resp.status_code, None


def _safe_json(resp: httpx.Response) -> Dict[str, Any]:
    try:
        return resp.json()
    except Exception:
        return {"error": resp.text}


async def _dispatch_with_fallback(
    models: List[ModelProfile],
    decision: Decision,
    payload: Dict[str, Any],
    endpoint: str,
    mode: str,
) -> tuple[JSONResponse | StreamingResponse, ModelProfile, int]:
    attempts = 0
    errors: List[Dict[str, Any]] = []
    max_attempts = 1 if mode == "passthrough" else min(len(models), 1 + _max_fallbacks)

    for model in models[:max_attempts]:
        attempts += 1
        payload["model"] = _upstream_model_name(model)
        base_url = _proxy.build_base_url(model, _defaults)
        headers = _proxy.build_headers(model, _defaults)
        url = _join_url(base_url, endpoint)

        if payload.get("stream"):
            try:
                response, status_code, error_text = await _post_stream_checked(url, headers, payload)
            except httpx.RequestError as exc:
                _mark_unhealthy(model.name, "request_error")
                errors.append({"model": model.name, "error": str(exc)})
                continue
            if response is None:
                if status_code is not None and not _is_retriable(status_code):
                    raise HTTPException(status_code=status_code, detail=error_text or "Upstream error")
                if status_code is not None:
                    _mark_unhealthy(model.name, "status_code", status_code=status_code)
                errors.append({"model": model.name, "status_code": status_code, "error": error_text})
                continue
            response.headers["x-llm-router-model"] = model.name
            response.headers["x-llm-router-score"] = f"{decision.score:.3f}"
            response.headers["x-llm-router-attempts"] = str(attempts)
            response.headers["x-llm-router-fallback"] = "true" if attempts > 1 else "false"
            return response, model, attempts

        try:
            resp = await _post_json(url, headers, payload)
        except httpx.RequestError as exc:
            _mark_unhealthy(model.name, "request_error")
            errors.append({"model": model.name, "error": str(exc)})
            continue

        if resp.status_code >= 400 and _is_retriable(resp.status_code):
            _mark_unhealthy(model.name, "status_code", status_code=resp.status_code)
            errors.append({"model": model.name, "status_code": resp.status_code, "error": resp.text})
            continue

        response = JSONResponse(status_code=resp.status_code, content=_safe_json(resp))
        _inject_headers(response, model, decision, attempts)
        return response, model, attempts

    raise HTTPException(status_code=502, detail={"message": "All upstream attempts failed", "errors": errors})


@app.post("/v1/chat/completions", response_model=None)
async def openai_chat(
    request: Request,
    x_llm_router_mode: str = Header(default="route"),
) -> Response:
    payload = await request.json()
    models, decision = _select_models(payload, variant="openai", mode=x_llm_router_mode)
    response, _, _ = await _dispatch_with_fallback(
        models, decision, payload, endpoint="/v1/chat/completions", mode=x_llm_router_mode
    )
    return response


@app.post("/v1/responses", response_model=None)
async def openai_responses(
    request: Request,
    x_llm_router_mode: str = Header(default="route"),
) -> Response:
    payload = await request.json()
    models, decision = _select_models(payload, variant="openai", mode=x_llm_router_mode)
    response, _, _ = await _dispatch_with_fallback(
        models, decision, payload, endpoint="/v1/responses", mode=x_llm_router_mode
    )
    return response


@app.post("/v1/messages", response_model=None)
async def anthropic_messages(
    request: Request,
    x_llm_router_mode: str = Header(default="route"),
) -> Response:
    payload = await request.json()
    models, decision = _select_models(payload, variant="anthropic", mode=x_llm_router_mode)
    response, _, _ = await _dispatch_with_fallback(
        models, decision, payload, endpoint="/v1/messages", mode=x_llm_router_mode
    )
    return response


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
