# LLM Router

A Python SDK + FastAPI gateway that routes tasks to the best-fit LLM model based on complexity, cost, latency, and policy.

## Why this design
- **Drop-in gateway**: point any OpenAI/Anthropic-compatible client at the router.
- **In-process SDK**: embed routing inside apps that need low latency.
- **Framework adapters**: start with LangGraph + ADK, extend for others.

## Quickstart (SDK)
```bash
pip install -e .
```

```python
from llm_router import ModelRegistry, Router, RoutingPolicy, TaskProfile

registry = ModelRegistry.from_yaml("models.yaml")
policy = RoutingPolicy(require_tool_support=True, max_cost_per_1k_tokens=0.02)
router = Router(registry=registry, policy=policy)

task = TaskProfile(prompt="Summarize a contract and list risks", tools=["retrieval"], expected_output_tokens=400)
print(router.route(task).model_dump())
```

## Quickstart (Gateway)
```bash
pip install -e ".[server]"
export LLM_ROUTER_MODELS=models.yaml
uvicorn llm_router.server.app:app --host 0.0.0.0 --port 8000
```

Install all runtime deps (SDK + gateway + LangGraph adapter deps):
```bash
pip install -r requirements.txt
```

Using `.env` (optional):
```bash
uvicorn llm_router.server.app:app --host 0.0.0.0 --port 8000 --env-file .env
```

Example request:
```python
import httpx
payload = {
    "model": "router",
    "messages": [{"role": "user", "content": "Draft a product update."}],
    "max_tokens": 128,
}
resp = httpx.post("http://localhost:8000/v1/chat/completions", json=payload)
print(resp.headers.get("x-llm-router-model"))
print(resp.json())
```

The gateway adds headers:
- `x-llm-router-model`: selected model
- `x-llm-router-score`: routing score
- `x-llm-router-attempts`: number of attempts
- `x-llm-router-fallback`: `true` if a fallback model was used

Routing mode header:
- `X-LLM-Router-Mode: route` (default) or `passthrough` to force the provided `model`.

## Configuration
- `LLM_ROUTER_MODELS`: path to `models.yaml`
- `LLM_ROUTER_POLICY`: JSON string or path to YAML policy file
- `LLM_ROUTER_MAX_FALLBACKS`: max fallback attempts (default: 2)
- `LLM_ROUTER_RETRY_STATUSES`: comma-separated HTTP status codes that trigger retry (default: 408,409,425,429,500,502,503,504)
- `LLM_ROUTER_HEALTH_TTL`: provider health cache TTL seconds (default: 30)
- `LLM_ROUTER_HEALTH_TIMEOUT`: provider health check timeout seconds (default: 3)
- `LLM_ROUTER_CIRCUIT_BREAKER_SECONDS`: disable unhealthy models for N seconds (default: 30)
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_VERSION`

### models.yaml (example)
```yaml
models:
  - name: gpt-4o-mini
    provider: openai
    context_window: 128000
    supports_tools: true
    cost_per_1k_input: 0.003
    cost_per_1k_output: 0.006
    latency_tier: low
    reasoning_tier: medium
    api_variant: openai
    metadata:
      upstream_model: gpt-4o-mini
      quality: 0.6
```

## Framework adapters
### LangGraph
Use the OpenAI-compatible gateway with LangChain-based models:
```python
from llm_router.adapters.langgraph import make_langgraph_chat_model

llm = make_langgraph_chat_model(base_url="http://localhost:8000", api_key="", model="router")
```

### ADK
Use the generic client wrapper in custom LLM hooks:
```python
from llm_router.adapters.adk import RouterClient

client = RouterClient(base_url="http://localhost:8000", api_variant="openai")
response = client.chat([{"role": "user", "content": "Draft a short email"}])
```

## Roadmap ideas
- Training + calibration harness
- Fine-grained routing policies (privacy tiers, data residency)
- Circuit breaker + adaptive retry policy
- More adapters (AutoGen, CrewAI, LlamaIndex)

## Health checks
The gateway exposes a provider reachability endpoint:
```bash
GET /health/providers
```
It returns connectivity status for configured provider base URLs. You can override per-model health check URLs via `metadata.healthcheck_url` in `models.yaml`.

To validate API keys are configured (without exposing them):
```bash
GET /health/config
```

## Circuit breaker
If an upstream request fails with a retriable error or network failure, the model is marked unhealthy and skipped for the next `LLM_ROUTER_CIRCUIT_BREAKER_SECONDS`. If all candidates are unhealthy, the router will still attempt them in order.
