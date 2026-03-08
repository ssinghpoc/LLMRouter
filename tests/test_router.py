from llm_router import ModelRegistry, Router, RoutingPolicy, TaskProfile
from llm_router.models import ModelProfile


def test_router_selects_candidate():
    registry = ModelRegistry(
        [
            ModelProfile(
                name="small",
                provider="test",
                context_window=8000,
                supports_tools=False,
                reasoning_tier="low",
                latency_tier="low",
                metadata={"quality": 0.3},
            ),
            ModelProfile(
                name="large",
                provider="test",
                context_window=8000,
                supports_tools=True,
                reasoning_tier="high",
                latency_tier="high",
                metadata={"quality": 0.9},
            ),
        ]
    )

    policy = RoutingPolicy(require_tool_support=True)
    router = Router(registry=registry, policy=policy)

    task = TaskProfile(prompt="Analyze complex data and explain.", tools=["retrieval"])
    decision = router.route(task)

    assert decision.model == "large"
