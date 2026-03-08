from llm_router import ModelRegistry, Router, RoutingPolicy, TaskProfile

registry = ModelRegistry.from_yaml("models.yaml")
policy = RoutingPolicy(require_tool_support=True, max_cost_per_1k_tokens=0.02)
router = Router(registry=registry, policy=policy)

task = TaskProfile(
    prompt="Summarize this contract and list key risks.",
    tools=["retrieval"],
    expected_output_tokens=400,
)

decision = router.route(task)
print(decision.model_dump())
