"""Command-line interface."""

from __future__ import annotations

import argparse
import json

from .models import RoutingPolicy, TaskProfile
from .registry import ModelRegistry
from .router import Router


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM Router CLI")
    parser.add_argument("--models", required=True, help="Path to models.yaml")
    parser.add_argument("--prompt", required=True, help="Task prompt")
    parser.add_argument("--tools", nargs="*", default=[], help="Tool names")
    parser.add_argument("--expected-output-tokens", type=int, default=256)
    parser.add_argument("--input-tokens", type=int, default=None)
    parser.add_argument("--require-tools", action="store_true")
    parser.add_argument("--max-cost", type=float, default=None)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    registry = ModelRegistry.from_yaml(args.models)
    policy = RoutingPolicy(
        require_tool_support=args.require_tools,
        max_cost_per_1k_tokens=args.max_cost,
    )
    router = Router(registry=registry, policy=policy)

    task = TaskProfile(
        prompt=args.prompt,
        tools=list(args.tools),
        expected_output_tokens=args.expected_output_tokens,
        input_tokens=args.input_tokens,
    )

    decision = router.route(task)
    print(json.dumps(decision.model_dump(), indent=2))


if __name__ == "__main__":
    main()
