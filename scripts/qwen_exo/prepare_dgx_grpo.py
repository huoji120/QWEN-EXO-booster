"""Prepare a CPU-only native DGX GRPO batch; never collect or train."""

import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from qwen_exo_booster.native_dgx_grpo_data import prepare_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, help="Captured rollout JSONL")
    parser.add_argument("--scores", required=True, help="Independent judge score JSONL")
    parser.add_argument("--output", required=True, help="New batch JSON; must not exist")
    parser.add_argument("--expected-tasks", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts per task, minimum two")
    parser.add_argument("--max-tokens", type=int, default=262144, help="Entire settled trajectory budget; never crop")
    args = parser.parse_args()
    summary = prepare_batch(
        args.rollouts, args.scores, args.output,
        expected_tasks=args.expected_tasks, group_size=args.group_size, max_tokens=args.max_tokens,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
