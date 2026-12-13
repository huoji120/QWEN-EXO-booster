"""CPU-only, fail-closed preparation of immutable native DGX GRPO batches."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROLLOUT_SCHEMA = "native-dgx-grpo-rollout-v1"
SCORE_SCHEMA = "native-dgx-grpo-score-v1"
BATCH_SCHEMA = "native-dgx-grpo-batch-v1"
SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "think_shaping": False,
}
_ACTOR_KEYS = {"adapter_sha256", "profile_config_sha256", "tokenizer_sha256"}
_STEP_KEYS = {
    "input_ids", "output_ids", "old_logprobs", "finish_reason",
    "action_complete", "tools_settled",
}
_ROLLOUT_KEYS = {
    "schema", "task_id", "rollout_id", "actor", "sampling", "memory_enabled",
    "stop_reason", "steps", "final_input_ids",
}
_SCORE_KEYS = {
    "schema", "task_id", "rollout_id", "rollout_sha256", "reward", "evidence",
    "judge_id", "verifier",
}


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _keys(value: Any, keys: set[str], where: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where}: exact fields required: {sorted(keys)}")


def _text(value: Any, where: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: nonempty string required")


def _sha(value: Any, where: str) -> None:
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{where}: lowercase SHA256 required")


def _number(value: Any, where: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{where}: finite nonboolean number required")


def _positive_int(value: Any, where: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{where}: positive integer required")


def _ids(value: Any, where: str) -> None:
    if (not isinstance(value, list) or not value
            or any(type(v) is not int or v < 0 for v in value)):
        raise ValueError(f"{where}: nonempty nonnegative integer token IDs required")


def _actor_sampling(actor: Any, sampling: Any) -> None:
    _keys(actor, _ACTOR_KEYS, "actor")
    for key, value in actor.items():
        _sha(value, f"actor.{key}")
    _keys(sampling, set(SAMPLING), "sampling")
    for key, expected in SAMPLING.items():
        value = sampling[key]
        if key == "think_shaping":
            if value is not False:
                raise ValueError("sampling: Think shaping is unsupported")
        else:
            _number(value, f"sampling.{key}")
            if value != expected or (key == "top_k" and type(value) is not int):
                raise ValueError(f"sampling.{key}: must equal {expected}")


def _steps(steps: Any, max_tokens: int) -> int:
    if not isinstance(steps, list) or not steps:
        raise ValueError("steps: nonempty list required")
    previous = None
    action_tokens = 0
    for index, step in enumerate(steps):
        where = f"steps[{index}]"
        _keys(step, _STEP_KEYS, where)
        _ids(step["input_ids"], f"{where}.input_ids")
        _ids(step["output_ids"], f"{where}.output_ids")
        if len(step["input_ids"]) + len(step["output_ids"]) > max_tokens:
            raise ValueError(f"{where}: full history plus output exceeds token budget")
        if previous is not None:
            prefix_length = len(previous["input_ids"]) + len(previous["output_ids"])
            inputs = step["input_ids"]
            if (len(inputs) < prefix_length
                    or inputs[:len(previous["input_ids"])] != previous["input_ids"]
                    or inputs[len(previous["input_ids"]):prefix_length] != previous["output_ids"]):
                raise ValueError(f"{where}: history must be append-only exact inference IDs")
        if (step["finish_reason"] != "stop" or step["action_complete"] is not True
                or step["tools_settled"] is not True):
            raise ValueError(f"{where}: complete action and settled tools required")
        probabilities = step["old_logprobs"]
        if not isinstance(probabilities, list) or len(probabilities) != len(step["output_ids"]):
            raise ValueError(f"{where}: one old logprob per generated token required")
        for value in probabilities:
            _number(value, f"{where}.old_logprobs")
            if value > 0:
                raise ValueError(f"{where}: logprobs must be nonpositive")
        action_tokens += len(step["output_ids"])
        previous = step
    return action_tokens


def _rollout(row: Any, max_tokens: int) -> int:
    _keys(row, _ROLLOUT_KEYS, "rollout")
    if row["schema"] != ROLLOUT_SCHEMA:
        raise ValueError("rollout: unsupported schema")
    _text(row["task_id"], "task_id")
    _text(row["rollout_id"], "rollout_id")
    _actor_sampling(row["actor"], row["sampling"])
    if row["memory_enabled"] is not False:
        raise ValueError("rollout: memory must be disabled")
    if row["stop_reason"] not in ("verified_success", "agent_finished", "budget"):
        raise ValueError("rollout: unsupported stop_reason")
    action_tokens = _steps(row["steps"], max_tokens)
    final_ids = row["final_input_ids"]
    _ids(final_ids, "final_input_ids")
    last = row["steps"][-1]
    prefix_length = len(last["input_ids"]) + len(last["output_ids"])
    if (len(final_ids) < prefix_length
            or final_ids[:len(last["input_ids"])] != last["input_ids"]
            or final_ids[len(last["input_ids"]):prefix_length] != last["output_ids"]):
        raise ValueError("final_input_ids: must preserve final action and complete history")
    if len(final_ids) > max_tokens:
        raise ValueError("final_input_ids: settled tool history exceeds token budget")
    return action_tokens


def _score(score: Any, row: dict) -> None:
    _keys(score, _SCORE_KEYS, "score")
    if score["schema"] != SCORE_SCHEMA:
        raise ValueError("score: unsupported schema")
    if score["task_id"] != row["task_id"] or score["rollout_id"] != row["rollout_id"]:
        raise ValueError("score: task/rollout identity mismatch")
    _sha(score["rollout_sha256"], "score.rollout_sha256")
    if score["rollout_sha256"] != canonical_sha256(row):
        raise ValueError("score: rollout hash mismatch")
    _number(score["reward"], "score.reward")
    if not -1 <= score["reward"] <= 1:
        raise ValueError("score.reward: outside [-1, 1]")
    _text(score["judge_id"], "score.judge_id")
    if not isinstance(score["evidence"], list) or not score["evidence"]:
        raise ValueError("score.evidence: nonempty list required")
    for evidence in score["evidence"]:
        _text(evidence, "score.evidence")
    verifier = score["verifier"]
    _keys(verifier, {"status", "artifact_sha256"}, "score.verifier")
    if verifier["status"] not in ("pass", "fail", "unknown"):
        raise ValueError("score.verifier: unsupported status")
    if verifier["artifact_sha256"] is not None:
        _sha(verifier["artifact_sha256"], "score.verifier.artifact_sha256")
    if verifier["status"] in ("pass", "fail") and verifier["artifact_sha256"] is None:
        raise ValueError("score.verifier: pass/fail requires evidence artifact hash")
    if row["stop_reason"] == "verified_success" and verifier["status"] != "pass":
        raise ValueError("score: verified_success requires verifier pass")


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON: duplicate key {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON: nonfinite constant {value}")


def _json(data: str) -> Any:
    return json.loads(data, object_pairs_hook=_object_pairs, parse_constant=_reject_constant)


def _jsonl(path: str | Path) -> tuple[list[dict], str]:
    content = Path(path).read_bytes()
    rows = []
    # JSON strings may contain U+0085/U+2028/U+2029; only physical LF separates records.
    lines = content.decode("utf-8-sig").split("\n")
    if lines[-1] == "":
        lines.pop()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"{path}:{line_number}: blank JSONL record")
        try:
            rows.append(_json(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty JSONL")
    return rows, hashlib.sha256(content).hexdigest()


def _statistics(rewards: list[float]) -> tuple[float, float, list[float]]:
    if all(reward == rewards[0] for reward in rewards):
        return float(rewards[0]), 0.0, [0.0] * len(rewards)
    mean = math.fsum(rewards) / len(rewards)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in rewards) / len(rewards))
    return mean, std, [(r - mean) / (std + 1e-8) for r in rewards]


def _groups(rows: list[dict], scores: list[dict], *, expected_tasks: int,
            group_size: int, max_tokens: int) -> list[dict]:
    by_task = {}
    by_id = {}
    seen_trajectories = set()
    for row in rows:
        _rollout(row, max_tokens)
        identifier = row["rollout_id"]
        if identifier in by_id:
            raise ValueError("rollout: duplicate rollout_id")
        # Sampling scores are not trajectory identity: editing scores cannot create diversity.
        trajectory = canonical_sha256([
            {"input_ids": s["input_ids"], "output_ids": s["output_ids"]}
            for s in row["steps"]
        ])
        if trajectory in seen_trajectories:
            raise ValueError("rollout: duplicate trajectory token content")
        seen_trajectories.add(trajectory)
        if row["actor"] != rows[0]["actor"] or row["sampling"] != rows[0]["sampling"]:
            raise ValueError("rollout: actor/sampling identity changed within batch")
        group = by_task.setdefault(row["task_id"], [])
        if group and row["steps"][0]["input_ids"] != group[0]["steps"][0]["input_ids"]:
            raise ValueError("rollout: first input must match within task")
        group.append(row)
        by_id[identifier] = row
    if len(by_task) != expected_tasks or any(len(g) != group_size for g in by_task.values()):
        raise ValueError("rollout: exact task count and group size required; no group dropping")
    score_by_id = {}
    for score in scores:
        _keys(score, _SCORE_KEYS, "score")
        _text(score["rollout_id"], "score.rollout_id")
        identifier = score["rollout_id"]
        if identifier in score_by_id:
            raise ValueError("score: duplicate rollout score")
        if identifier not in by_id:
            raise ValueError("score: extra rollout score")
        _score(score, by_id[identifier])
        score_by_id[identifier] = score
    if set(score_by_id) != set(by_id):
        raise ValueError("score: missing rollout scores")
    groups = []
    for task_id in sorted(by_task):
        group = sorted(by_task[task_id], key=lambda r: r["rollout_id"])
        rewards = [score_by_id[r["rollout_id"]]["reward"] for r in group]
        mean, std, advantages = _statistics(rewards)
        prepared = []
        for row, reward, advantage in zip(group, rewards, advantages):
            prepared.append({
                "rollout_id": row["rollout_id"], "rollout_sha256": canonical_sha256(row),
                "stop_reason": row["stop_reason"], "reward": reward, "advantage": advantage,
                "action_tokens": sum(len(s["output_ids"]) for s in row["steps"]),
                "steps": row["steps"], "score": score_by_id[row["rollout_id"]],
                "final_input_ids": row["final_input_ids"],
            })
        groups.append({"task_id": task_id, "reward_mean": mean, "reward_std": std,
                       "rollouts": prepared})
    return groups


def prepare_batch(rollouts_path: str | Path, scores_path: str | Path,
                  output_path: str | Path, *, expected_tasks: int = 3,
                  group_size: int = 4, max_tokens: int = 262144) -> dict:
    """Validate all records before creating output; never infer rewards or repair history."""
    output = Path(output_path).expanduser().resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private GRPO batches must remain outside the source tree")
    for key, value in (("expected_tasks", expected_tasks), ("group_size", group_size),
                       ("max_tokens", max_tokens)):
        _positive_int(value, key)
    if group_size < 2:
        raise ValueError("group_size: at least two rollouts per task required")
    if max_tokens > 262144:
        raise ValueError("max_tokens: cannot exceed 262144")
    rows, rollout_hash = _jsonl(rollouts_path)
    scores, score_hash = _jsonl(scores_path)
    groups = _groups(rows, scores, expected_tasks=expected_tasks,
                     group_size=group_size, max_tokens=max_tokens)
    batch = {
        "schema": BATCH_SCHEMA, "actor": rows[0]["actor"], "sampling": rows[0]["sampling"],
        "max_tokens": max_tokens, "group_size": group_size, "groups": groups,
        "source": {"rollouts_sha256": rollout_hash, "scores_sha256": score_hash},
    }
    batch["batch_sha256"] = canonical_sha256(batch)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(_canonical(batch).decode("utf-8") + "\n")
    tied = sum(group["reward_std"] == 0 for group in groups)
    return {
        "batch_sha256": batch["batch_sha256"], "tasks": len(groups),
        "rollouts": len(rows), "group_size": group_size, "max_tokens": max_tokens,
        "action_tokens": sum(r["action_tokens"] for g in groups for r in g["rollouts"]),
        "tied_groups": tied, "all_groups_tied": tied == len(groups),
        "training_started": False,
    }


def load_batch(path: str | Path) -> dict:
    """Verify the digest and reconstruct every raw binding and derived statistic.

    Digests detect modification, not authorship; retain independently trusted source hashes.
    """
    batch = _json(Path(path).read_text(encoding="utf-8"))
    _keys(batch, {"schema", "actor", "sampling", "max_tokens", "group_size", "groups",
                  "source", "batch_sha256"}, "batch")
    if batch["schema"] != BATCH_SCHEMA:
        raise ValueError("batch: unsupported schema")
    _sha(batch["batch_sha256"], "batch.batch_sha256")
    if batch["batch_sha256"] != canonical_sha256({k: v for k, v in batch.items() if k != "batch_sha256"}):
        raise ValueError("batch: hash mismatch")
    _actor_sampling(batch["actor"], batch["sampling"])
    _positive_int(batch["max_tokens"], "batch.max_tokens")
    _positive_int(batch["group_size"], "batch.group_size")
    if batch["group_size"] < 2:
        raise ValueError("batch.group_size: at least two rollouts per task required")
    if batch["max_tokens"] > 262144:
        raise ValueError("batch.max_tokens: cannot exceed 262144")
    _keys(batch["source"], {"rollouts_sha256", "scores_sha256"}, "batch.source")
    for key, value in batch["source"].items():
        _sha(value, f"batch.source.{key}")
    if not isinstance(batch["groups"], list) or not batch["groups"]:
        raise ValueError("batch.groups: nonempty list required")
    rows, scores = [], []
    for group in batch["groups"]:
        _keys(group, {"task_id", "reward_mean", "reward_std", "rollouts"}, "batch.group")
        _text(group["task_id"], "batch.group.task_id")
        _number(group["reward_mean"], "batch.group.reward_mean")
        _number(group["reward_std"], "batch.group.reward_std")
        if not isinstance(group["rollouts"], list):
            raise ValueError("batch.group.rollouts: list required")
        for rollout in group["rollouts"]:
            _keys(rollout, {"rollout_id", "rollout_sha256", "stop_reason", "reward", "advantage",
                            "action_tokens", "steps", "score", "final_input_ids"}, "batch.rollout")
            _number(rollout["reward"], "batch.rollout.reward")
            _number(rollout["advantage"], "batch.rollout.advantage")
            _positive_int(rollout["action_tokens"], "batch.rollout.action_tokens")
            rows.append({
                "schema": ROLLOUT_SCHEMA, "task_id": group["task_id"],
                "rollout_id": rollout["rollout_id"], "actor": batch["actor"],
                "sampling": batch["sampling"], "memory_enabled": False,
                "stop_reason": rollout["stop_reason"], "steps": rollout["steps"],
                "final_input_ids": rollout["final_input_ids"],
            })
            scores.append(rollout["score"])
    rebuilt = _groups(rows, scores, expected_tasks=len(batch["groups"]),
                      group_size=batch["group_size"], max_tokens=batch["max_tokens"])
    if _canonical(rebuilt) != _canonical(batch["groups"]):
        raise ValueError("batch: immutable rollout bindings or derived statistics mismatch")
    return batch
