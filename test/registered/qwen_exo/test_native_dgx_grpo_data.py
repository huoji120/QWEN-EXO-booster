"""CPU-only provenance, full-context, grouping and command-boundary regressions."""

import copy
import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import pytest

from qwen_exo_booster.native_dgx_grpo_data import (
    BATCH_SCHEMA, ROLLOUT_SCHEMA, SAMPLING, SCORE_SCHEMA,
    canonical_sha256, load_batch, prepare_batch,
)


@pytest.mark.parametrize("destination", ["root", "child", "relative"])
def test_batch_rejects_source_tree_output_before_reading_inputs(tmp_path, monkeypatch, destination):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo)
    output = {"root": repo, "child": repo / "data" / f"{tmp_path.name}.json",
              "relative": Path("data") / f"{tmp_path.name}.json"}[destination]
    # Missing external inputs also prevent any write if the output guard regresses.
    with pytest.raises(ValueError, match="Private GRPO batches.*outside the source tree"):
        prepare_batch(tmp_path / "missing-rollouts.jsonl", tmp_path / "missing-scores.jsonl", output)


def _records(tasks=3, size=4):
    rows = []
    for task in range(tasks):
        for sample in range(size):
            first = [1, task + 10]
            output = [100 + sample]
            second = first + output + [20]
            rows.append({
                "schema": ROLLOUT_SCHEMA, "task_id": f"task-{task}",
                "rollout_id": f"task-{task}-sample-{sample}",
                "actor": {"adapter_sha256": "a" * 64, "profile_config_sha256": "b" * 64,
                          "tokenizer_sha256": "c" * 64},
                "sampling": dict(SAMPLING), "memory_enabled": False,
                "stop_reason": "budget" if sample == 0 else "agent_finished",
                "steps": [
                    {"input_ids": first, "output_ids": output, "old_logprobs": [-0.5],
                     "finish_reason": "stop", "action_complete": True, "tools_settled": True},
                    {"input_ids": second, "output_ids": [200], "old_logprobs": [-0.7],
                     "finish_reason": "stop", "action_complete": True, "tools_settled": True},
                ],
                "final_input_ids": second + [200, 30],
            })
    return rows


def _scores(rows):
    return [{"schema": SCORE_SCHEMA, "task_id": row["task_id"],
             "rollout_id": row["rollout_id"], "rollout_sha256": canonical_sha256(row),
             "reward": (index % 4) / 3, "evidence": ["synthetic fixture evidence only"],
             "judge_id": "synthetic-test-judge", "verifier": {"status": "unknown", "artifact_sha256": None}}
            for index, row in enumerate(rows)]


def _write(tmp_path, rows, scores=None):
    rollouts = tmp_path / "rollouts.jsonl"
    judged = tmp_path / "scores.jsonl"
    rollouts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    judged.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in (_scores(rows) if scores is None else scores)) + "\n",
                      encoding="utf-8")
    return rollouts, judged, tmp_path / "batch.json"


def test_default_twelve_rollouts_population_advantages_and_source_hashes(tmp_path):
    rows = _records()
    paths = _write(tmp_path, rows)
    report = prepare_batch(*paths)
    batch = load_batch(paths[2])
    assert batch["schema"] == BATCH_SCHEMA
    assert report["rollouts"] == 12 and report["tasks"] == 3
    assert report["group_size"] == 4 and report["max_tokens"] == 262144
    assert report["training_started"] is False
    assert report["action_tokens"] == 24
    assert batch["source"]["rollouts_sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert batch["source"]["scores_sha256"] == hashlib.sha256(paths[1].read_bytes()).hexdigest()
    for group in batch["groups"]:
        rewards = [r["reward"] for r in group["rollouts"]]
        mean = sum(rewards) / 4
        std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / 4)
        assert group["reward_mean"] == pytest.approx(mean)
        assert group["reward_std"] == pytest.approx(std)
        for row in group["rollouts"]:
            assert row["advantage"] == pytest.approx((row["reward"] - mean) / (std + 1e-8))
            assert row["action_tokens"] == 2
            assert row["final_input_ids"][-1] == 30
            assert "reward" not in row["steps"][0]


def test_ties_retained_with_exact_zero_advantage(tmp_path):
    rows = _records()
    scores = _scores(rows)
    for score in scores:
        score["reward"] = 0.1
    paths = _write(tmp_path, rows, scores)
    report = prepare_batch(*paths)
    assert report["all_groups_tied"] and report["tied_groups"] == 3
    assert all(r["advantage"] == 0 for g in load_batch(paths[2])["groups"] for r in g["rollouts"])


def test_budget_stop_not_automatically_negative_and_exact_final_budget(tmp_path):
    rows = _records(1, 2)
    paths = _write(tmp_path, rows)
    prepare_batch(*paths, expected_tasks=1, group_size=2, max_tokens=6)
    batch = load_batch(paths[2])
    assert batch["groups"][0]["rollouts"][0]["reward"] == 0
    assert batch["groups"][0]["rollouts"][0]["stop_reason"] == "budget"


@pytest.mark.parametrize("change", [
    lambda r: r[0]["steps"][0]["input_ids"].__setitem__(0, True),
    lambda r: r[0]["steps"][0].__setitem__("output_ids", []),
    lambda r: r[0]["steps"][0].__setitem__("old_logprobs", []),
    lambda r: r[0]["steps"][0].__setitem__("old_logprobs", [True]),
    lambda r: r[0]["steps"][0].__setitem__("old_logprobs", [0.1]),
    lambda r: r[0]["steps"][0].__setitem__("finish_reason", "length"),
    lambda r: r[0]["steps"][0].__setitem__("action_complete", False),
    lambda r: r[0]["steps"][0].__setitem__("tools_settled", False),
    lambda r: r[0]["steps"][1]["input_ids"].__setitem__(0, 999),
    lambda r: r[0]["steps"][1].__setitem__("input_ids", [1]),
    lambda r: r[0]["final_input_ids"].__setitem__(0, 999),
    lambda r: r[0].__setitem__("final_input_ids", [1]),
    lambda r: r[0].pop("final_input_ids"),
    lambda r: r[0].__setitem__("memory_enabled", True),
    lambda r: r[0]["sampling"].__setitem__("temperature", 0),
    lambda r: r[0]["sampling"].__setitem__("top_p", 0.9),
    lambda r: r[0]["sampling"].__setitem__("temperature", True),
    lambda r: r[0]["sampling"].__setitem__("top_k", -1.0),
    lambda r: r[0]["sampling"].__setitem__("min_p", 0),
    lambda r: r[0]["sampling"].__setitem__("think_shaping", True),
    lambda r: r[0]["actor"].__setitem__("adapter_sha256", "d" * 64),
    lambda r: r[0]["actor"].__setitem__("tokenizer_sha256", "bad"),
    lambda r: r[0].__setitem__("rollout_id", r[1]["rollout_id"]),
    lambda r: r[0].__setitem__("stop_reason", "length"),
    lambda r: r[0].__setitem__("reward", 1),
])
def test_rejects_invalid_rollout_boundaries(tmp_path, change):
    rows = _records()
    change(rows)
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError):
        prepare_batch(*paths)
    assert not paths[2].exists()


@pytest.mark.parametrize("field", ["input_ids", "output_ids"])
def test_full_request_budget_rejects_oversized_step(tmp_path, field):
    rows = _records(1, 2)
    rows[0]["steps"][0][field] = [1] * 262145
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="budget"):
        prepare_batch(*paths, expected_tasks=1, group_size=2)


def test_settled_terminal_tools_count_against_cap(tmp_path):
    paths = _write(tmp_path, _records(1, 2))
    with pytest.raises(ValueError, match="settled tool history"):
        prepare_batch(*paths, expected_tasks=1, group_size=2, max_tokens=5)


def test_initial_task_context_must_match(tmp_path):
    rows = _records(1, 2)
    for step in rows[0]["steps"]:
        step["input_ids"][0] = 42
    rows[0]["final_input_ids"][0] = 42
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="first input"):
        prepare_batch(*paths, expected_tasks=1, group_size=2)


def test_duplicate_content_cannot_be_relabelled_or_rescored(tmp_path):
    rows = _records()
    rows[1]["steps"] = copy.deepcopy(rows[0]["steps"])
    rows[1]["steps"][0]["old_logprobs"] = [-0.9]
    rows[1]["final_input_ids"] = list(rows[0]["final_input_ids"])
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="duplicate trajectory"):
        prepare_batch(*paths)


@pytest.mark.parametrize("mutate", [
    lambda s: s.pop(),
    lambda s: s.append(copy.deepcopy(s[0])),
    lambda s: s[0].__setitem__("rollout_id", "extra"),
    lambda s: s[0].__setitem__("task_id", "wrong"),
    lambda s: s[0].__setitem__("rollout_sha256", "d" * 64),
    lambda s: s[0].__setitem__("reward", True),
    lambda s: s[0].__setitem__("reward", 1.1),
    lambda s: s[0].__setitem__("reward", float("nan")),
    lambda s: s[0].__setitem__("reward", float("inf")),
    lambda s: s[0].__setitem__("evidence", []),
    lambda s: s[0].__setitem__("judge_id", " "),
    lambda s: s[0]["verifier"].__setitem__("status", "pass"),
])
def test_exact_judge_coverage_and_provenance(tmp_path, mutate):
    rows = _records()
    scores = _scores(rows)
    mutate(scores)
    paths = _write(tmp_path, rows, scores)
    with pytest.raises(ValueError):
        prepare_batch(*paths)
    assert not paths[2].exists()


def test_verified_success_requires_actual_verifier_artifact(tmp_path):
    rows = _records()
    rows[0]["stop_reason"] = "verified_success"
    scores = _scores(rows)
    paths = _write(tmp_path, rows, scores)
    with pytest.raises(ValueError, match="requires verifier pass"):
        prepare_batch(*paths)
    scores[0]["verifier"] = {"status": "pass", "artifact_sha256": "f" * 64}
    paths = _write(tmp_path, rows, scores)
    prepare_batch(*paths)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_old_logprobs_rejected_at_json_boundary(tmp_path, value):
    rows = _records()
    scores = _scores(rows)
    rows[0]["steps"][0]["old_logprobs"] = [value]
    paths = _write(tmp_path, rows, scores)
    with pytest.raises(ValueError, match="nonfinite"):
        prepare_batch(*paths)


def test_exact_default_group_and_task_counts(tmp_path):
    paths = _write(tmp_path, _records(2, 4))
    with pytest.raises(ValueError, match="exact task count"):
        prepare_batch(*paths)
    paths = _write(tmp_path, _records(3, 3))
    with pytest.raises(ValueError, match="exact task count"):
        prepare_batch(*paths)


@pytest.mark.parametrize("mutate", [
    lambda b: b["groups"][0]["rollouts"][0].__setitem__("advantage", 0),
    lambda b: b["groups"][0]["rollouts"][0].__setitem__("action_tokens", 999),
    lambda b: b["groups"][0]["rollouts"][0].__setitem__("reward", 0.75),
    lambda b: b["groups"][0]["rollouts"][0]["steps"][0]["old_logprobs"].__setitem__(0, -3),
    lambda b: b["groups"][0]["rollouts"][0]["final_input_ids"].append(99),
    lambda b: b["groups"][0].__setitem__("reward_std", 99),
])
def test_rehashed_batch_still_validates_raw_bindings_and_statistics(tmp_path, mutate):
    paths = _write(tmp_path, _records())
    prepare_batch(*paths)
    batch = json.loads(paths[2].read_text(encoding="utf-8"))
    mutate(batch)
    batch["batch_sha256"] = canonical_sha256({k: v for k, v in batch.items() if k != "batch_sha256"})
    paths[2].write_text(json.dumps(batch), encoding="utf-8")
    with pytest.raises(ValueError):
        load_batch(paths[2])


def test_duplicate_json_keys_and_blank_lines_rejected(tmp_path):
    paths = _write(tmp_path, _records())
    paths[0].write_text('{"schema":"a","schema":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        prepare_batch(*paths)
    paths[0].write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank JSONL"):
        prepare_batch(*paths)


def test_existing_output_is_not_overwritten(tmp_path):
    paths = _write(tmp_path, _records())
    paths[2].write_text("preserve", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_batch(*paths)
    assert paths[2].read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize("group_size", [2, 5, 8])
def test_configurable_uniform_group_size(tmp_path, group_size):
    paths = _write(tmp_path, _records(2, group_size))
    report = prepare_batch(*paths, expected_tasks=2, group_size=group_size)
    assert report["rollouts"] == 2 * group_size
    assert all(len(g["rollouts"]) == group_size for g in load_batch(paths[2])["groups"])


def test_nonuniform_groups_rejected_without_dropping(tmp_path):
    rows = _records(2, 5)
    rows = [r for r in rows if r["rollout_id"] not in ("task-0-sample-3", "task-0-sample-4")]
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="exact task count and group size"):
        prepare_batch(*paths, expected_tasks=2)
    assert not paths[2].exists()


@pytest.mark.parametrize("group_size", [0, 1, True, 2.0])
def test_group_size_requires_at_least_two_integer_rollouts(tmp_path, group_size):
    with pytest.raises(ValueError, match="group_size"):
        prepare_batch(tmp_path / "missing", tmp_path / "missing-scores", tmp_path / "batch.json",
                      group_size=group_size)


@pytest.mark.parametrize("key,value", [("group_size", 1), ("max_tokens", 262145)])
def test_rehashed_batch_cannot_weaken_group_or_context_limits(tmp_path, key, value):
    paths = _write(tmp_path, _records())
    prepare_batch(*paths)
    batch = json.loads(paths[2].read_text(encoding="utf-8"))
    batch[key] = value
    batch["batch_sha256"] = canonical_sha256({k: v for k, v in batch.items() if k != "batch_sha256"})
    paths[2].write_text(json.dumps(batch), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_batch(paths[2])


def test_full_256k_settled_history_is_preserved_without_cropping(tmp_path):
    rows = _records(1)
    for row in rows:
        first = row["steps"][0]
        second = row["steps"][1]
        # A long observation precedes another generated action; no 64K windowing.
        second["input_ids"] = first["input_ids"] + first["output_ids"] + [777] * (262144 - 5)
        row["final_input_ids"] = second["input_ids"] + second["output_ids"] + [778]
        assert len(row["final_input_ids"]) == 262144
    paths = _write(tmp_path, rows)
    report = prepare_batch(*paths, expected_tasks=1)
    batch = load_batch(paths[2])
    assert report["max_tokens"] == 262144
    assert report["action_tokens"] == 8
    for original, prepared in zip(rows, batch["groups"][0]["rollouts"]):
        assert prepared["steps"] == original["steps"]
        assert prepared["final_input_ids"] == original["final_input_ids"]
        assert prepared["rollout_sha256"] == canonical_sha256(original)


def test_terminal_observation_over_256k_is_rejected_not_cropped(tmp_path):
    rows = _records(1)
    rows[0]["final_input_ids"].extend([888] * (262145 - len(rows[0]["final_input_ids"])))
    paths = _write(tmp_path, rows)
    with pytest.raises(ValueError, match="settled tool history exceeds token budget"):
        prepare_batch(*paths, expected_tasks=1)
    assert not paths[2].exists()


def test_configured_context_above_256k_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="cannot exceed 262144"):
        prepare_batch(tmp_path / "missing", tmp_path / "missing-scores", tmp_path / "batch.json",
                      max_tokens=262145)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("trailing_newline", [False, True])
def test_unicode_jsonl_uses_physical_newlines_and_preserves_raw_hashes(tmp_path, newline, trailing_newline):
    rows = _records(1)
    for row in rows:
        row["task_id"] = "任务\u0085上下文\u2028测试\u2029"
    scores = _scores(rows)
    scores[0]["evidence"] = ["证据\u0085一\u2028二\u2029三"]
    paths = _write(tmp_path, rows, scores)
    for path, records in zip(paths[:2], (rows, scores)):
        text = newline.join(json.dumps(record, ensure_ascii=False) for record in records)
        path.write_bytes((text + (newline if trailing_newline else "")).encode("utf-8"))
    prepare_batch(*paths, expected_tasks=1)
    batch = load_batch(paths[2])
    assert batch["groups"][0]["task_id"] == rows[0]["task_id"]
    assert batch["groups"][0]["rollouts"][0]["score"]["evidence"] == scores[0]["evidence"]
    assert batch["source"]["rollouts_sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert batch["source"]["scores_sha256"] == hashlib.sha256(paths[1].read_bytes()).hexdigest()


def test_mixed_tied_and_non_tied_groups_retain_all_rollouts(tmp_path):
    rows = _records(2)
    scores = _scores(rows)
    for score in scores[:4]:
        score["reward"] = 0.25
    paths = _write(tmp_path, rows, scores)
    report = prepare_batch(*paths, expected_tasks=2)
    batch = load_batch(paths[2])
    assert report["tied_groups"] == 1 and not report["all_groups_tied"]
    assert all(r["advantage"] == 0 for r in batch["groups"][0]["rollouts"])
    assert any(r["advantage"] != 0 for r in batch["groups"][1]["rollouts"])
    assert sum(len(g["rollouts"]) for g in batch["groups"]) == 8


def _train_cli():
    script = Path(__file__).resolve().parents[3] / "scripts" / "qwen_exo" / "train_dgx_grpo.py"
    return runpy.run_path(str(script))["main"]


def _cli_inputs():
    return ["train_dgx_grpo.py", "--batch", "batch.json", "--profile", "profile",
            "--initial-adapter", "actor.safetensors", "--reference-adapter", "reference.safetensors"]


@pytest.mark.parametrize("authorization", [[], ["--authorize-gpu"], ["--authorize-training"]])
def test_cli_training_requires_both_authorizations_before_importing_backend(monkeypatch, authorization, capsys):
    import builtins

    main = _train_cli()
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "qwen_exo_booster.native_dgx_grpo_training" or name.startswith("torch"):
            raise AssertionError("unauthorized training imported a backend")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(sys, "argv", _cli_inputs() + ["--mode", "train", "--output", "checkpoint"] + authorization)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "requires --authorize-gpu and --authorize-training" in capsys.readouterr().err
