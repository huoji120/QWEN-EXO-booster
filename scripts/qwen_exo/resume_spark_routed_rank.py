"""Prepare/authorize a hash-bound routed-rank expansion of stopped Spark FIX.

Rank expansion admits only the migrated original parent, never physical trial
updates. Explicit pre-training rank4 recovery requires rank16 memory failure plus
an evidenced rank8 acceptance failure, and restores the unchanged original parent.
Once that parent is claimed, failures reconcile newest full state and stop; trained
higher-rank blocks are never silently discarded. No dataset text is inspected.
The physical gate source remains immutable: an operations-only release may differ
only in explicitly allowed helpers. New rank runs require authorized latest-two
retention; historical parents and the physical proof source are never rewritten.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import resume_spark_direct_fix as predecessor
import run_spark_direct_fix as direct
import run_spark_expanded_continuation as expanded
import supervise_spark_expanded_training as supervisor
from resume_spark_truncated_replay import HEX, load, owner_lock, require, sha

SCHEMA = "spark-routed-rank-resume-v1"
MIGRATION_SCHEMA = "native-pipeline-routed-rank-expansion-v1"
GATES_SCHEMA = "spark-routed-rank-physical-gates-v1"
CAPACITY_FAILURE_SCHEMA = "spark-routed-rank-capacity-failure-v1"
SELF = "scripts/qwen_exo/resume_spark_routed_rank.py"
MIGRATION = "scripts/qwen_exo/prepare_pipeline_routed_rank.py"
FLAGS = {"training_allocator_reclaim_mib": 8192, "training_expert_stream": False}
LATEST_TWO_RETENTION = {"mode": "latest_only", "latest": 2}
RUNTIME_CHANGES = {
    "python/qwen_exo_booster/" + name for name in (
        "native_routed_lora_geometry.py", "native_ple_checkpoint.py", "native_mid_lora.py",
        "native_context_model.py", "native_context_optimizer.py", "native_mid_lora_experiment.py",
        "native_pipeline_checkpoint.py", "native_mid_lora_serving.py", "native_routed_lora_serving.py",
        "native_routed_decode_fast.py", "native_routed_prefill.py", "native_routed_input_reuse.py",
        "sm121_candidates.py", "sm121_dense_profile.py",
    )
}
# Rank introduction may change these helpers before physical validation, never after it.
RANK_PREPARATION_CHANGES = {MIGRATION, "scripts/qwen_exo/run_mid_lora_experiment.py",
                            "scripts/qwen_exo/run_spark_direct_fix.py",
                            "scripts/qwen_exo/compare_spark_training_updates.py"}
OPERATIONS_CHANGES = {SELF, "scripts/qwen_exo/run_spark_ordered_corpus.py",
                      "scripts/qwen_exo/run_spark_expanded_continuation.py",
                      "scripts/qwen_exo/supervise_spark_expanded_training.py",
                      "scripts/qwen_exo/monitor_spark_replay.py"}
VERIFICATION = (
    "old_tensors_bitwise", "old_adam_bitwise", "old_ages_identical", "rank_rng_bitwise",
    "progress_preserved", "new_initialization_verified", "pair_verified",
)


def pin_matches(value, expected, label):
    require(isinstance(value, dict) and value == expected, label + " binding differs")


def artifacts(pins):
    require(isinstance(pins, list) and pins, "Missing physical evidence")
    for item in pins:
        require(isinstance(item, dict) and set(item) == {"path", "sha256"}
                and isinstance(item["sha256"], str) and HEX.fullmatch(item["sha256"])
                and sha(item["path"]) == item["sha256"], "Physical evidence changed")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def checkpoint_files(checkpoint, root):
    directory = Path(checkpoint["directory"]).resolve()
    require(directory.is_relative_to(Path(root).resolve()), "Checkpoint outside mounted root")
    manifest = expanded.pinned(directory / "COMPLETE.json", checkpoint["complete_sha256"])
    require(manifest.get("schema") == "native-pipeline-lora-complete-v1"
            and manifest.get("world_size") == 4, "Invalid four-owner checkpoint")
    names, partitions = manifest["global_parameter_names"], manifest["rank_parameter_names"]
    flat = [name for part in partitions for name in part]
    require(names and len(set(names)) == len(names) and len(partitions) == 4
            and len(flat) == len(names) and set(flat) == set(names), "Invalid parameter ownership")
    require(len(manifest["shards"]) == 4, "Missing owner shard")
    for rank, row in enumerate(manifest["shards"]):
        require(row["rank"] == rank and row["file"] == f"rank-{rank:05d}.pt"
                and sha(directory / row["file"]) == row["sha256"], "Owner shard changed")
    return manifest


def validate_source(capture, release_pin, source_directory):
    before = predecessor.source_files(capture["old_source_manifest"], capture["source_directory"])
    after = predecessor.source_files(release_pin, source_directory)
    changed = predecessor.changes(before, after)
    require(changed <= RUNTIME_CHANGES | RANK_PREPARATION_CHANGES | OPERATIONS_CHANGES,
            "Unapproved non-rank source change")
    require(set(before) <= set(after), "Frozen source file removed")
    require(after.get(SELF) == sha(__file__) and MIGRATION in after, "Rank operators absent from release")
    require("python/qwen_exo_booster/native_routed_lora_geometry.py" in after,
            "Rank geometry absent from release")
    require("scripts/qwen_exo/prepare_expanded_pipeline_layers.py" in after,
            "Frozen migration dependency missing")
    return after


def validate_proof_source(gate, release_pin, source_directory):
    """Rehash physical and release inventories without relabelling GPU evidence."""
    proof_pin = gate["source_manifest"]
    proof_directory = gate["source_directory"]
    before = predecessor.source_files(proof_pin, proof_directory)
    after = predecessor.source_files(release_pin, source_directory)
    require(set(before) <= set(after), "Physical proof source file removed")
    changed = predecessor.changes(before, after)
    require(changed <= OPERATIONS_CHANGES, "Release differs from physical proof outside operations")
    if proof_pin != release_pin:
        proof_root, release_root = Path(proof_directory).resolve(), Path(source_directory).resolve()
        require(not proof_root.is_relative_to(release_root) and not release_root.is_relative_to(proof_root),
                "Operations release must be separate from immutable physical proof source")
    return proof_pin


def validate_migration(pin, capture, original, active):
    migration = expanded.resolve_pin(pin)
    rank = migration.get("routed_rank")
    require(migration.get("schema") == MIGRATION_SCHEMA and type(rank) is int and rank in (8, 16)
            and migration.get("old_routed_rank") == 4 and migration.get("routed_alpha") == 2 * rank
            and migration.get("block_width") == 4, "Invalid routed expansion")
    parent = capture["checkpoint"]
    require(migration["parent"]["directory"] == parent["directory"]
            and migration["parent"]["complete_sha256"] == parent["complete_sha256"]
            and migration["parent"]["shards"] == original["shards"]
            and migration["parent_source"] == original["source"], "Migration parent differs")
    require(migration.get("training_started") is False and migration.get("gpu_validated") is False,
            "Migration is not a pristine CPU parent")
    for key in VERIFICATION:
        require(migration["verification"].get(key) is True, "Missing migration proof: " + key)
    for key, field in (("optimizer_step", "optimizer_step"), ("next_sample_index", "next_sample_index"),
                       ("optimizer_session_step", "optimizer_session_step")):
        require(migration[key] == original["progress"][field], "Migration progress changed")
    require((migration["first_layer"], migration["last_layer"]) == (16, 47), "Layer coverage changed")
    checkpoint = dict(migration["distributed_checkpoint"], optimizer_step=parent["optimizer_step"], cursor=parent["cursor"])
    manifest = checkpoint_files(checkpoint, active["root"])
    names = manifest["global_parameter_names"]
    require(set(original["global_parameter_names"]) < set(names)
            and migration["retained_parameters"] == len(original["global_parameter_names"])
            and migration["total_parameters"] == len(names)
            and migration["new_parameters"] == len(names) - len(original["global_parameter_names"]),
            "Migration cardinality differs from manifest")
    expected_config = dict(original["training"]["config"], routed_rank=rank, routed_alpha=2 * rank)
    require(original["training"]["config"]["routed_rank"] == 4
            and original["training"]["config"]["routed_alpha"] == 8, "Original routed geometry differs")
    require(manifest["training"] == dict(original["training"], config=expected_config)
            and manifest["adapter_metadata"]["config"] == expected_config, "Non-rank training config changed")
    # Full progress contains added birth offsets, but all non-age state is immutable.
    age_fields = {"parameter_step_offsets", "parameter_birth_steps", "parameter_inactive_steps"}
    require({k: v for k, v in manifest["progress"].items() if k not in age_fields}
            == {k: v for k, v in original["progress"].items() if k not in age_fields},
            "Migration cursor/session/epoch changed")
    for field in age_fields:
        if field in original["progress"]:
            require(all(manifest["progress"][field].get(name) == value
                        for name, value in original["progress"][field].items()), "Old Adam age changed")
    for name in set(names) - set(original["global_parameter_names"]):
        require(manifest["progress"]["parameter_step_offsets"].get(name) == original["progress"]["optimizer_session_step"]
                and manifest["progress"]["parameter_birth_steps"].get(name) == original["progress"]["optimizer_session_step"]
                and manifest["progress"]["parameter_inactive_steps"].get(name) == 0, "New Adam leaf is not age zero")
    pair = {}
    for key in ("adapter", "training_state"):
        item = migration[key]
        require(Path(item["path"]).resolve().is_relative_to(Path(active["root"]).resolve())
                and sha(item["path"]) == item["sha256"], "Migrated binding pair changed")
        pair[key] = item
    require(manifest["source"] == {"adapter_sha256": pair["adapter"]["sha256"],
                                   "state_sha256": pair["training_state"]["sha256"]}, "Migrated source differs")
    return migration, checkpoint, manifest


def validate_capacity_failure(pin, capture_pin, source_pin, rank=16):
    failure = expanded.resolve_pin(pin)
    require(failure.get("schema") == CAPACITY_FAILURE_SCHEMA and failure.get("attempted_rank") == rank
            and failure.get("failure_kind") in ("cuda_oom", "host_oom")
            and failure.get("full_context") is True and failure.get("batch_size") == 1
            and failure.get("world_size") == 4, "Confirmed rank capacity failure required")
    pin_matches(failure.get("capture"), capture_pin, "Capacity capture")
    pin_matches(failure.get("source_manifest"), source_pin, "Capacity source")
    require(failure.get("owned_ranks") == [0, 1, 2, 3], "Capacity ownership missing")
    artifacts(failure.get("evidence"))
    capture = expanded.resolve_pin(capture_pin)
    active = expanded.pinned(Path(capture["active_output"]) / "plan.json", capture["active_plan_sha256"])
    original = checkpoint_files(capture["checkpoint"], active["root"])
    require(capture["checkpoint"]["optimizer_step"] == original["progress"]["optimizer_step"]
            and capture["checkpoint"]["cursor"] == original["progress"]["next_sample_index"],
            "Failed capacity checkpoint progress differs")
    migration, checkpoint, _ = validate_migration(failure["migration"], capture, original, active)
    require(migration["routed_rank"] == rank, "Failed capacity migration rank differs")
    tokens = validate_length_census(failure, active, capture)
    launch, _ = launch_arguments(failure["launch"], active, failure["source_directory"],
                                 checkpoint, migration, tokens)
    predecessor.source_files(source_pin, failure["source_directory"])
    result = expanded.resolve_pin(failure["controller_result"])
    require(result.get("passed") is False and result.get("run_id") == launch["run_id"],
            "Failed capacity controller identity differs")
    rows = expanded.resolve_pin(failure["oom_evidence"])
    require(isinstance(rows, list) and len(rows) == 4
            and all(row.get("rank") == index and row.get("integrity_failure") is False for index, row in enumerate(rows)),
            "Memory failure omits owner/integrity evidence")
    confirmed_cuda = any(row.get("cuda_oom") is True for row in rows)
    confirmed_host = any((row.get("owned") is True and row.get("oom_killed") is True)
                         or row.get("captured_owned_oom") is True for row in rows)
    require(confirmed_cuda if failure["failure_kind"] == "cuda_oom" else confirmed_host,
            "Failure was not a confirmed owned memory exhaustion")


def owner_proof(a_paths, b_paths, rank):
    """CPU raw-value proof; old clipped next-update equality is not required."""
    import compare_spark_training_updates as compare
    import torch

    require(type(rank) is int and 0 <= rank < 4, "Invalid owner rank")
    validator = compare.checkpoint_module()
    runs = [compare.load_run(paths, rank, validator, len(load(paths["manifest"])["global_parameter_names"]))
            for paths in (a_paths, b_paths)]
    baseline, candidate = runs
    compare.exact(baseline["numerics"]["input"], candidate["numerics"]["input"], "initial.input")
    compare.exact(baseline["numerics"]["loss"], candidate["numerics"]["loss"], "initial.loss")
    require(all(run["launch"] is not None for run in runs), "Native launch evidence required")
    new_names = set(candidate["shard"]["parameter_names"]) - set(baseline["shard"]["parameter_names"])
    require(new_names and all(".rank_blocks." in name for name in new_names), "Not a block-rank expansion")
    blocks = {str(i): {"active": 0, "nonzero": 0, "squared_norm": 0.0}
              for i in range(1, candidate["manifest"]["training"]["config"]["routed_rank"] // 4)}
    for name in sorted(new_names):
        if name.endswith(".lora_B") and name in candidate["numerics"]["gradients"]:
            value = candidate["numerics"]["gradients"][name]
            compare.finite_tensor(value, "new_block_gradient")
            norm = float(torch.linalg.vector_norm(value.to(dtype=torch.float64)))
            block = blocks[name.split(".rank_blocks.")[1].split(".")[0]]
            block["active"] += 1
            block["nonzero"] += int(norm > 0)
            block["squared_norm"] += norm * norm
    require(blocks and all(row["nonzero"] > 0 and positive(row["squared_norm"]) for row in blocks.values()),
            "Each added block requires finite nonzero aggregate new-B gradient")
    return {"schema": "spark-routed-rank-owner-proof-v1", "passed": True,
            "generator_sha256": sha(__file__), "rank": rank, "input": candidate["numerics"]["input"],
            "loss": candidate["numerics"]["loss"], "new_b_blocks": blocks,
            "runs": {side: {"receipts": run["receipts"], "parent": run["provenance"]["parent"],
                            "source_sha256": run["provenance"]["source_sha256"],
                            "owned_parameters": len(run["shard"]["parameter_names"]),
                            "launch": run["launch"],
                            "native_launch": expanded.pin(run["provenance"]["launch_evidence"]["launch_path"])}
                     for side, run in zip(("baseline", "candidate"), runs)}}


def launch_arguments(pin, active, source_directory, checkpoint, migration, capacity_tokens=None):
    """Read the real launch.json, not a synthesized launch attestation."""
    launch = expanded.resolve_pin(pin)
    require(launch.get("hosts") == active["options"]["hosts"]
            and launch.get("source_directory") == source_directory
            and len(launch.get("child_pids", [])) == len(launch.get("container_names", [])) == 4,
            "Physical launch source/topology differs")
    argv = launch.get("trainer_arguments")
    require(isinstance(argv, list) and argv and all(isinstance(arg, str) for arg in argv), "Invalid launch argv")
    options, index = {}, 0
    while index < len(argv):
        token = argv[index]
        require(token.startswith("--") and token != "--" and "=" not in token
                and token not in options, "Noncanonical/duplicate launch option")
        value = True
        if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            index += 1
            value = argv[index]
        options[token] = value
        index += 1
    require(options.get("--steps") == "1" and options.get("--training-allocator-reclaim-mib") == "8192"
            and "--training-expert-stream" not in options
            and not any(key in options for key in ("--transfer-dataset", "--restart-dataset-epoch")),
            "Physical launch changes update/performance policy")
    require(options.get("--adapter-sha256") == migration["adapter"]["sha256"]
            and options.get("--state-sha256") == migration["training_state"]["sha256"], "Physical binding differs")
    def mapped(value):
        require(isinstance(value, str) and value.startswith("/training/") and ".." not in Path(value).parts,
                "Unmapped physical training path")
        return (Path(active["root"]) / value[len("/training/"):]).resolve()
    for option, path in (("--resume-directory", checkpoint["directory"]),
                         ("--initial-adapter", migration["adapter"]["path"]),
                         ("--training-state", migration["training_state"]["path"]),
                         *[("--" + key.replace("_", "-"), active["selection"][key])
                           for key in ("data", "precomputed_think", "sample_order")]):
        require(mapped(options.get(option)) == Path(path).resolve(), "Physical input path differs: " + option)
    require(int(options.get("--max-context-tokens", "262144")) == 262144
            and int(options.get("--query-chunk-size", "128")) == active["options"]["query_chunk_size"],
            "Physical context policy differs")
    for name in ("checkpoint_group_size", "head_chunk_size", "transfer_chunk_mib",
                 "collective_timeout_seconds", "gpu_memory_fraction"):
        if name in active["options"]:
            require(options.get("--" + name.replace("_", "-")) == str(active["options"][name]),
                    "Physical memory/execution policy differs: " + name)
    require(("--offload-checkpoints" in options) == active["options"].get("offload_checkpoints", False)
            and options.get("--training-qsa-cache-mib") == "192"
            and options.get("--training-qsa-reuse-kv") is True
            and not any(flag in options for flag in ("--training-qsa-topk", "--training-qsa-trim-future",
                "--training-selective-checkpoint-policy", "--training-first-update-witness",
                "--verification-allocator-precondition-mib")), "Unapproved physical arithmetic/memory flags")
    if capacity_tokens is None:
        require(options.get("--mode") == "train" and options.get("--verify-one-update") is True
                and options.get("--export-numerics") is True, "Actual-next gate is not real isolated training")
    else:
        require(options.get("--mode") == "capacity" and options.get("--capacity-tokens") == str(capacity_tokens)
                and "--export-numerics" not in options and "--verify-one-update" not in options,
                "Synthetic capacity launch differs")
        require(int(options.get("--supervised-tokens", "64")) == capacity_tokens - 1,
                "Capacity must supervise every causal position")
    return launch, options


def validate_length_census(trial, active, capture):
    require(isinstance(trial.get("length_census"), dict), "Missing capacity length census")
    census = expanded.resolve_pin(trial["length_census"])
    require(census.get("schema") == "spark-routed-rank-length-census-v1"
            and census.get("selection") == active["selection"]
            and census.get("start_cursor") == capture["checkpoint"]["cursor"], "Length census lineage differs")
    lengths = census.get("lengths")
    require(isinstance(lengths, list) and lengths
            and len(lengths) == active["target_count"] - census["start_cursor"]
            and all(type(value) is int and 36 <= value <= 262144 for value in lengths), "Incomplete retained length census")
    tokens = max(lengths)
    require(trial.get("input_tokens") == tokens == census.get("max_length"), "Capacity is not maximum retained length")
    return tokens


def validate_capacity(trial, active, capture, migration, checkpoint, source_directory):
    require(trial.get("capacity_kind") == "synthetic" and trial.get("capacity_update_discarded") is True
            and "checkpoint" not in trial, "Capacity trial must discard its synthetic update")
    tokens = validate_length_census(trial, active, capture)
    launch, _ = launch_arguments(trial["launch"], active, source_directory, checkpoint, migration, tokens)
    result = expanded.resolve_pin(trial["controller_result"])
    require(result.get("passed") is True and result.get("run_id") == launch["run_id"]
            and result.get("exit_codes") == {str(rank): 0 for rank in range(4)}
            and len(result.get("ranks", [])) == 4, "Capacity controller failed")
    owners = trial.get("ranks")
    require(isinstance(owners, list) and len(owners) == 4, "Missing capacity owners")
    for rank, row in enumerate(owners):
        require(row.get("rank") == rank, "Capacity owner order differs")
        value = expanded.resolve_pin(row["result"])
        require(value == result["ranks"][rank] and value.get("passed") is True
                and value.get("mode") == "capacity" and value.get("world_size") == 4
                and value.get("full_sequence_backward") is True and value.get("checkpoint_published") is False
                and value.get("capacity_update_discarded") is True and value.get("source_files_unchanged") is True
                and value.get("training_allocator_reclaim_mib") == 8192, "Invalid capacity result")
        require(len(value.get("cases", [])) == 1, "Capacity must be one discarded update")
        case = value["cases"][0]
        require(case["input"].get("capacity_only") is True and case["input"].get("synthetic_capacity_input") is True
                and case["input"].get("tokens") == tokens and case["input"].get("supervised_tokens") == tokens - 1,
                "Synthetic full-context capacity input differs")
        require(len(case.get("ranks", [])) == 4, "Capacity metrics omit owners")
        metrics = case["ranks"][rank]
        require(metrics.get("rank") == rank and metrics.get("full_backward") is True
                and metrics.get("optimizer_update_performed") is True and positive(metrics.get("gradient_norm_before_clip"))
                and type(metrics.get("loss")) in (int, float) and math.isfinite(metrics["loss"])
                and isinstance(metrics.get("memory"), dict) and metrics["memory"]
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in metrics["memory"].values()),
                "Capacity update/memory evidence invalid")
        artifacts([row["events"]])
        events = [json.loads(line) for line in Path(row["events"]["path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
        steps = [event for event in events if event.get("event") == "step_verified"]
        require(events and all(event.get("rank") == rank for event in events)
                and len(steps) == 1 and all(steps[0].get(key) == val for key, val in metrics.items())
                and events[-1].get("event") == "completed" and events[-1].get("mode") == "capacity"
                and not any(event.get("event") in ("failed", "checkpoint_committed") for event in events),
                "Capacity event evidence differs")


def validate_gates(pin, capture_pin, migration_pin, source_pin, capture, active, migration, checkpoint, manifest):
    gate = expanded.resolve_pin(pin)
    require(gate.get("schema") == GATES_SCHEMA and gate.get("selected_rank") == migration["routed_rank"],
            "Wrong routed-rank physical admission")
    for key, expected in (("capture", capture_pin), ("migration", migration_pin), ("source_manifest", source_pin)):
        pin_matches(gate.get(key), expected, key)
    if migration["routed_rank"] == 8:
        require("rank16_memory_failure" in gate, "Rank8 needs explicit rank16 memory failure")
        validate_capacity_failure(gate["rank16_memory_failure"], capture_pin, source_pin)
    trials = gate.get("trials")
    require(isinstance(trials, list) and len(trials) == 2
            and [trial.get("kind") for trial in trials] == ["actual_next", "representative_large"],
            "Both physical capacity targets required")
    trial = trials[0]
    rows = trial.get("ranks")
    require(isinstance(rows, list) and len(rows) == 4, "Missing actual-next owners")
    require(trial["checkpoint"]["directory"] != checkpoint["directory"], "Trial overwrote pristine parent")
    trial_manifest = checkpoint_files(trial["checkpoint"], active["root"])
    expanded.validate_commit(Path(trial["checkpoint"]["directory"]) / "COMPLETE.json",
                             dict(active, checkpoint=checkpoint, epoch_action=None), checkpoint, manifest)
    require(trial_manifest["progress"]["next_sample_index"] == checkpoint["cursor"] + 1,
            "Actual-next trial must commit exactly one update")
    common_input = None
    for rank, row in enumerate(rows):
        proof = expanded.resolve_pin(row["receipt"])
        require(row.get("rank") == rank and proof.get("rank") == rank
                and proof.get("schema") == "spark-routed-rank-owner-proof-v1" and proof.get("passed") is True
                and proof.get("generator_sha256") == sha(__file__), "Raw numerical owner proof missing")
        blocks = proof.get("new_b_blocks", {})
        require(set(blocks) == {str(i) for i in range(1, migration["routed_rank"] // 4)}
                and all(type(item.get("active")) is int and type(item.get("nonzero")) is int
                        and item["active"] >= item["nonzero"] > 0 and positive(item.get("squared_norm"))
                        for item in blocks.values()), "Each added block requires nonzero new-B gradient")
        inp = proof["input"]
        require(inp.get("sample_index") == checkpoint["cursor"] and inp.get("capacity_only") is False
                and inp.get("synthetic_capacity_input") is False, "Actual-next input differs")
        # CP4 forward outputs are rank-local, including uneven local shapes.
        # owner_proof already checks each rank's baseline/candidate output.
        global_input = {key: value for key, value in inp.items() if key != "forward_output"}
        if common_input is not None:
            require(global_input == common_input, "Owner input fingerprints differ")
        common_input = global_input
        for side, parent, source, binding, count in (
                ("baseline", capture["checkpoint"], capture["old_source_manifest"],
                 expanded.resolve_pin(active["binding_pair"]), None),
                ("candidate", checkpoint, source_pin, migration, len(manifest["rank_parameter_names"][rank]))):
            run = proof["runs"][side]
            require(run["source_sha256"] == source["sha256"] and run["parent"] == {
                "adapter_sha256": binding["adapter"]["sha256"], "state_sha256": binding["training_state"]["sha256"],
                "resume_complete_sha256": parent["complete_sha256"]}, "Owner numerical parent/source differs")
            require(set(run["receipts"]) == {"manifest", "checkpoint", "numerics", "events", "provenance"}
                    and all(digest(value) for value in run["receipts"].values()), "Invalid raw numerical evidence hashes")
            directory = capture["source_directory"] if side == "baseline" else gate["source_directory"]
            launch_arguments(run["native_launch"], active, directory, parent, binding)
            if count is not None:
                require(run["owned_parameters"] == count and run["receipts"]["manifest"] == trial["checkpoint"]["complete_sha256"]
                        and run["receipts"]["checkpoint"] == trial_manifest["shards"][rank]["sha256"],
                        "Numerical proof not bound to durable candidate")
    validate_capacity(trials[1], active, capture, migration, checkpoint, gate["source_directory"])
    return gate


def replay_failed_owner(proof, paths, source_pin, source_directory, active):
    """Host stays stdlib-only; the pinned GPU-proof release supplies the v7 validator."""
    files = predecessor.source_files(source_pin, source_directory)
    require(SELF in files, "Physical owner-proof controller missing")
    code = '''import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/"scripts/qwen_exo"))
import resume_spark_routed_rank as controller
expected=root/"scripts/qwen_exo/resume_spark_routed_rank.py"
if not Path(controller.__file__).samefile(expected):
    raise RuntimeError("physical_controller_import_mismatch")
try:
    controller.owner_proof(*json.loads(sys.argv[3]),int(sys.argv[2]))
except ValueError as error:
    result={"passed":False,"error_type":type(error).__name__,"error":str(error)}
else:
    result={"passed":True}
result["generator_sha256"]=hashlib.sha256(expected.read_bytes()).hexdigest()
print(json.dumps(result))
'''
    result = subprocess.run(supervisor.cpu_prefix(active) + ["-c", code, source_directory,
                            str(proof["rank"]), json.dumps(paths)], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                            timeout=active["migration_timeout"])
    require(result.returncode == 0, "Isolated physical owner replay failed")
    replay = json.loads(result.stdout)
    require(replay.get("generator_sha256") == files[SELF], "Replayed controller is not physical proof source")
    require(replay.get("passed") is False and replay.get("error_type") == proof["error_type"]
            and replay.get("error") == proof["error"], "Failed owner proof error does not reproduce")
    predecessor.source_files(source_pin, source_directory)
    for pins in proof["raw_receipts"].values():
        artifacts(list(pins.values()))


def validate_rank8_rejection(pin, capture_pin, source_pin, capture, active, original):
    """Accept a failed isolated gate, never a bare reason or a trained-rank downgrade."""
    rejection = expanded.resolve_pin(pin)
    if rejection.get("schema") == CAPACITY_FAILURE_SCHEMA:
        validate_capacity_failure(pin, capture_pin, source_pin, 8)
        return rejection["failure_kind"]
    require(rejection.get("schema") == "spark-routed-rank-acceptance-failure-v1"
            and rejection.get("attempted_rank") == 8
            and rejection.get("failure_kind") in ("controller_failure", "owner_proof_failure", "timeout"),
            "Typed rank8 acceptance failure required")
    pin_matches(rejection.get("capture"), capture_pin, "Rejected capture")
    pin_matches(rejection.get("source_manifest"), source_pin, "Rejected physical source")
    predecessor.source_files(source_pin, rejection["source_directory"])
    migration, checkpoint, _ = validate_migration(rejection["migration"], capture, original, active)
    require(migration["routed_rank"] == 8, "Rejected migration is not rank8")
    tokens = rejection.get("capacity_tokens")
    require(tokens is None or (type(tokens) is int and 36 <= tokens <= 262144), "Invalid rejected capacity length")
    launch, _ = launch_arguments(rejection["launch"], active, rejection["source_directory"],
                                 checkpoint, migration, tokens)
    shutdown = expanded.resolve_pin(rejection["owned_shutdown"])
    require(shutdown.get("schema") == "spark-routed-rank-owned-shutdown-v1"
            and shutdown.get("run_id") == launch["run_id"] and shutdown.get("stopped") is True,
            "Rejected trial shutdown missing")
    pin_matches(shutdown.get("launch"), rejection["launch"], "Shutdown launch")
    owners = shutdown.get("owners")
    require(isinstance(owners, list) and len(owners) == 4, "Rejected shutdown omits owners")
    for rank, row in enumerate(owners):
        require(row.get("rank") == rank and row.get("host") == launch["hosts"][rank]
                and row.get("container_name") == launch["container_names"][rank]
                and row.get("child_pid") == launch["child_pids"][rank]
                and row.get("container_stopped") is True and row.get("child_stopped") is True,
                "Rejected trial owned process remains unresolved")
    artifacts(shutdown.get("evidence"))
    kind = rejection["failure_kind"]
    if kind == "controller_failure":
        result = expanded.resolve_pin(rejection["controller_result"])
        codes = result.get("exit_codes", {})
        require(result.get("run_id") == launch["run_id"] and result.get("passed") is False
                and ((isinstance(codes, dict) and any(type(code) is int and code != 0 for code in codes.values()))
                     or (isinstance(result.get("error_type"), str) and bool(result["error_type"]))),
                "Native controller failure evidence missing")
    elif kind == "timeout":
        job = expanded.resolve_pin(rejection["bounded_job"])
        owner = job.get("owner", {})
        require(job.get("schema") == "spark-routed-rank-bounded-job-v1"
                and job.get("run_id") == launch["run_id"] and job.get("timed_out") is True
                and type(owner.get("pid")) is int and owner["pid"] > 0
                and type(owner.get("start_ticks")) is int and owner["start_ticks"] > 0
                and isinstance(owner.get("host"), str) and bool(owner["host"])
                and isinstance(owner.get("boot_id"), str) and bool(owner["boot_id"])
                and all(positive(job.get(key)) for key in ("started_at", "deadline", "observed_at"))
                and job["started_at"] < job["deadline"] <= job["observed_at"],
                "Bounded owned timeout evidence missing")
        pin_matches(shutdown.get("bounded_job"), rejection["bounded_job"], "Shutdown bounded job")
        require(shutdown.get("owner") == owner and shutdown.get("owner_stopped") is True
                and shutdown.get("deadline") == job["deadline"]
                and positive(shutdown.get("observed_at")) and shutdown["observed_at"] >= job["observed_at"],
                "Timed-out owner shutdown unconfirmed")
    else:
        proof = expanded.resolve_pin(rejection["failed_owner_proof"])
        rank = proof.get("rank")
        require(proof.get("schema") == "spark-routed-rank-failed-owner-proof-v1"
                and proof.get("passed") is False and type(rank) is int and 0 <= rank < 4
                and isinstance(proof.get("error"), str) and bool(proof["error"])
                and isinstance(proof.get("error_type"), str) and bool(proof["error_type"])
                and proof.get("generator_sha256") == sha(__file__)
                and tokens is None, "Failed owner proof missing")
        paths = []
        for side, parent, binding, source, directory in (
                ("baseline", capture["checkpoint"], expanded.resolve_pin(active["binding_pair"]),
                 capture["old_source_manifest"], capture["source_directory"]),
                ("candidate", checkpoint, migration, source_pin, rejection["source_directory"])):
            pins = proof["raw_receipts"][side]
            require(set(pins) == {"manifest", "checkpoint", "numerics", "events", "provenance"},
                    "Failed proof omits raw receipts")
            artifacts(list(pins.values()))
            provenance = expanded.resolve_pin(pins["provenance"])
            require(provenance.get("source_sha256") == source["sha256"] and provenance.get("parent") == {
                "adapter_sha256": binding["adapter"]["sha256"], "state_sha256": binding["training_state"]["sha256"],
                "resume_complete_sha256": parent["complete_sha256"]}, "Failed proof source/parent differs")
            evidence = provenance["launch_evidence"]
            native_pin = {"path": evidence["launch_path"], "sha256": evidence["launch_sha256"]}
            launch_arguments(native_pin, active, directory, parent, binding)
            if side == "candidate":
                pin_matches(native_pin, rejection["launch"], "Failed proof candidate launch")
            paths.append({key: value["path"] for key, value in pins.items()})
        replay_failed_owner(proof, paths, source_pin, rejection["source_directory"], active)
    return kind


def validate_baseline(plan, capture, active, original, source_pin):
    failure = expanded.resolve_pin(plan["failures"])
    require(failure.get("schema") == "spark-routed-rank-baseline-recovery-v1"
            and failure.get("operator_authorized") is True and failure.get("recovered_rank") == 4,
            "Explicit unchanged-rank4 restoration required")
    pin_matches(failure.get("capture"), plan["capture"], "Recovery capture")
    candidate = failure["source_manifest"]
    predecessor.source_files(candidate, failure["source_directory"])
    validate_capacity_failure(failure["rank16_failure"], plan["capture"], candidate, 16)
    reason = validate_rank8_rejection(failure["rank8_failure"], plan["capture"], candidate, capture, active, original)
    require(plan.get("fallback_reason") == reason, "Rank4 fallback reason changed")
    claims = Path(active["root"]) / "direct-fix-resume-claims"
    require(not (claims / (capture["checkpoint"]["complete_sha256"] + ".json")).exists(),
            "Original parent already claimed; cannot fall back after formal rank continuation")
    before = predecessor.source_files(capture["old_source_manifest"], capture["source_directory"])
    after = predecessor.source_files(source_pin, plan["source_directory"])
    require(set(before) <= set(after) and predecessor.changes(before, after) <= OPERATIONS_CHANGES
            and after.get(SELF) == sha(__file__), "Baseline restoration changed runtime bytes")
    require(plan["binding_pair"] == active["binding_pair"] and plan["checkpoint"] == capture["checkpoint"]
            and "migration" not in plan and "gates" not in plan, "Baseline restoration changed parent")
    return expanded.resolve_pin(active["binding_pair"]), capture["checkpoint"], original


def validate_plan(plan, remote=False):
    require(plan.get("schema") == SCHEMA and plan.get("runner_sha256") == sha(__file__), "Rank runner changed")
    capture, parent, active, terminal, original, _ = predecessor.capture_inputs(plan["capture"])
    source_pin = {"path": plan["source_manifest"], "sha256": plan["source_manifest_sha256"]}
    if plan["routed_rank"] == 4:
        migration, checkpoint, manifest = validate_baseline(plan, capture, active, original, source_pin)
    else:
        validate_source(capture, source_pin, plan["source_directory"])
        gate = expanded.resolve_pin(plan["gates"])
        proof_pin = validate_proof_source(gate, source_pin, plan["source_directory"])
        migration, checkpoint, manifest = validate_migration(plan["migration"], capture, original, active)
        validate_gates(plan["gates"], plan["capture"], plan["migration"], proof_pin,
                       capture, active, migration, checkpoint, manifest)
        require(plan["binding_pair"] == plan["migration"] and plan["routed_rank"] == migration["routed_rank"],
                "Physical rank binding differs")
    require(plan["checkpoint"] == checkpoint and plan["start_cursor"] == capture["checkpoint"]["cursor"]
            and plan["epoch_action"] is None and plan["performance_flags"] == FLAGS,
            "Resume cursor/rank/action changed")
    require(active.get("performance_flags", {}).get("training_allocator_reclaim_mib") == 8192
            and active.get("performance_flags", {}).get("training_expert_stream", False) is False,
            "Captured performance policy differs")
    for key in ("base_step", "target_step", "target_count", "selection", "dataset_receipt"):
        require(plan[key] == active[key], "Captured contract changed: " + key)
    retention_authorized = plan.get("retention_latest_two_authorized")
    require(type(retention_authorized) is bool and (plan["routed_rank"] == 4 or retention_authorized),
            "Explicit retention authorization missing")
    expected_retention = LATEST_TWO_RETENTION if retention_authorized else active["retention"]
    require(plan.get("retention") == expected_retention, "Authorized checkpoint retention changed")
    release_files = expanded.resolve_pin(source_pin)["files"]
    for field, relative, module in (
            ("ordered_helper_sha256", "scripts/qwen_exo/run_spark_ordered_corpus.py", expanded.ordered),
            ("supervisor_sha256", "scripts/qwen_exo/supervise_spark_expanded_training.py", supervisor),
            ("monitor_sha256", "scripts/qwen_exo/monitor_spark_replay.py", expanded.evidence)):
        require(plan.get(field) == release_files.get(relative) == sha(module.__file__),
                "Release helper/monitor changed")
    require(plan["options"] == dict(active["options"], output=plan["output"]), "Training options changed")
    require(plan["root"] == active["root"] and plan["parent"] == plan["output"]
            and plan["supervisor_output"] == plan["output"], "Marker/root scope differs")
    output, source, root = (Path(plan[key]).resolve() for key in ("output", "source_directory", "root"))
    require(output.is_relative_to(root) and source.is_relative_to(root)
            and not output.is_relative_to(source) and not source.is_relative_to(output)
            and not output.is_relative_to(Path(parent["output"]).resolve())
            and not source.is_relative_to(Path(capture["source_directory"]).resolve()), "Fresh source/output required")
    supervisor.validate_release(plan)
    supervisor.check_markers(plan)
    if not remote:
        return None, migration, manifest
    module = supervisor.recovery_helper(plan)
    require(not any(module.alive(terminal.get(key)) for key in ("owner", "controller", "watchdog", "observer")),
            "Predecessor still running")
    module.require_stopped(terminal)
    latest, _, _ = supervisor.reconcile(module, active, terminal)
    require(latest == capture["checkpoint"], "Latest original full-state checkpoint changed")
    supervisor.validate_release(plan, module)
    for rank, host in enumerate(plan["options"]["hosts"]):
        files = {migration[key]["path"]: migration[key]["sha256"] for key in ("adapter", "training_state")}
        files[str(Path(checkpoint["directory"]) / "COMPLETE.json")] = checkpoint["complete_sha256"]
        for cp, meta in ((capture["checkpoint"], original), (checkpoint, manifest)):
            row = meta["shards"][rank]
            files[str(Path(cp["directory"]) / row["file"])] = row["sha256"]
        files.update({active["selection"][key]: active["selection"][key + "_sha256"]
                      for key in ("data", "precomputed_think", "sample_order")})
        require(module.remote_json(host, expanded.HASH_CODE, *files) == files, "Remote owner/data/binding changed")
    return module, migration, manifest


def prepare(cli):
    baseline = cli.mode == "prepare-baseline"
    require(baseline or cli.retain_latest_two, "Explicit latest-two checkpoint retention authorization required")
    keys = ("capture", "source_manifest", "failures") if baseline else ("capture", "source_manifest", "migration", "gates")
    pins = {key: {"path": str(getattr(cli, key).resolve()), "sha256": getattr(cli, key + "_sha256")}
            for key in keys}
    capture, _, active, _, original, _ = predecessor.capture_inputs(pins["capture"])
    if baseline:
        migration, checkpoint = {"routed_rank": 4}, capture["checkpoint"]
    else:
        migration, checkpoint, _ = validate_migration(pins["migration"], capture, original, active)
    output = str(cli.output.resolve())
    plan = dict(active, schema=SCHEMA, runner_sha256=sha(__file__), capture=pins["capture"],
                binding_pair=active["binding_pair"] if baseline else pins["migration"],
                output=output, parent=output, supervisor_output=output,
                source_directory=str(cli.source_directory.resolve()), source_manifest=pins["source_manifest"]["path"],
                source_manifest_sha256=pins["source_manifest"]["sha256"], options=dict(active["options"], output=output),
                checkpoint=checkpoint, start_cursor=capture["checkpoint"]["cursor"], epoch_action=None,
                performance_flags=dict(FLAGS), routed_rank=migration["routed_rank"],
                run_id="routed-rank-" + uuid.uuid4().hex[:12])
    plan["retention_latest_two_authorized"] = cli.retain_latest_two
    plan["retention"] = dict(LATEST_TWO_RETENTION if cli.retain_latest_two else active["retention"])
    plan["ordered_helper_sha256"] = sha(expanded.ordered.__file__)
    plan["monitor_sha256"] = sha(expanded.evidence.__file__)
    plan["supervisor_sha256"] = sha(supervisor.__file__)
    for key in ("migration", "gates", "failures"):
        plan.pop(key, None)
    plan.update({key: pins[key] for key in (("failures",) if baseline else ("migration", "gates"))})
    plan.pop("fallback_reason", None)
    if baseline:
        failures = expanded.resolve_pin(pins["failures"])
        plan["fallback_reason"] = expanded.resolve_pin(failures["rank8_failure"])["failure_kind"]
    # A predecessor's permission to reduce layers/chunks is deliberately revoked.
    plan.pop("authorize_oom_recovery", None)
    validate_plan(plan)
    cli.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    expanded.exclusive_json(cli.output / "plan.json", plan)
    print(json.dumps({"prepared": True, "training_started": False, "plan": expanded.pin(cli.output / "plan.json"),
                      "optimizer_step": checkpoint["optimizer_step"], "cursor": plan["start_cursor"],
                      "target_step": plan["target_step"], "routed_rank": plan["routed_rank"],
                      "fallback_reason": plan.get("fallback_reason"),
                      "requested_rank_achieved": plan["routed_rank"] in (8, 16)}))
    return 0


def authorize(cli):
    plan = expanded.pinned(cli.output / "plan.json", cli.plan_sha256)
    require(Path(plan["output"]) == cli.output.resolve(), "Output identity differs")
    module, receipt, manifest = validate_plan(plan, remote=True)
    supervisor.cpu_prefix(plan)
    with owner_lock(cli.output):
        # Shared with the predecessor controller: one captured parent may be
        # consumed once, including an explicitly chosen unchanged-rank4 recovery.
        claims = Path(plan["root"]) / "direct-fix-resume-claims"
        claims.mkdir(exist_ok=True)
        capture = expanded.resolve_pin(plan["capture"])
        expanded.exclusive_json(claims / (capture["checkpoint"]["complete_sha256"] + ".json"),
                                {"plan": expanded.pin(cli.output / "plan.json"), "owner": module.identity(os.getpid())})
        expanded.exclusive_json(cli.output / "authorization.json", {"plan_sha256": cli.plan_sha256,
            "migration": plan.get("migration"), "gates": plan.get("gates"), "failures": plan.get("failures"),
            "authorized_at": time.time()})
        previous = {sig: signal.signal(sig, lambda *_: (cli.output / "STOP").touch(exist_ok=True))
                    for sig in (signal.SIGINT, signal.SIGTERM)}
        checkpoint = plan["checkpoint"]
        current, reconciled = None, False
        try:
            policy = (manifest["training"]["context_query_chunk_size"], manifest["adapter_metadata"]["config"]["last_layer"])
            supervisor.check_markers(plan)
            current = direct.phase_plan(plan, checkpoint, plan["start_cursor"], None, policy, 0)
            state, closure = supervisor.execute_phase(module, current, receipt, plan)
            if closure:
                require(closure["checkpoint"]["optimizer_step"] == plan["target_step"]
                        and closure["checkpoint"]["cursor"] == plan["target_count"], "Wrong terminal cursor")
                module.atomic(cli.output / "final.json", {"state": "verified_completed", "phase": closure,
                    "routed_rank": plan["routed_rank"], "requested_rank_achieved": plan["routed_rank"] in (8, 16),
                    "fallback_reason": plan.get("fallback_reason"),
                    "automatic_restart": False})
                return 0
            # Always reconcile before honoring STOP; never lose an acknowledged
            # latest update and never reinterpret OOM as authority to shrink.
            checkpoint, _, _ = supervisor.reconcile(module, current, state)
            require(checkpoint["optimizer_step"] == plan["base_step"] + checkpoint["cursor"], "Reconciled cursor differs")
            module.atomic(cli.output / "stopped-checkpoint.json", checkpoint)
            reconciled = True
            raise ValueError("Training stopped; reconcile full state before a new authorization. "
                             "Cannot downgrade already-trained rank16 without a new migration decision.")
        except BaseException as error:
            reconciliation_error = None
            if not reconciled and current is not None and (Path(current["output"]) / "phase.json").is_file():
                try:
                    failed_state = load(Path(current["output"]) / "phase.json")
                    module.require_stopped(failed_state)
                    checkpoint, _, _ = supervisor.reconcile(module, current, failed_state)
                    require(checkpoint["optimizer_step"] == plan["base_step"] + checkpoint["cursor"],
                            "Reconciled exception cursor differs")
                    module.atomic(cli.output / "stopped-checkpoint.json", checkpoint)
                    reconciled = True
                except BaseException as reconcile_error:
                    # Do not mislabel the initial parent as the latest state.
                    checkpoint = None
                    reconciliation_error = type(reconcile_error).__name__
            module.atomic(cli.output / "failure.json", {"schema": SCHEMA, "error_type": type(error).__name__,
                "automatic_restart": False, "automatic_rank_downgrade": False, "checkpoint": checkpoint,
                "reconciled": reconciled, "reconciliation_error": reconciliation_error,
                "routed_rank": plan["routed_rank"], "observed_at": time.time()})
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, artifacts_ in (("prepare", ("migration", "gates")), ("prepare-baseline", ("failures",))):
        prep = modes.add_parser(mode)
        prep.add_argument("--output", type=Path, required=True)
        for name in ("capture", "source-manifest", *artifacts_):
            prep.add_argument("--" + name, type=Path, required=True)
            prep.add_argument("--" + name + "-sha256", required=True)
        prep.add_argument("--source-directory", type=Path, required=True)
        prep.add_argument("--retain-latest-two", action="store_true", required=mode == "prepare",
                          help="Authorize latest-two retention only for this new run")
    run = modes.add_parser("authorize")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--plan-sha256", required=True)
    proof = modes.add_parser("owner-proof")
    proof.add_argument("--rank", type=int, required=True)
    proof.add_argument("--output", type=Path, required=True)
    for side in ("a", "b"):
        for name in ("numerics", "checkpoint", "manifest", "events", "provenance"):
            proof.add_argument("--" + side + "-" + name, required=True)
    cli = parser.parse_args(argv)
    if cli.mode == "owner-proof":
        paths = [{name: getattr(cli, side + "_" + name)
                  for name in ("numerics", "checkpoint", "manifest", "events", "provenance")}
                 for side in ("a", "b")]
        raw_receipts = {side: {key: expanded.pin(path) for key, path in values.items()}
                        for side, values in zip(("baseline", "candidate"), paths)}
        try:
            report = owner_proof(*paths, cli.rank)
        except ValueError as error:
            report = {"schema": "spark-routed-rank-failed-owner-proof-v1", "passed": False,
                      "generator_sha256": sha(__file__), "rank": cli.rank,
                      "error_type": type(error).__name__, "error": str(error), "raw_receipts": raw_receipts}
        expanded.exclusive_json(cli.output, report)
        print(json.dumps({"passed": report["passed"], "rank": cli.rank, "receipt": expanded.pin(cli.output)}))
        return 0 if report["passed"] else 1
    return prepare(cli) if cli.mode in ("prepare", "prepare-baseline") else authorize(cli)


if __name__ == "__main__":
    raise SystemExit(main())
