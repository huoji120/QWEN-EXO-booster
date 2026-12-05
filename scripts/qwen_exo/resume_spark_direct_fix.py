"""Prepare and explicitly authorize one same-data resume of a stopped direct FIX.

The stopped capture and physical trial evidence are immutable inputs. Numerical
admission or explicit unchanged-baseline recovery never manufactures exact proof.
The old STOP/plan/claim remain untouched; a new COMPLETE-keyed claim permits one
continuation, with the existing independent monitor, retention and OOM ladder.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time
import uuid

import run_spark_direct_fix as direct
import run_spark_expanded_continuation as expanded
import run_spark_ordered_corpus as ordered
import supervise_spark_expanded_training as supervisor
from resume_spark_truncated_replay import HEX, load, owner_lock, require, sha

SCHEMA = "spark-paused-direct-fix-resume-v1"
CAPTURE_SCHEMA = "spark-paused-direct-fix-capture-v1"
ADMISSION_SCHEMA = "spark-allocator-resume-admission-v1"
BASELINE_RECOVERY_SCHEMA = "spark-unchanged-baseline-resume-admission-v1"
SELF = "scripts/qwen_exo/resume_spark_direct_fix.py"
RUNTIME_CHANGES = {
    "python/qwen_exo_booster/native_pipeline_training.py",
    "python/qwen_exo_booster/native_training_allocator.py",
    "scripts/qwen_exo/run_native_pipeline.py",
}
OPERATIONS_CHANGES = {SELF, "scripts/qwen_exo/supervise_spark_expanded_training.py"}


def source_files(pin, directory):
    snapshot = expanded.resolve_pin(pin)
    require(isinstance(snapshot.get("files"), dict) and snapshot["files"], "Empty source snapshot")
    root = Path(directory).resolve()
    for name, digest in snapshot["files"].items():
        path = root / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(root)
                and HEX.fullmatch(digest) and sha(path) == digest, "Frozen source changed")
    return snapshot["files"]


def changes(before, after):
    return {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}


def capture_inputs(pin):
    capture = expanded.resolve_pin(pin)
    require(capture.get("schema") == CAPTURE_SCHEMA, "Wrong stopped capture schema")
    parent = expanded.pinned(Path(capture["parent_output"]) / "plan.json", capture["parent_plan_sha256"])
    active = expanded.pinned(Path(capture["active_output"]) / "plan.json", capture["active_plan_sha256"])
    terminal = expanded.resolve_pin(capture["terminal_phase"])
    require(Path(capture["terminal_phase"]["path"]) == Path(active["output"]) / "phase.json",
            "Terminal phase path differs")
    require(parent["output"] == capture["parent_output"] and active["output"] == capture["active_output"]
            and active["supervisor_output"] == parent["output"], "Captured plan identity differs")
    require(terminal["status"] in ("failed", "stopped")
            and terminal["plan_sha256"] == capture["active_plan_sha256"], "Parent not terminal")
    for directory in (parent["output"], active["output"]):
        require((Path(directory) / "STOP").is_file(), "Predecessor STOP missing")
    require(active["name"] == "fix" and active["base_step"] == parent["base_step"] == 7460
            and active["target_step"] == parent["target_step"] == capture["target_step"] == 10097
            and active["target_count"] == 2637, "Direct FIX scope changed")
    checkpoint = capture["checkpoint"]
    require(type(checkpoint["cursor"]) is int and 0 < checkpoint["cursor"] < 2637
            and checkpoint["optimizer_step"] == 7460 + checkpoint["cursor"], "Stopped cursor differs")
    manifest = expanded.pinned(Path(checkpoint["directory"]) / "COMPLETE.json", checkpoint["complete_sha256"])
    require(manifest["progress"]["optimizer_step"] == checkpoint["optimizer_step"]
            and manifest["progress"]["next_sample_index"] == checkpoint["cursor"]
            and manifest["world_size"] == 4 and len(manifest["shards"]) == 4, "Checkpoint progress/topology differs")
    require(len(set(active["options"]["hosts"])) == 4, "Four distinct owners required")
    require(len({row["file"] for row in manifest["shards"]}) == 4, "Duplicate owner shard")
    for row in manifest["shards"]:
        path = Path(checkpoint["directory"]) / row["file"]
        require(path.resolve().is_relative_to(Path(checkpoint["directory"]).resolve())
                and sha(path) == row["sha256"], "Captured owner shard changed")
    binding = expanded.resolve_pin(active["binding_pair"])
    for key in ("adapter", "training_state"):
        require(sha(binding[key]["path"]) == binding[key]["sha256"], "Source binding pair changed")
    require(manifest["source"] == {"adapter_sha256": binding["adapter"]["sha256"],
                                   "state_sha256": binding["training_state"]["sha256"]}, "Checkpoint binding differs")
    selection = ordered.validate_receipt(expanded.resolve_pin(active["dataset_receipt"]), Path(active["root"]))
    require(selection == active["selection"] and selection["target_count"] == 2637, "Same-data selection differs")
    for key, field in (("data", "prepared_sha256"), ("precomputed_think", "precomputed_think_sha256"),
                       ("sample_order", "sample_order_sha256")):
        require(manifest["training"][field] == selection[key + "_sha256"], "Checkpoint dataset differs")
    require(capture["source_directory"] == active["source_directory"], "Captured source directory differs")
    return capture, parent, active, terminal, manifest, binding


def validate_physical_launch(files, flags, capture, active, source_directory):
    """Bind approved options to the actual command, never to an arm label."""
    supervisor.performance_flags({"performance_flags": flags})
    provenance = load(files["provenance"])
    launch = provenance["launch_evidence"]
    require(sha(launch["launch_path"]) == launch["launch_sha256"], "Physical launch changed")
    physical = load(launch["launch_path"])
    require(physical.get("source_directory") == source_directory, "Physical source directory differs")
    argv = physical["trainer_arguments"]
    require(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv), "Invalid physical arguments")
    flag = "--training-allocator-reclaim-mib"
    stream = "--training-expert-stream"
    require(argv.count(flag) <= 1 and argv.count(stream) <= 1
            and not any(arg.startswith(flag + "=") or arg.startswith(stream + "=") for arg in argv),
            "Duplicate or noncanonical performance flag")
    require(flag not in argv or argv.index(flag) + 1 < len(argv), "Allocator value missing")
    threshold = int(argv[argv.index(flag) + 1]) if flag in argv else 0
    require(threshold == flags.get("training_allocator_reclaim_mib", 0), "Physical allocator threshold differs")
    require((stream in argv) == flags.get("training_expert_stream", False), "Physical expert stream differs")
    require(all(record["before_sha256"] == record["after_sha256"] == sha(record["path"])
                for record in launch["files"].values()), "Physical launch input changed")
    expected_inputs = {"--data": active["selection"]["data_sha256"],
                       "--precomputed-think": active["selection"]["precomputed_think_sha256"],
                       "--sample-order": active["selection"]["sample_order_sha256"],
                       "--resume-directory": capture["checkpoint"]["complete_sha256"]}
    require(all(launch["files"].get(option, {}).get("before_sha256") == digest
                for option, digest in expected_inputs.items()), "Physical trial selection/parent differs")
    return {"path": launch["launch_path"], "sha256": launch["launch_sha256"]}


def validate_baseline_recovery(admission, capture_pin, capture, active, release_files):
    """A failed trial can restore only unchanged runtime bytes and captured flags.

    Failure/result receipts are versioned, pinned metadata, not numerical passes.
    The baseline result pins every available owner artifact and physical launch;
    an incomplete baseline is allowed only for an execution failure.
    """
    require(admission["selected"] == "baseline" and "candidate" not in admission
            and "comparison" not in admission, "Failure recovery is baseline-only")
    baseline = admission["baseline"]
    flags = active.get("performance_flags", {})
    supervisor.performance_flags({"performance_flags": flags})
    supervisor.performance_flags(baseline)
    require(baseline["performance_flags"] == flags, "Captured baseline flags changed")
    old = source_files(capture["old_source_manifest"], capture["source_directory"])
    original = source_files(baseline["source_manifest"], baseline["source_directory"])
    require(not old.keys() - original.keys() and changes(old, original) <= OPERATIONS_CHANGES,
            "Recovery baseline runtime changed")
    require(not old.keys() - release_files.keys() and changes(old, release_files) <= OPERATIONS_CHANGES,
            "Recovery release runtime changed")
    failure = expanded.resolve_pin(admission["failure"])
    require(failure.get("schema") == "spark-prefetch-rejected-trial-v1"
            and failure.get("status") in ("failed", "rejected")
            and failure.get("reason") in ("execution", "numerical", "performance")
            and failure.get("capture") == capture_pin
            and failure.get("baseline_source_manifest") == baseline["source_manifest"]
            and failure.get("baseline_performance_flags") == flags, "Failure evidence identity differs")
    require(isinstance(failure.get("evidence"), list) and failure["evidence"], "Failure evidence missing")
    for evidence in failure["evidence"]:
        expanded.resolve_pin(evidence)
    result = expanded.resolve_pin(failure["baseline_result"])
    require(isinstance(failure.get("baseline_launch"), dict)
            and set(failure["baseline_launch"]) == {"path", "sha256"}, "Physical baseline launch missing")
    expanded.resolve_pin(failure["baseline_launch"])
    require(result.get("schema") == "spark-prefetch-baseline-result-v1"
            and result.get("capture") == capture_pin
            and result.get("source_manifest") == baseline["source_manifest"]
            and result.get("performance_flags") == flags
            and result.get("launch") == failure["baseline_launch"]
            and type(result.get("completed")) is bool
            and (result["completed"] or failure["reason"] == "execution"), "Physical baseline result differs")
    require(sorted(row["rank"] for row in baseline["owners"]) == list(range(4))
            and sorted(row["rank"] for row in result["owners"]) == list(range(4)), "Baseline owners missing")
    rows = {row["rank"]: row for row in result["owners"]}
    for owner in baseline["owners"]:
        files, expected = owner["files"], rows[owner["rank"]]["receipts"]
        required = {"provenance", "manifest", "checkpoint", "numerics", "events"} if result["completed"] else {"provenance"}
        require(set(files) == set(expected) and required <= set(files)
                and all(sha(path) == expected[name] for name, path in files.items()), "Baseline artifact differs")
        require(validate_physical_launch(files, flags, capture, active, baseline["source_directory"]) == failure["baseline_launch"],
                "Baseline launch differs from failure evidence")
    return flags


def validate_admission(pin, capture_pin, capture, active, release_files):
    admission = expanded.resolve_pin(pin)
    require(admission.get("schema") in (ADMISSION_SCHEMA, BASELINE_RECOVERY_SCHEMA)
            and admission["capture"] == capture_pin, "Admission capture differs")
    require(admission["selected"] in ("baseline", "candidate") and admission.get("operator_authorized") is True,
            "Explicit operator selection required")
    if admission["schema"] == BASELINE_RECOVERY_SCHEMA:
        return validate_baseline_recovery(admission, capture_pin, capture, active, release_files)
    baseline, candidate = admission["baseline"], admission["candidate"]
    old = source_files(capture["old_source_manifest"], capture["source_directory"])
    baseline_files = source_files(baseline["source_manifest"], baseline["source_directory"])
    new = source_files(candidate["source_manifest"], candidate["source_directory"])
    for files in (baseline_files, new):
        require(not old.keys() - files.keys() and changes(old, files) <= RUNTIME_CHANGES | OPERATIONS_CHANGES,
                "Trial includes unapproved source changes")
    require(baseline_files == old or baseline_files == new,
            "Baseline must use original or identical candidate source")
    flags = candidate["performance_flags"]
    captured_flags = active.get("performance_flags", {})
    supervisor.performance_flags({"performance_flags": captured_flags})
    supervisor.performance_flags(baseline)
    supervisor.performance_flags(candidate)
    require(baseline["performance_flags"] == captured_flags, "Captured baseline flags changed")
    if "training_expert_stream" in flags or "training_expert_stream" in captured_flags:
        require(baseline_files == new and changes(old, new) <= OPERATIONS_CHANGES,
                "Prefetch trial runtime source changed")
        require(flags.get("training_allocator_reclaim_mib", 0)
                == captured_flags.get("training_allocator_reclaim_mib", 0), "Prefetch changed allocator reclaim")
    selected = baseline_files if admission["selected"] == "baseline" else new
    require(not selected.keys() - release_files.keys()
            and changes(selected, release_files) <= OPERATIONS_CHANGES, "Release differs from selected source")
    report = expanded.resolve_pin(admission["comparison"])
    require(report.get("schema") == "spark-exact-training-four-rank-v1" and report.get("passed") is True,
            "Four-rank exact numerical admission missing")
    common = report["common"]
    require(common["expected_parameters"] == 98800
            and common["parent"]["resume_complete_sha256"] == capture["checkpoint"]["complete_sha256"]
            and common["input"]["sample_index"] == capture["checkpoint"]["cursor"]
            and common["input"]["capacity_only"] is False
            and common["input"]["synthetic_capacity_input"] is False,
            "Comparison is not the stopped full-model next update")
    binding = expanded.resolve_pin(active["binding_pair"])
    require(common["parent"]["adapter_sha256"] == binding["adapter"]["sha256"]
            and common["parent"]["state_sha256"] == binding["training_state"]["sha256"], "Comparison source pair differs")
    approved = set(flags) | set(captured_flags)
    allowed = common["allowed_flags"]
    require(isinstance(allowed, list) and len(set(allowed)) == len(allowed)
            and set(allowed) <= approved
            and {name for name in approved if flags.get(name) != captured_flags.get(name)} <= set(allowed),
            "Unapproved arithmetic experiment")
    owners = report["owners"]
    require(sorted(owner["rank"] for owner in owners) == list(range(4)), "Four physical owner reports required")
    require(sum(owner["owned_parameters"] for owner in owners) == 98800, "Incomplete parameter proof")
    for side, arm in (("a", baseline), ("b", candidate)):
        require(common[side]["source_sha256"] == arm["source_manifest"]["sha256"], "Comparison source SHA differs")
        require(sorted(row["rank"] for row in arm["owners"]) == list(range(4)), "Physical arm ranks missing")
        rows = {row["rank"]: row for row in arm["owners"]}
        for owner in owners:
            require(owner["passed"] is True and owner["schema"] == "spark-exact-training-owner-v1"
                    and owner["common"] == common and owner["world_size"] == 4, "Owner comparison differs")
            files = rows[owner["rank"]]["files"]
            expected = owner["runs"][side]["receipts"]
            require(set(files) == set(expected) and {"manifest", "checkpoint", "numerics", "events", "provenance"} <= set(files),
                    "Physical comparison receipt coverage differs")
            require(all(sha(path) == expected[name] for name, path in files.items()), "Physical comparison artifact changed")
            launch = validate_physical_launch(files, arm["performance_flags"], capture, active, arm["source_directory"])
            require(common[side]["launch"] is not None
                    and common[side]["launch"]["launch_sha256"] == launch["sha256"], "Launch proof differs")
    # No arbitrary speedup threshold: the operator selects using actual timing
    # and allocator/residency observations, which remain pinned evidence.
    for observation in admission["performance_observations"]:
        expanded.resolve_pin(observation)
    require(admission["performance_observations"], "Physical performance observations required")
    return admission[admission["selected"]]["performance_flags"]


def validate_plan(plan, remote=False):
    require(plan["schema"] == SCHEMA and plan["runner_sha256"] == sha(__file__), "Resume runner identity differs")
    capture, parent, active, terminal, manifest, binding = capture_inputs(plan["capture"])
    release = source_files({"path": plan["source_manifest"], "sha256": plan["source_manifest_sha256"]}, plan["source_directory"])
    require(release.get(SELF) == sha(__file__), "Resume operator absent from frozen release")
    flags = validate_admission(plan["admission"], plan["capture"], capture, active, release)
    require(plan["performance_flags"] == flags and plan["checkpoint"] == capture["checkpoint"]
            and plan["start_cursor"] == capture["checkpoint"]["cursor"] and plan["epoch_action"] is None,
            "Resume cursor/action changed")
    # Everything arithmetic/data/retention-related is copied, not user-overridable.
    for key in ("base_step", "target_step", "target_count", "selection", "binding_pair", "dataset_receipt", "retention"):
        require(plan[key] == active[key], "Captured contract changed: " + key)
    require(plan["options"] == dict(active["options"], output=plan["output"]), "Training options changed")
    require(plan["parent"] == plan["output"] and plan["supervisor_output"] == plan["output"], "Fresh marker scope differs")
    require(plan["root"] == active["root"], "Mounted root changed")
    output, source, root = (Path(plan[key]).resolve() for key in ("output", "source_directory", "root"))
    require(output.is_relative_to(root) and source.is_relative_to(root)
            and not output.is_relative_to(source) and not source.is_relative_to(output)
            and not output.is_relative_to(Path(parent["output"]).resolve())
            and not source.is_relative_to(Path(capture["source_directory"]).resolve()), "New output/source must be separate")
    supervisor.validate_release(plan)
    supervisor.check_markers(plan)
    if remote:
        module = supervisor.recovery_helper(plan)
        identities = [terminal.get(key) for key in ("owner", "controller", "watchdog", "observer")]
        require(not any(module.alive(identity) for identity in identities), "Predecessor still running")
        module.require_stopped(terminal)
        latest, _, _ = supervisor.reconcile(module, active, terminal)
        require(latest == capture["checkpoint"], "Newest committed checkpoint differs from capture")
        supervisor.validate_release(plan, module)
        for rank, host in enumerate(plan["options"]["hosts"]):
            shard = manifest["shards"][rank]
            files = {str(Path(capture["checkpoint"]["directory"]) / shard["file"]): shard["sha256"]}
            files.update({active["selection"][key]: active["selection"][key + "_sha256"]
                          for key in ("data", "precomputed_think", "sample_order")})
            require(module.remote_json(host, expanded.HASH_CODE, *files) == files, "Remote owner/data changed")
        return module, binding, manifest
    return None, binding, manifest


def prepare(cli):
    capture_pin = {"path": str(cli.capture.resolve()), "sha256": cli.capture_sha256}
    capture, _, active, _, _, _ = capture_inputs(capture_pin)
    release_pin = {"path": str(cli.source_manifest.resolve()), "sha256": cli.source_manifest_sha256}
    release = source_files(release_pin, cli.source_directory)
    admission_pin = {"path": str(cli.admission.resolve()), "sha256": cli.admission_sha256}
    flags = validate_admission(admission_pin, capture_pin, capture, active, release)
    output = str(cli.output.resolve())
    plan = dict(active, schema=SCHEMA, runner_sha256=sha(__file__), capture=capture_pin, admission=admission_pin,
                output=output, parent=output, supervisor_output=output,
                source_directory=str(cli.source_directory.resolve()), source_manifest=release_pin["path"],
                source_manifest_sha256=release_pin["sha256"], options=dict(active["options"], output=output),
                checkpoint=capture["checkpoint"], start_cursor=capture["checkpoint"]["cursor"], epoch_action=None,
                performance_flags=flags, authorize_oom_recovery=cli.authorize_oom_recovery,
                run_id="resume-direct-fix-" + uuid.uuid4().hex[:12])
    validate_plan(plan)
    cli.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    expanded.exclusive_json(cli.output / "plan.json", plan)
    print(json.dumps({"prepared": True, "training_started": False, "plan": expanded.pin(cli.output / "plan.json"),
                      "optimizer_step": capture["checkpoint"]["optimizer_step"], "cursor": plan["start_cursor"],
                      "target_step": plan["target_step"], "performance_flags": flags}))
    return 0


def authorize(cli):
    plan = expanded.pinned(cli.output / "plan.json", cli.plan_sha256)
    require(Path(plan["output"]) == cli.output.resolve(), "Output identity differs")
    module, receipt, manifest = validate_plan(plan, remote=True)
    supervisor.cpu_prefix(plan)
    with owner_lock(cli.output):
        claims = Path(plan["root"]) / "direct-fix-resume-claims"
        claims.mkdir(exist_ok=True)
        expanded.exclusive_json(claims / (plan["checkpoint"]["complete_sha256"] + ".json"),
                                {"plan": expanded.pin(cli.output / "plan.json"), "owner": module.identity(os.getpid())})
        expanded.exclusive_json(cli.output / "authorization.json", {"plan_sha256": cli.plan_sha256,
            "admission": plan["admission"], "captured_complete_sha256": plan["checkpoint"]["complete_sha256"],
            "authorized_at": time.time()})
        previous = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: (cli.output / "STOP").touch(exist_ok=True))
        checkpoint, cursor, retries = plan["checkpoint"], plan["start_cursor"], 0
        binding_pin = plan["binding_pair"]
        policy = (manifest["training"]["context_query_chunk_size"], manifest["adapter_metadata"]["config"]["last_layer"])
        print(json.dumps({"authorized": True, "plan_sha256": cli.plan_sha256, "cursor": cursor,
                          "target_step": plan["target_step"], "performance_flags": plan["performance_flags"]}), flush=True)
        try:
            while True:
                supervisor.check_markers(plan)
                current = direct.phase_plan(plan, checkpoint, cursor, None, policy, retries)
                current["binding_pair"] = binding_pin
                state, closure = supervisor.execute_phase(module, current, receipt, plan)
                if closure:
                    require(closure["checkpoint"]["optimizer_step"] == 10097
                            and closure["checkpoint"]["cursor"] == 2637, "Wrong terminal cursor")
                    module.atomic(cli.output / "final.json", {"state": "verified_completed", "phase": closure,
                        "recovery_count": retries, "performance_flags": plan["performance_flags"], "policy": list(policy)})
                    print(json.dumps({"state": "verified_completed", "optimizer_step": 10097, "cursor": 2637}))
                    return 0
                # Reconcile before honoring STOP so an already committed newest
                # update cannot be lost. STOP itself never authorizes OOM retry.
                checkpoint, _, _ = supervisor.reconcile(module, current, state)
                cursor = checkpoint["cursor"]
                require(checkpoint["optimizer_step"] == 7460 + cursor, "Reconciled cursor differs")
                module.atomic(cli.output / "stopped-checkpoint.json", checkpoint)
                supervisor.check_markers(plan)
                require(plan["authorize_oom_recovery"] and state.get("oom_evidence"), "No authorized confirmed OOM retry")
                policy = supervisor.next_policy(*policy)
                retries += 1
                checkpoint, receipt, binding_pin = supervisor.migrate(
                    module, plan, checkpoint, cli.output / ("migration-" + str(retries)), policy)
        except BaseException as error:
            module.atomic(cli.output / "failure.json", {"schema": SCHEMA, "error_type": type(error).__name__,
                "automatic_restart": False, "checkpoint": checkpoint, "observed_at": time.time()})
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare_parser = modes.add_parser("prepare")
    prepare_parser.add_argument("--output", type=Path, required=True)
    for name in ("capture", "source-manifest", "admission"):
        prepare_parser.add_argument("--" + name, type=Path, required=True)
        prepare_parser.add_argument("--" + name + "-sha256", required=True)
    prepare_parser.add_argument("--source-directory", type=Path, required=True)
    prepare_parser.add_argument("--authorize-oom-recovery", action="store_true")
    run_parser = modes.add_parser("authorize")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--plan-sha256", required=True)
    cli = parser.parse_args(argv)
    return prepare(cli) if cli.mode == "prepare" else authorize(cli)


if __name__ == "__main__":
    raise SystemExit(main())
