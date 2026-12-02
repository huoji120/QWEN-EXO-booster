"""Checkpoint-bound source decisions and explicit pause/capture for selective replay.

Run pause only with --authorize-stop. It writes STOP, lets the existing owner and
watchdog clean up, then collects the NEWEST committed checkpoint. It never kills
unrelated processes, changes old plans/claims, or launches training. Capture is
not a promise to stop at a requested step: uncommitted computation may be lost.

The resume driver's optional --transition/--transition-sha256 consumes a v1
source-decision JSON. Required keys: schema, original_directory,
predecessor_plan_sha256, checkpoint (directory/complete_sha256/optimizer_step/
cursor), decision (original|candidate|guarded_backward). Candidate additionally requires
source_directory, source_manifest, source_manifest_sha256, trainer_arguments,
admission, admission_sha256. Original accepts an optional rejected_admission
and rejected_admission_sha256, preserving failed A/B evidence without admitting
it. Original always executes the original source with no candidate flags.

Candidate receipt schema spark-replay-source-admission-v1 binds checkpoint,
original_plan_sha256, source_manifest_sha256, selection, trainer_arguments and
requires passed/strict_passed plus exact forward/loss/all_gradients/next_adam/
rng checks. evidence is a nonempty list of {path, sha256} immutable artifacts.
This driver only verifies receipts; it never manufactures numerical evidence.

Guarded backward is NOT strict admission. Its separate v1 receipt has
status=guard_pending, decision=guarded_backward, the same checkpoint/source/data
bindings, witness metadata and four named component evidence hashes. Only cache
192 MiB, repeated-KV reuse and the SHA-bound first-update witness are allowed.
The production trainer must admit all four actual updates before first publish.
An original transition may include fallback_authorization + its SHA256: a
spark-replay-guarded-fallback-v1 receipt binding the failed predecessor plan,
phase digest, checkpoint, run_id and either FIRST_UPDATE_WITNESS_REJECTED or
SAFE_STARTUP_ERROR. Its evidence is hash-bound; safe startup errors additionally
bind the exact phase error_type/error. Automatic fallback is zero-commit only,
after independently stopping all owners and reconciling every rank. No old
strict receipt or failed full-step comparison is promoted by this mode.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import time

from resume_spark_truncated_replay import load, sha, require, HEX, owner_lock


def read_transition(cli):
    require(sha(cli.transition) == cli.transition_sha256, "Source decision digest changed")
    change = load(cli.transition)
    require(change.get("schema") == "spark-replay-source-decision-v1"
            and change.get("decision") in ("original", "candidate", "guarded_backward"), "Invalid source decision")
    original = Path(change["original_directory"]).resolve()
    require(str(original) == change["original_directory"] and original.is_relative_to(cli.root)
            and original != cli.root and not original.is_relative_to(cli.root / "source")
            and HEX.fullmatch(change["predecessor_plan_sha256"]), "Unsafe original/plan binding")
    require(not cli.output.is_relative_to(original) and not original.is_relative_to(cli.output),
            "Continuation output must not overlap original evidence")
    require(sha(cli.predecessor / "plan.json") == change["predecessor_plan_sha256"],
            "Predecessor plan changed")
    require(change["checkpoint"]["directory"] == str(cli.checkpoint_directory)
            and change["checkpoint"]["complete_sha256"] == cli.checkpoint_sha256,
            "Source decision checkpoint differs from explicit resume checkpoint")
    return change


def stopped_checkpoint(module, root, predecessor, previous, expected_plan, args):
    state = load(predecessor / "phase.json")
    require(state.get("status") in ("failed", "stopped", "completed") and state.get("phase") == "replay"
            and state.get("plan_sha256") == expected_plan and Path(state["root"]).resolve() == root
            and state["hosts"] == args.hosts
            and ((predecessor / "STOP").is_file() or state.get("status") == "completed"),
            "Predecessor is not a stopped, bound replay")
    identities = [state.get(k) for k in ("owner", "controller", "watchdog")]
    for attempt in state.get("attempts", []):
        identities += [attempt.get("controller"), *attempt.get("local_child_identities", [])]
    require(all(not module.alive(item) for item in identities), "Predecessor still owns live processes")
    if not state.get("attempts") and previous.get("transition", {}).get("decision") == "guarded_backward":
        # Startup failed before a worker attempt was durably registered. Probe
        # the exact planned run anyway: absence in phase.json is not stop proof.
        require(state.get("status") == "failed" and not state.get("reconciliation_error"),
                "Unreconciled guarded startup cannot fall back")
        attempt = {"run_id": previous["run_id"], "hosts": args.hosts,
                   "base_step": previous["base_step"], "selection": previous["selection"]}
        probe = dict(state, attempts=[attempt])
        shutdown = module.require_stopped(probe)
        require(len(shutdown) == 4 and all(item.get("confirmed") is True for item in shutdown),
                "Guarded startup workers not confirmed stopped")
        latest, _ = module.collect_latest(args, root, attempt)
        require(latest is None, "Guarded startup published a checkpoint; fallback forbidden")
        checkpoint = previous["checkpoint"]
        require(sha(Path(checkpoint["directory"]) / "COMPLETE.json") == checkpoint["complete_sha256"],
                "Guarded startup parent changed")
        verify_owners(module, args.hosts, checkpoint)
        return checkpoint, previous["base_step"], shutdown
    require(len(state.get("attempts", [])) == 1, "Expected exactly one claimed predecessor attempt")
    attempt = state["attempts"][0]
    require(attempt["run_id"] == previous["run_id"] and attempt["selection"] == previous["selection"]
            and attempt["base_step"] == previous["base_step"] and attempt["start_cursor"] == 0
            and attempt["resume_cursor"] == previous["start_cursor"]
            and attempt["hosts"] == args.hosts and attempt["window"] == previous["window"],
            "Predecessor attempt contract changed")
    claim_key = (previous["transition"]["predecessor_plan_sha256"] if previous.get("transition")
                 else previous["original_plan_sha256"])
    claim_path = root / "replay-resume-claims" / (claim_key + ".json")
    require(state.get("predecessor_claim") == str(claim_path), "Predecessor claim path changed")
    claim = load(claim_path)
    require(claim["output"] == str(predecessor) and claim["plan_sha256"] == expected_plan
            and claim["run_id"] == previous["run_id"] and claim["checkpoint"] == previous["checkpoint"],
            "Original once-only predecessor claim is missing/changed")
    shutdown = module.require_stopped(state)
    checkpoint, _ = module.collect_latest(args, root, attempt)
    if checkpoint is None:
        # A launch that never commits may continue only from its already admitted
        # parent; collect_latest refuses a missing/corrupt published newer commit.
        checkpoint = previous["checkpoint"]
        require(sha(Path(checkpoint["directory"]) / "COMPLETE.json") == checkpoint["complete_sha256"],
                "Inherited checkpoint changed")
        verify_owners(module, args.hosts, checkpoint)
    return checkpoint, previous["base_step"], shutdown


def verify_owners(module, hosts, checkpoint):
    manifest = load(Path(checkpoint["directory"]) / "COMPLETE.json")
    require(manifest.get("schema") == "native-pipeline-lora-complete-v1"
            and manifest.get("world_size") == 4 and len(manifest["shards"]) == 4,
            "Invalid inherited COMPLETE")
    code = "import pathlib,hashlib,json,sys;p=pathlib.Path(sys.argv[1]);f=p.open('rb');print(json.dumps({'bytes':p.stat().st_size,'sha256':hashlib.file_digest(f,'sha256').hexdigest()}))"
    for rank, (host, shard) in enumerate(zip(hosts, manifest["shards"])):
        require(shard["rank"] == rank and shard["file"] == f"rank-{rank:05d}.pt", "Owner rank changed")
        path = Path(checkpoint["directory"]) / shard["file"]
        require(module.remote_json(host, code, path) == {k: shard[k] for k in ("bytes", "sha256")},
                "Inherited owner checkpoint changed on " + host)
        module.copy_named(host, path, path, shard["sha256"], shard["bytes"])


def predecessor_checkpoint(module, cli, original, args):
    change = read_transition(cli)
    previous = load(cli.predecessor / "plan.json")
    require(previous.get("schema") == "spark-truncated-replay-resume-v1"
            and previous["root"] == str(cli.root) and previous["output"] == str(cli.predecessor)
            and previous["original_plan_sha256"] == cli.original_plan_sha256
            and previous["selection"] == original["selection"]
            and previous["bindings"] == original["bindings"]
            and previous["target_step"] == cli.target_step
            and previous["target_count"] == original["selection"]["target_count"]
            and previous["capacity_fallback"] is False and previous["dataset_transfer"] is False,
            "Predecessor is not the same bounded selective continuation")
    require(previous["window"] == original["window"]
            and all(previous["options"].get(k) == v for k, v in original["options"].items()
                    if k not in ("output", "catalog")), "Continuation execution geometry changed")
    checkpoint, base, shutdown = stopped_checkpoint(module, cli.root, cli.predecessor, previous,
                                                   change["predecessor_plan_sha256"], args)
    require(checkpoint == change["checkpoint"], "Decision does not bind newest durable COMPLETE")
    cursor = checkpoint["cursor"]
    require(previous["start_cursor"] <= cursor < previous["target_count"]
            and checkpoint["optimizer_step"] == base + cursor
            and cli.target_step - checkpoint["optimizer_step"] == previous["target_count"] - cursor,
            "Original remainder/cursor changed")
    manifest = load(Path(checkpoint["directory"]) / "COMPLETE.json")
    for key in ("prepared_sha256", "precomputed_think_sha256", "sample_order_sha256"):
        selected = "data_sha256" if key == "prepared_sha256" else key
        require(manifest["training"][key] == original["selection"][selected], "Checkpoint data/order changed")
    require(manifest["training"].get("precomputed_think_manifest_sha256") is None
            and manifest["progress"]["accepted_example_indices"] == list(range(cursor)),
            "Checkpoint accepted target prefix changed")
    return checkpoint, base, shutdown


def checked_artifact(artifact):
    """Read JSON evidence only after verifying its immutable digest."""
    require(isinstance(artifact, dict) and isinstance(artifact.get("path"), str)
            and isinstance(artifact.get("sha256"), str) and HEX.fullmatch(artifact["sha256"]),
            "Invalid immutable evidence reference")
    require(sha(artifact["path"]) == artifact["sha256"], "Immutable evidence changed")
    return load(artifact["path"])


def guarded_admission(cli, original, checkpoint, change, receipt, module):
    require(receipt.get("schema") == "spark-replay-guarded-backward-admission-v1"
            and receipt.get("status") == "guard_pending"
            and receipt.get("decision") == "guarded_backward"
            and "passed" not in receipt and "strict_passed" not in receipt,
            "Guarded backward requires pending admission, not a strict-pass claim")
    flags = change["trainer_arguments"]
    require(isinstance(flags, list) and len(flags) == 7
            and flags[:4] == ["--training-qsa-cache-mib", "192", "--training-qsa-reuse-kv",
                             "--training-first-update-witness"]
            and flags[5] == "--training-first-update-witness-sha256"
            and isinstance(flags[4], str) and "\x00" not in flags[4]
            and isinstance(flags[6], str) and HEX.fullmatch(flags[6]),
            "Guarded backward accepts only cache=192, repeated KV and the bound first-update witness")
    path = PurePosixPath(flags[4])
    require(path.is_absolute() and str(path) == flags[4] and ".." not in path.parts
            and path.is_relative_to("/training") and path != PurePosixPath("/training"),
            "Witness must be an absolute container path beneath /training")
    host_path = cli.root.joinpath(*path.relative_to("/training").parts)
    witness = checked_artifact({"path": str(host_path), "sha256": flags[6]})
    require(witness.get("schema") == "native-pipeline-first-update-witness-v1"
            and witness.get("parent_complete_sha256") == checkpoint["complete_sha256"]
            and witness.get("start_optimizer_step") == checkpoint["optimizer_step"]
            and witness.get("start_sample_index") == checkpoint["cursor"]
            and witness.get("sample_order_sha256") == original["selection"]["sample_order_sha256"]
            and isinstance(witness.get("baseline_complete_sha256"), str)
            and HEX.fullmatch(witness["baseline_complete_sha256"]), "Witness parent/data binding mismatch")
    expected = {"path": flags[4], "sha256": flags[6],
                **{key: witness[key] for key in ("parent_complete_sha256", "start_optimizer_step",
                                                "start_sample_index", "baseline_complete_sha256")}}
    require(receipt.get("witness") == expected, "Guard receipt witness binding mismatch")
    code = "import pathlib,hashlib,json,sys;p=pathlib.Path(sys.argv[1]);print(json.dumps(hashlib.sha256(p.read_bytes()).hexdigest()))"
    for host in original["options"]["hosts"]:
        require(module.remote_json(host, code, host_path) == flags[6], "Witness differs on " + host)
    components = receipt.get("components")
    require(isinstance(components, dict) and set(components) == {
        "reference_forward", "compressed_replay", "repeated_kv_backward", "paired_ordered_backward"},
        "Guarded backward requires explicit component evidence")
    for artifact in components.values():
        checked_artifact(artifact)
    rejected = {"path": change.get("rejected_admission"), "sha256": change.get("rejected_admission_sha256")}
    checked_artifact(rejected)
    require(receipt.get("rejected_admission") == rejected,
            "Guarded receipt must retain, not admit, the rejected full-step evidence")


def guarded_fallback(cli, previous, checkpoint, change, module):
    state = load(cli.predecessor / "phase.json")
    require(state.get("status") == "failed" and not state.get("reconciliation_error")
            and checkpoint == previous["checkpoint"], "Guarded fallback requires an intact unchanged parent")
    receipt = checked_artifact({"path": change.get("fallback_authorization"),
                                "sha256": change.get("fallback_authorization_sha256")})
    expected = {"schema": "spark-replay-guarded-fallback-v1", "authorized": True,
                "predecessor_plan_sha256": change["predecessor_plan_sha256"],
                "phase_sha256": sha(cli.predecessor / "phase.json"), "checkpoint": checkpoint,
                "run_id": previous["run_id"]}
    require(all(receipt.get(k) == v for k, v in expected.items()), "Guarded fallback authorization mismatch")
    attempts = state.get("attempts", [])
    require(len(attempts) <= 1, "Unexpected guarded attempts")
    if attempts:
        attempt = attempts[0]
        require(attempt.get("reconciled") is True and attempt.get("consumed") == 0
                and attempt.get("checkpoint") is None
                and state.get("parent_checkpoint") == checkpoint
                and state.get("phase_cursor") == checkpoint["cursor"]
                and state.get("optimizer_step") == checkpoint["optimizer_step"],
                "Guarded fallback forbids committed or unreconciled progress")
    else:
        attempt = {"run_id": previous["run_id"], "hosts": previous["options"]["hosts"],
                   "base_step": previous["base_step"], "selection": previous["selection"]}
    shutdown = module.require_stopped(dict(state, attempts=[attempt]))
    require(len(shutdown) == 4 and all(item.get("confirmed") is True
            and item.get("status") in ("absent", "stopped") for item in shutdown),
            "Guarded fallback requires four confirmed stopped workers")
    latest, _ = module.collect_latest(argparse.Namespace(**previous["options"]), cli.root, attempt)
    require(latest is None, "Guarded arm published a checkpoint; automatic rollback forbidden")
    # COMPLETE may precede the committed event; check every owner's directory.
    code = "import pathlib,json,sys;print(json.dumps([str(p) for p in pathlib.Path(sys.argv[1]).glob('step-*/COMPLETE.json')]))"
    for host in previous["options"]["hosts"]:
        require(module.remote_json(host, code, cli.root / "runs" / previous["run_id"]) == [],
                "Guarded owner has a published checkpoint; fallback forbidden")
    evidence = receipt.get("evidence")
    require(isinstance(evidence, list) and evidence, "Guarded fallback failure evidence missing")
    documents = [checked_artifact(artifact) for artifact in evidence]
    reason = receipt.get("failure_code")
    if reason == "FIRST_UPDATE_WITNESS_REJECTED":
        witness_sha = previous["transition"]["trainer_arguments"][-1]
        require(any(doc.get("schema") == "native-pipeline-first-update-guard-v1"
                    and doc.get("status") == "rejected"
                    and doc.get("failure_code") == reason
                    and doc.get("parent_complete_sha256") == checkpoint["complete_sha256"]
                    and doc.get("witness_sha256") == witness_sha for doc in documents),
                "Guard rejection lacks typed witness evidence")
    else:
        require(reason == "SAFE_STARTUP_ERROR" and receipt.get("error_type") == state.get("error_type")
                and receipt.get("error") == state.get("error") and bool(state.get("error_type")),
                "Only an explicitly authorized safe startup error may fall back")
    verify_owners(module, previous["options"]["hosts"], checkpoint)
    fallback = {**expected, "failure_code": reason, "shutdown_receipts": shutdown,
                "authorization_sha256": change["fallback_authorization_sha256"],
                "automatic_retry": True, "committed_updates": 0}
    path = cli.output / "guarded-backward-fallback.json"
    if not path.exists():
        module.atomic(path, fallback)
    else:
        saved = load(path)
        require(all(saved.get(k) == v for k, v in fallback.items() if k != "shutdown_receipts"),
                "Guarded fallback evidence changed")


def admit(cli, original, checkpoint, module):
    change = read_transition(cli)
    if change["decision"] == "original":
        require(not any(key in change for key in ("source_directory", "source_manifest", "trainer_arguments",
                                                  "admission", "admission_sha256")),
                "Original restoration cannot enable candidate source or flags")
        if "rejected_admission" in change:
            require(sha(change["rejected_admission"]) == change["rejected_admission_sha256"],
                    "Failed candidate evidence changed")
        previous = load(cli.predecessor / "plan.json")
        if previous.get("transition", {}).get("decision") == "guarded_backward":
            guarded_fallback(cli, previous, checkpoint, change, module)
        else:
            require(not any(k in change for k in ("fallback_authorization", "fallback_authorization_sha256")),
                    "Guarded fallback authorization cannot bypass original/strict-candidate policy")
        if previous.get("transition", {}).get("decision") == "candidate":
            state = load(cli.predecessor / "phase.json")
            require(not state.get("reconciliation_error"), "Integrity/reconciliation failure forbids fallback")
            capacity, evidence = module.capacity_failure(
                argparse.Namespace(**previous["options"]), cli.root, state["attempts"][0])
            require(capacity, "Runtime candidate fallback requires verified OOM, not integrity failure")
            fallback = {"predecessor_plan_sha256": change["predecessor_plan_sha256"],
                        "checkpoint": checkpoint, "evidence": evidence, "automatic_retry": False}
            path = cli.output / "candidate-capacity-fallback.json"
            if path.exists():
                require(load(path) == fallback, "Prepared OOM fallback evidence changed")
            else:
                module.atomic(path, fallback)
        return change
    source = Path(change["source_directory"]).resolve()
    require(str(source) == change["source_directory"] and source.is_relative_to(cli.root)
            and source != cli.root and not source.is_relative_to(cli.root / "source")
            and not source.is_relative_to(cli.root / "runs") and source.is_dir()
            and all(not source.is_relative_to(path) and not path.is_relative_to(source)
                    for path in (cli.output, cli.predecessor, Path(change["original_directory"]))),
            "Candidate must use separate immutable staged source")
    require(sha(change["source_manifest"]) == change["source_manifest_sha256"], "Candidate manifest changed")
    files = load(change["source_manifest"])["files"]
    required = (*module.REQUIRED_SOURCE, "scripts/qwen_exo/run_spark_source_entry.py",
                "scripts/qwen_exo/launch_spark_pipeline.py", "scripts/qwen_exo/run_native_pipeline.py")
    require(all(name in files for name in required), "Candidate manifest omits executable sources")
    for name, digest in files.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and HEX.fullmatch(digest), "Unsafe candidate manifest entry")
    code = """import pathlib,hashlib,json,sys
root=pathlib.Path(sys.argv[1]).resolve();files=json.loads(sys.argv[2]);out={}
for name in files:
 p=(root/name).resolve()
 if not p.is_relative_to(root): raise RuntimeError('source path escape')
 with p.open('rb') as f: out[name]=hashlib.file_digest(f,'sha256').hexdigest()
for p in (root/'python/qwen_exo_booster').rglob('*.py'):
 if str(p.relative_to(root)) not in files: raise RuntimeError('unmanifested training module')
print(json.dumps(out))
"""
    for host in original["options"]["hosts"]:
        require(module.remote_json(host, code, source, json.dumps(files)) == files,
                "Candidate source differs on " + host)
    flags = change["trainer_arguments"]
    require(not any(k in change for k in ("fallback_authorization", "fallback_authorization_sha256")),
            "Fallback authorization is original-only")
    require(sha(change["admission"]) == change["admission_sha256"], "Candidate receipt changed")
    receipt = load(change["admission"])
    expected = {"checkpoint": checkpoint, "original_plan_sha256": cli.original_plan_sha256,
                "source_manifest_sha256": change["source_manifest_sha256"],
                "selection": original["selection"], "trainer_arguments": flags}
    require(all(receipt.get(k) == v for k, v in expected.items()), "Candidate source/data binding mismatch")
    if change["decision"] == "guarded_backward":
        guarded_admission(cli, original, checkpoint, change, receipt, module)
        return change
    allowed = {"--training-qsa-topk", "--training-qsa-cache-mib",
               "--training-selective-checkpoint-policy", "--training-expert-stream",
               "--training-qsa-trim-future", "--training-qsa-reuse-kv"}
    require(isinstance(flags, list) and all(isinstance(x, str) and x and "\x00" not in x for x in flags)
            and all(not x.startswith("-") or x.split("=", 1)[0] in allowed for x in flags),
            "Candidate argv may only add admitted training speed options")
    names = [x.split("=", 1)[0] for x in flags if x.startswith("--")]
    require(len(names) == len(set(names)), "Duplicate candidate speed flags")
    require(receipt.get("schema") == "spark-replay-source-admission-v1"
            and receipt.get("passed") is True and receipt.get("strict_passed") is True
            and receipt.get("decision") in (None, "candidate")
            and receipt.get("status") != "guard_pending",
            "Candidate lacks strict real numerical admission")
    require(all(receipt.get("exact", {}).get(k) is True
                for k in ("forward", "loss", "all_gradients", "next_adam", "rng")),
            "Candidate must preserve every strict numerical contract")
    evidence = receipt.get("evidence")
    require(isinstance(evidence, list) and evidence, "Candidate numerical artifacts missing")
    for artifact in evidence:
        require(sha(artifact["path"]) == artifact["sha256"], "Candidate numerical artifact changed")
    return change


def configure_command(module, plan):
    if plan["transition"]["decision"] == "original":
        return
    original_command = module.trainer_command
    def command(args, root, attempt, parent):
        argv = original_command(args, root, attempt, parent)
        source = Path(plan["transition"]["source_directory"])
        argv[1] = str(source / "scripts/qwen_exo/launch_spark_pipeline.py")
        separator = argv.index("--")
        argv[separator:separator] = ["--source-directory", str(source)]
        return argv + plan["transition"]["trainer_arguments"]
    module.trainer_command = command


def pause(cli):
    from resume_spark_truncated_replay import admitted_helper
    root, predecessor, original_directory = cli.root.resolve(), cli.predecessor.resolve(), cli.original_directory.resolve()
    require(predecessor.is_relative_to(root) and original_directory.is_relative_to(root)
            and predecessor != root and original_directory != root
            and not predecessor.is_relative_to(root / "source"), "Unsafe pause directories")
    cli.capture_directory = cli.capture_directory.resolve()
    require(cli.capture_directory.is_relative_to(root) and cli.capture_directory != root
            and all(not cli.capture_directory.is_relative_to(path)
                    and not path.is_relative_to(cli.capture_directory)
                    for path in (root / "source", root / "runs", predecessor, original_directory)),
            "Capture output must be new and outside source/run/predecessor evidence")
    require(sha(original_directory / "plan.json") == cli.original_plan_sha256
            and sha(predecessor / "plan.json") == cli.predecessor_plan_sha256, "Pause plan digest mismatch")
    original, previous = load(original_directory / "plan.json"), load(predecessor / "plan.json")
    require(previous.get("schema") == "spark-truncated-replay-resume-v1"
            and previous["original_plan_sha256"] == cli.original_plan_sha256
            and previous["root"] == str(root) and previous["output"] == str(predecessor)
            and previous["selection"] == original["selection"], "Pause lineage mismatch")
    if previous.get("transition", {}).get("decision") == "candidate":
        source = Path(previous["transition"]["source_directory"])
        require(not cli.capture_directory.is_relative_to(source), "Capture cannot mutate candidate source")
    module = admitted_helper(root, original)
    args = argparse.Namespace(**previous["options"])
    state = load(predecessor / "phase.json")
    require(state.get("plan_sha256") == cli.predecessor_plan_sha256
            and state.get("status") in ("running", "validating", "reconciling", "failed", "stopped", "completed"),
            "Replay is not active/terminal")
    cli.capture_directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    module.atomic(cli.capture_directory / "pause-request.json", {
        "original_plan_sha256": cli.original_plan_sha256, "predecessor_plan_sha256": cli.predecessor_plan_sha256,
        "predecessor": str(predecessor), "requested_at": time.time(), "owner": state.get("owner")})
    if state.get("status") != "completed":
        with (predecessor / "STOP").open("a") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(predecessor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    while True:
        require(sha(predecessor / "plan.json") == cli.predecessor_plan_sha256, "Plan changed while pausing")
        state = load(predecessor / "phase.json")
        if not any(module.alive(state.get(k)) for k in ("owner", "controller", "watchdog")):
            break
        time.sleep(2)
    with owner_lock(predecessor, existing=True):
        checkpoint, base, shutdown = stopped_checkpoint(module, root, predecessor, previous,
                                                        cli.predecessor_plan_sha256, args)
        require(checkpoint["optimizer_step"] <= previous["target_step"], "Replay exceeded finite target")
        result = {"schema": "spark-replay-pause-capture-v1", "checkpoint": checkpoint,
                  "original_directory": str(original_directory), "original_plan_sha256": cli.original_plan_sha256,
                  "predecessor": str(predecessor), "predecessor_plan_sha256": cli.predecessor_plan_sha256,
                  "base_step": base, "target_step": previous["target_step"],
                  "remaining_steps": previous["target_step"] - checkpoint["optimizer_step"],
                  "completed": checkpoint["optimizer_step"] == previous["target_step"],
                  "launch_allowed": checkpoint["optimizer_step"] < previous["target_step"],
                  "shutdown_receipts": shutdown, "training_started": False}
        module.atomic(cli.capture_directory / "capture.json", result)
        print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "predecessor", "original-directory", "capture-directory"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("original-plan-sha256", "predecessor-plan-sha256"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--authorize-stop", action="store_true", required=True)
    pause(p.parse_args())


if __name__ == "__main__":
    main()
