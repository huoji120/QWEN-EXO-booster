"""Bounded, content-blind OOM supervision of the authorized three-phase Spark run.

Run as a server-owned systemd user service with --authorize-oom-recovery. Healthy
parent runs are observation-only. Recovery creates immutable per-attempt plans;
never edits the admitted parent, clears STOP, truncates data, or starts inference.
The separately owned monitor uses the exact resumed cursor, not the original
remaining-phase cursor. Policy changes explicitly waive numerical parity.
--authorize-controller-repair additionally accepts one SHA-bound, terminal
expanded_metadata_bound failure, resuming its exact newest COMPLETE without
migration or policy degradation. It never permits automatic non-OOM retries.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

import run_spark_expanded_continuation as expanded
import run_spark_ordered_corpus as ordered
import monitor_spark_replay as evidence
from resume_spark_truncated_replay import load, owner_lock, require, sha

SCHEMA = "spark-expanded-oom-supervisor-v1"
POLICIES = ((128, 47), (64, 47), (32, 47), (32, 43), (32, 39), (32, 35), (32, 31))
NAMES = ("remaining", "replay", "fix")
MIGRATION = "scripts/qwen_exo/prepare_pipeline_oom_recovery.py"
# Only classification leaves the host; logs/errors can contain arbitrary payloads.
OOM_PROBE = r'''import json,pathlib,re,subprocess,sys
run=pathlib.Path(sys.argv[1]);rank=int(sys.argv[2]);rid=sys.argv[3]
f=run/('rank-%02d'%rank)/'failure.json'
v=json.loads(f.read_text()) if f.exists() else {}
text=str(v.get('error_type',''))+': '+str(v.get('error',''))
cuda=bool(re.search(r'CUDA out of memory|CUDA error: out of memory|torch\.cuda\.OutOfMemoryError',text,re.I))
fatal=bool(re.search(r'non.?finite|NaN|corrupt|identity.{0,30}changed|hash.{0,30}mismatch',text,re.I))
r=subprocess.run(['docker','inspect','--format','{{json .}}','qwen250k-'+rid+'-r'+str(rank)],capture_output=True,text=True)
owned=False;oom=False;cid=None
if r.returncode==0:
 d=json.loads(r.stdout);owned=d.get('Config',{}).get('Labels',{}).get('qwen-exo-pipeline-run')==rid
 if not owned:raise ValueError('container identity mismatch')
 oom=d.get('State',{}).get('OOMKilled') is True;cid=d['Id']
print(json.dumps(dict(rank=rank,cuda_oom=cuda,integrity_failure=fatal,owned=owned,oom_killed=oom,container_id=cid,failure_sha256=__import__('hashlib').sha256(f.read_bytes()).hexdigest() if f.exists() else None)))'''
FINITE_PROBE = '''import hashlib,json,pathlib,sys,torch
p=pathlib.Path(sys.argv[1]);expected=sys.argv[2]
with p.open('rb') as f:before=hashlib.file_digest(f,'sha256').hexdigest()
assert before==expected
value=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
count=0
def visit(v):
 global count
 if isinstance(v,torch.Tensor):
  assert bool(torch.isfinite(v).all());count+=1
 elif isinstance(v,dict):
  for x in v.values():visit(x)
 elif isinstance(v,(list,tuple)):
  for x in v:visit(x)
visit(value)
with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==before
assert count>0
print(json.dumps(dict(sha256=before,finite=True,tensor_count=count)))'''


def next_policy(chunk, layer):
    index = POLICIES.index((chunk, layer))
    require(index + 1 < len(POLICIES), "Bounded OOM recovery exhausted")
    return POLICIES[index + 1]


def check_markers(plan):
    for directory in (plan["output"], plan["parent"], plan["root"], plan.get("supervisor_output", plan["output"])):
        require(not any((Path(directory) / name).exists() for name in
                        ("STOP", "NO_REPLAY", "NO_RECOVERY")), "Explicit queue/stop marker")


def cpu_prefix(plan):
    prefix = expanded.pinned(plan["cpu_prefix"]["path"], plan["cpu_prefix"]["sha256"])
    require(isinstance(prefix, list) and len(prefix) > 4 and all(isinstance(arg, str) for arg in prefix)
            and prefix[:2] == ["docker", "run"] and "--runtime=runc" in prefix
            and "--network=none" in prefix and "--read-only" in prefix
            and "CUDA_VISIBLE_DEVICES=" in prefix and not any(arg.startswith("--gpus") for arg in prefix),
            "CPU-only explicit Docker argv required")
    return prefix


def recovery_helper(plan):
    module = ordered.helper(plan)
    module.SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=120",
                  "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6"]
    return module


def rank_probe(host, rank, plan, root, timeout, final_step=None):
    arguments = ["--probe", "--run", str(root / "runs" / plan["run_id"]), "--rank", str(rank),
                 "--start-cursor", str(plan["start_cursor"]), "--target-count", str(plan["target_count"]),
                 "--base-step", str(plan["base_step"])]
    arguments += ["--checkpoint-interval", str(plan.get("performance_flags", {}).get("checkpoint_interval", 1))]
    for key in ("expected_transfer", "expected_restart"):
        if plan.get(key) is not None:
            arguments += ["--" + key.replace("_", "-"), json.dumps(plan[key])]
    if final_step is not None:
        arguments += ["--final-step", str(final_step)]
    module = recovery_helper(plan)
    result = module.remote(host, ["python3", "-c", Path(evidence.__file__).read_text(), *arguments], timeout=timeout)
    require(result.returncode == 0 and len(result.stdout) <= evidence.MAX_JSON, "Owner metadata probe failed")
    value = json.loads(result.stdout)
    require(value.get("rank") == rank, "Owner metadata rank differs")
    return value


def finite_owners(plan, step):
    module = recovery_helper(plan)
    directory = Path(plan["root"]) / "runs" / plan["run_id"] / f"step-{step:06d}"
    manifest = load(directory / "COMPLETE.json")
    prefix = cpu_prefix(plan)
    def probe(pair):
        host, shard = pair
        result = module.remote(host, prefix + ["-c", FINITE_PROBE, str(directory / shard["file"]), shard["sha256"]],
                               timeout=900)
        require(result.returncode == 0 and len(result.stdout) < 8192, "Owner finite CPU proof failed")
        value = json.loads(result.stdout)
        require(value.get("finite") is True and value["sha256"] == shard["sha256"], "Owner finite proof differs")
        return value
    with ThreadPoolExecutor(max_workers=4) as pool:
        owners = list(pool.map(probe, zip(plan["options"]["hosts"], manifest["shards"])))
    require(len(owners) == 4, "Finite proof requires all four owners")
    return {"complete_sha256":sha(directory / "COMPLETE.json"), "owners":owners, "discarded_updates":0}


def validate_release(plan, module=None):
    root, source = Path(plan["root"]), Path(plan["source_directory"])
    require(source.is_absolute() and source.resolve().is_relative_to(root.resolve()), "Release outside mounted root")
    snapshot = expanded.pinned(plan["source_manifest"], plan["source_manifest_sha256"])
    required = (MIGRATION, ordered.HELPER, "scripts/qwen_exo/launch_spark_pipeline.py",
                "scripts/qwen_exo/supervise_spark_expanded_training.py")
    require(all(name in snapshot["files"] for name in required), "Incomplete frozen recovery release")
    files = {}
    for name, digest in snapshot["files"].items():
        path = source / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(source.resolve())
                and sha(path) == digest, "Frozen recovery source changed")
        files[str(path)] = digest
    require(sha(__file__) == snapshot["files"][required[-1]], "Supervisor differs from frozen release")
    if module:
        for host in plan["options"]["hosts"]:
            require(module.remote_json(host, expanded.HASH_CODE, *files) == files, "Remote recovery release differs")


def oom_evidence(module, root, attempt):
    rows = []
    for rank, host in enumerate(attempt["hosts"]):
        run = root / "runs" / attempt["run_id"]
        row = module.remote_json(host, OOM_PROBE, run, rank, attempt["run_id"])
        # launch_spark_pipeline writes SSH launcher output on the coordinator;
        # rank failure.json and container state remain on the owning host.
        log = run / "controller-logs" / (host + ".log")
        if log.exists():
            with log.open(errors="replace") as stream:
                for line in stream:
                    row["cuda_oom"] |= bool(re.search(
                        r"CUDA out of memory|CUDA error: out of memory|torch\.cuda\.OutOfMemoryError", line, re.I))
                    row["integrity_failure"] |= bool(re.search(
                        r"non.?finite|NaN|corrupt|identity.{0,30}changed|hash.{0,30}mismatch", line, re.I))
        observed = attempt.get("host_processes", {}).get(host, {})
        require(not row.get("container_id") or not observed or
                row["container_id"] == observed.get("container_id"), "OOM container identity changed")
        row["captured_owned_oom"] = bool(observed.get("container_id") and
            (observed.get("oom_killed") is True or
             (observed.get("boot_id") and observed.get("start_ticks") and
              observed.get("memory_events", {}).get("oom_kill", 0) > 0)))
        rows.append(row)
    require(not any(row["integrity_failure"] for row in rows), "Integrity/numeric failure is not recoverable OOM")
    require(any(row["cuda_oom"] or (row["owned"] and row["oom_killed"]) or
                row["captured_owned_oom"] for row in rows), "No owned CUDA/cgroup OOM evidence; no retry")
    return rows


def stop_owned(module, state):
    # The parent's SIGTERM handler publishes STOP. Terminate only its owned
    # launcher; the parent then closes normally through its failure handler.
    saved = state.get("controller")
    if saved and saved != module.identity(os.getpid()):
        module.terminate(saved)
    deadline = time.monotonic() + 180
    while any(module.alive(state.get(key)) and state[key] != module.identity(os.getpid())
              for key in ("owner", "controller")) and time.monotonic() < deadline:
        for key in ("owner", "controller"):
            saved = state.get(key)
            if saved and saved != module.identity(os.getpid()):
                try:
                    os.waitpid(saved["pid"], os.WNOHANG)
                except ChildProcessError:
                    pass
        time.sleep(1)
    require(not any(module.alive(state.get(key)) and state[key] != module.identity(os.getpid())
                    for key in ("owner", "controller")), "Previous process closure unresolved")
    return module.require_stopped(state)


def select_phase(original, completed, active, checkpoint, committed):
    names = [item["name"] for item in completed]
    require(names == list(NAMES[:len(names)]) and len(names) < 3, "Completed phase order differs")
    require(active == NAMES[len(names)], "Cannot repeat or skip a phase")
    phase = next(item for item in expanded.phases(original, checkpoint) if item["name"] == active)
    if committed or active == "remaining":
        phase.update(start_cursor=checkpoint["cursor"], epoch_action=None)
        require(checkpoint["optimizer_step"] == phase["base_step"] + checkpoint["cursor"], "Resume cursor/base mismatch")
    else:
        require(checkpoint["optimizer_step"] == phase["base_step"], "Epoch predecessor endpoint differs")
    require(phase["start_cursor"] < phase["target_count"], "Endpoint requires existing independent closure, not replay")
    return phase


def verify_completed(completed):
    require([item["name"] for item in completed] == list(NAMES[:len(completed)]), "Completed phase order differs")
    for item in completed:
        if item.get("skipped_empty"):
            require(item["name"] == "remaining" and item["checkpoint"]["optimizer_step"] == 7460,
                    "Invalid empty phase")
        else:
            proof = expanded.resolve_pin(item["proof"])
            require(proof["state"] == "verified_completed" and proof["checkpoint"] == item["checkpoint"],
                    "Completed phase proof changed")


def collect_latest(module, args, root, attempt):
    try:
        return module.collect_latest(args, root, attempt)
    finally:
        # The existing collector loads failure files to reconcile publication
        # receipts. Do not persist arbitrary exception text in our new state.
        if "failure_reports" in attempt:
            attempt["failure_reports"] = [{key: report.get(key) for key in
                ("error_type", "publication_status")} for report in attempt["failure_reports"]]


def reconcile(module, original, state):
    attempt = state["attempts"][-1]
    args = argparse.Namespace(**original["options"])
    parent = attempt["parent_checkpoint"]
    parent_manifest = expanded.pinned(Path(parent["directory"]) / "COMPLETE.json", parent["complete_sha256"])
    args.adapter_sha256 = parent_manifest["source"]["adapter_sha256"]
    args.state_sha256 = parent_manifest["source"]["state_sha256"]
    latest, summary = collect_latest(module, args, Path(original["root"]), attempt)
    phase = dict(original, name=attempt["name"], run_id=attempt["run_id"],
                 base_step=attempt["base_step"], start_cursor=attempt["start_cursor"],
                 selection=attempt["selection"], target_count=attempt["selection"]["target_count"])
    phase["target_step"] = phase["base_step"] + phase["target_count"]
    phase["epoch_action"] = attempt.get("epoch_action", None if phase["name"] == "remaining" else
                                        ("restart" if phase["name"] == "replay" else "transfer"))
    if latest:
        expanded.validate_commit(Path(latest["directory"]) / "COMPLETE.json", phase, parent, parent_manifest)
    return latest or parent, latest is not None, summary


def migrate(module, plan, checkpoint, destination, policy):
    chunk, layer = policy
    validate_release(plan, module)
    command = cpu_prefix(plan) + [str(Path(plan["source_directory"]) / MIGRATION),
               "--checkpoint-directory", checkpoint["directory"], "--checkpoint-sha256", checkpoint["complete_sha256"],
               "--profile", plan["options"]["profile"], "--output", str(destination),
               "--query-chunk-size", str(chunk), "--last-layer", str(layer)]
    # Migration emits metadata only, but never forward arbitrary helper output.
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, timeout=plan["migration_timeout"])
    require(result.returncode == 0, "CPU recovery migration failed")
    path = destination / "migration-receipt.json"
    receipt = load(path)
    require(receipt["schema"] == "native-pipeline-oom-recovery-v1"
            and receipt["parent"]["complete_sha256"] == checkpoint["complete_sha256"]
            and Path(receipt["parent"]["directory"]) == Path(checkpoint["directory"])
            and (receipt["query_chunk_size"], receipt["last_layer"]) == policy
            and receipt["optimizer_step"] == checkpoint["optimizer_step"]
            and receipt["next_sample_index"] == checkpoint["cursor"]
            and receipt["training_started"] is False and receipt["numerical_parity_claimed"] is False,
            "Migration receipt lineage differs")
    for key in ("verified", "retained_tensors_bitwise", "retained_adam_bitwise", "retained_ages_identical",
                "rank_rng_bitwise", "progress_preserved", "pair_verified"):
        require(receipt["verification"].get(key) is True, "Migration preservation proof missing: " + key)
    expected_sources = {Path(name).name: sha(Path(plan["source_directory"]) / name) for name in
        (MIGRATION, "scripts/qwen_exo/prepare_expanded_pipeline_layers.py",
         "python/qwen_exo_booster/native_pipeline_checkpoint.py", "python/qwen_exo_booster/native_context_model.py")}
    require(receipt["migration_source"] == expected_sources, "Migration imported a different frozen release")
    distributed = receipt["distributed_checkpoint"]
    complete = Path(distributed["directory"]) / "COMPLETE.json"
    manifest = expanded.pinned(complete, distributed["complete_sha256"])
    require(manifest["progress"]["optimizer_session_step"] == receipt["optimizer_session_step"], "Adam age changed")
    for key in ("adapter", "training_state"):
        require(sha(receipt[key]["path"]) == receipt[key]["sha256"], "Migration artifact changed")
    files = [path, complete, Path(receipt["adapter"]["path"]), Path(receipt["training_state"]["path"])]
    for host in plan["options"]["hosts"]:
        for file in files:
            module.push_named(host, file)
    # Resume broadcasts all shards from coordinator; retain each new owner copy
    # too, so every COMPLETE remains independently recoverable on its owner.
    for host, shard in zip(plan["options"]["hosts"], manifest["shards"]):
        file = complete.parent / shard["file"]
        require(sha(file) == shard["sha256"], "Migrated owner shard changed")
        module.push_named(host, file)
    return dict(directory=str(complete.parent), complete_sha256=sha(complete),
                optimizer_step=checkpoint["optimizer_step"], cursor=checkpoint["cursor"]), receipt, expanded.pin(path)


def monitor(cli):
    plan = expanded.pinned(cli.plan, cli.plan_sha256)
    validate_release(plan)
    # Reuse the established event/owner verifier with long SSH establishment;
    # this assignment is confined to the independent monitor process.
    evidence.rank_probe = rank_probe
    output = Path(plan["output"])
    directory = output / "monitor"
    directory.mkdir(exist_ok=True)
    with owner_lock(directory):
        status = {"plan_sha256": cli.plan_sha256, "observer": evidence.identity(os.getpid())}
        cache = []
        deadline = time.monotonic() + plan["run_timeout"]
        try:
            while time.monotonic() < deadline:
                require(sha(cli.plan) == cli.plan_sha256, "Recovery monitor plan changed")
                check_markers(plan)
                state = load(output / "phase.json")
                require(state["plan_sha256"] == cli.plan_sha256, "Recovery state plan changed")
                require(evidence.alive(state["owner"]), "Recovery owner disappeared")
                require(state["status"] not in ("failed", "stopped"), "Recovery owner failed")
                status.update(observed_at=time.time(), state=state["status"])
                evidence.atomic(directory / "status.json", status)
                # A requested partial final save is not a completed training
                # phase. Its owner validates it through the recovery path.
                draining = (Path(plan["root"]) / "runs" / plan["run_id"] / "DRAIN").is_file()
                if state["status"] not in ("launching", "prepared") and (
                    not draining or state["status"] == "awaiting_phase_proof"
                ):
                    expanded.observe_phase(plan, plan["checkpoint"], state,
                        argparse.Namespace(output=output, plan_sha256=cli.plan_sha256, probe_timeout=360), cache)
                first = directory / (plan["name"] + "-first-update.json")
                finite = directory / "first-finite.json"
                if first.exists() and not finite.exists():
                    proof = finite_owners(plan, plan["checkpoint"]["optimizer_step"] + 1)
                    require(proof["complete_sha256"] == load(first)["complete_sha256"], "First finite proof changed")
                    evidence.atomic(finite, dict(proof, plan_sha256=cli.plan_sha256))
                if (directory / (plan["name"] + "-final.json")).exists():
                    require(finite.exists(), "Missing real first-update finite proof")
                    proof = finite_owners(plan, plan["target_step"])
                    evidence.atomic(directory / "final-finite.json", dict(proof, plan_sha256=cli.plan_sha256))
                    return 0
                time.sleep(cli.interval)
            raise ValueError("Independent monitor finite deadline exceeded")
        except BaseException as error:
            evidence.atomic(directory / "failure.json", dict(status, error_type=type(error).__name__))
            raise


def performance_flags(plan):
    """Performance-only flags survive phase cloning and OOM migration."""
    flags = plan.get("performance_flags", {})
    require(isinstance(flags, dict) and set(flags) <= {"training_allocator_reclaim_mib", "training_expert_stream",
            "checkpoint_interval", "async_checkpoint", "training_qsa_cache_mib", "dynamic_checkpoint_mib",
            "long_recompute_above"},
            "Unapproved runtime performance flag")
    value = flags.get("training_allocator_reclaim_mib", 0)
    require(type(value) is int and value >= 0, "Invalid allocator reclaim threshold")
    stream = flags.get("training_expert_stream", False)
    require(type(stream) is bool, "Invalid expert stream toggle")
    argv = ["--training-allocator-reclaim-mib", str(value)] if value else []
    if stream:
        argv.append("--training-expert-stream")
    interval = flags.get("checkpoint_interval", 1)
    background = flags.get("async_checkpoint", False)
    require(type(interval) is int and interval in (1, 5) and type(background) is bool,
            "Invalid durable checkpoint settings")
    if interval != 1:
        require(plan.get("retention") == {"mode": "latest_only", "latest": 2}, "Need sparse retention")
        argv.extend(["--checkpoint-interval", str(interval)])
    if background:
        argv.append("--async-checkpoint")
    cache = flags.get("training_qsa_cache_mib", 192)
    require(type(cache) is int and 0 <= cache <= 512, "Invalid QSA selection cache budget")
    dynamic = flags.get("dynamic_checkpoint_mib", 0)
    require(type(dynamic) is int and 0 <= dynamic <= 512, "Invalid dynamic activation budget")
    if dynamic:
        argv.extend(["--dynamic-checkpoint-mib", str(dynamic)])
    threshold = flags.get("long_recompute_above", 0)
    require(type(threshold) is int and 0 <= threshold < 262144, "Invalid long recomputation threshold")
    if threshold:
        argv.extend(["--long-recompute-above", str(threshold)])
    return argv


def execute_phase(module, plan, receipt, supervisor):
    output = Path(plan["output"])
    runtime_flags = performance_flags(plan)
    require(not (Path(plan["root"]) / "runs" / plan["run_id"]).exists(), "Recovery run already exists")
    output.mkdir(mode=0o700, exist_ok=False)
    expanded.exclusive_json(output / "plan.json", plan)
    digest = sha(output / "plan.json")
    checkpoint = plan["checkpoint"]
    attempt = {"run_id": plan["run_id"], "name": plan["name"], "phase": "replay",
               "epoch_action": plan["epoch_action"], "start_cursor": plan["start_cursor"],
               "base_step": plan["base_step"], "resume_cursor": plan["start_cursor"],
               "resume_step": checkpoint["optimizer_step"], "window": 262144,
               "hosts": plan["options"]["hosts"], "selection": plan["selection"],
               "parent_checkpoint": checkpoint, "started_at": time.time()}
    state = {"status": "launching", "phase": "replay", "root": plan["root"], "hosts": attempt["hosts"],
             "owner": module.identity(os.getpid()), "controller": None, "attempts": [attempt],
             "parent_checkpoint": checkpoint, "phase_cursor": plan["start_cursor"],
             "plan_sha256": digest, "updated_at": time.time()}
    evidence.atomic(output / "phase.json", state)
    observer = subprocess.Popen([sys.executable, __file__, "--monitor", "--plan", str(output / "plan.json"),
        "--plan-sha256", digest, "--interval", str(supervisor["interval"])], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state["observer"] = module.identity(observer.pid)
    watchdog = subprocess.Popen([sys.executable, str(Path(plan["source_directory"]) / ordered.HELPER),
        "--watchdog", str(output), "--owner-json", json.dumps(state["owner"])], stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    state["watchdog"] = module.identity(watchdog.pid)
    evidence.atomic(output / "phase.json", state)
    args = argparse.Namespace(**plan["options"])
    for key, artifact in (("initial_adapter", "adapter"), ("training_state", "training_state")):
        setattr(args, key, module.container_path(Path(plan["root"]), receipt[artifact]["path"]))
    args.adapter_sha256, args.state_sha256 = receipt["adapter"]["sha256"], receipt["training_state"]["sha256"]
    retention = ordered.Retention(module, plan, checkpoint, validate=expanded.validate_commit)
    original_command, original_atomic = module.trainer_command, module.atomic
    start = time.monotonic()
    last_progress = [start, checkpoint["optimizer_step"]]
    def guarded_atomic(path, value):
        if Path(path) == output / "phase.json":
            check_markers(plan)
            require(time.monotonic() - start < plan["run_timeout"], "Finite run deadline exceeded")
            require(expanded.monitor_ready(plan, digest), "Independent recovery monitor unavailable")
            step = value.get("progress_summary", {}).get("committed_step", 0)
            if step > last_progress[1]:
                last_progress[:] = [time.monotonic(), step]
            require(time.monotonic() - last_progress[0] < plan["progress_timeout"], "Durable progress deadline exceeded")
            if value.get("observed_progress"):
                value["observed_progress"]["phase_cursor"] = step - plan["base_step"]
            heartbeat(supervisor, plan, value)
            original_atomic(path, value)
            if step and not (Path(plan["root"]) / "runs" / plan["run_id"] / "DRAIN").is_file():
                retention.tick(step)
        else:
            original_atomic(path, value)
    try:
        ready_deadline = time.monotonic() + 180
        while not expanded.monitor_ready(plan, digest):
            require(observer.poll() is None and time.monotonic() < ready_deadline, "Recovery monitor did not start")
            check_markers(plan)
            time.sleep(1)
        module.trainer_command = lambda a, r, t, p: expanded.command(
            argparse.Namespace(trainer_command=original_command), plan, a, r, t, p) + runtime_flags
        module.atomic = guarded_atomic
        module.supervise(args, Path(plan["root"]), output, state, attempt)
        module.atomic = original_atomic
        if attempt.get("controller_exit_code") != 0:
            state["oom_evidence"] = oom_evidence(module, Path(plan["root"]), attempt)
            raise ValueError("Owned worker failed with confirmed OOM")
        state["shutdown_receipts"] = module.require_stopped(state)
        latest, summary = collect_latest(module, args, Path(plan["root"]), attempt)
        reconciled = latest or checkpoint
        state.update(parent_checkpoint=reconciled, progress_summary=summary,
                     optimizer_step=reconciled["optimizer_step"], phase_cursor=reconciled["cursor"])
        if (latest and latest["optimizer_step"] < plan["target_step"]
                and (Path(plan["root"]) / "runs" / plan["run_id"] / "DRAIN").is_file()):
            require(attempt.get("controller_exit_code") == 0, "Drain worker exit failed")
            expanded.validate_commit(Path(latest["directory"]) / "COMPLETE.json", plan, checkpoint,
                                     expanded.pinned(Path(checkpoint["directory"]) / "COMPLETE.json",
                                                     checkpoint["complete_sha256"]))
            state.update(status="stopped", drained=True)
            original_atomic(output / "phase.json", state)
            return state, None
        require(attempt.get("controller_exit_code") == 0 and latest
                and latest["optimizer_step"] == plan["target_step"], "Phase incomplete")
        state.update(status="awaiting_phase_proof", updated_at=time.time())
        original_atomic(output / "phase.json", state)
        deadline = time.monotonic() + 1800
        proof_path = output / "monitor" / (plan["name"] + "-final.json")
        while not proof_path.exists() or observer.poll() is None:
            require(time.monotonic() < deadline, "Independent closure deadline exceeded")
            require(observer.poll() in (None, 0), "Independent closure failed")
            check_markers(plan)
            heartbeat(supervisor, plan, state)
            time.sleep(supervisor["interval"])
        proof = load(proof_path)
        require(observer.returncode == 0 and proof["checkpoint"] == latest
                and proof["plan_sha256"] == digest and proof["state"] == "verified_completed",
                "Recovery closure mismatch")
        if plan["retention"].get("mode") == "latest_only":
            retention.tick(plan["target_step"])
        state.update(status="completed")
        original_atomic(output / "phase.json", state)
        return state, {"name": plan["name"], "checkpoint": latest, "proof": expanded.pin(proof_path)}
    except BaseException as error:
        module.atomic = original_atomic
        # Capture before publishing failed (the watchdog removes containers).
        try:
            state["oom_evidence"] = state.get("oom_evidence") or oom_evidence(module, Path(plan["root"]), attempt)
        finally:
            state.update(status="failed", error_type=type(error).__name__)
            original_atomic(output / "phase.json", state)
            state["shutdown_receipts"] = stop_owned(module, state)
            original_atomic(output / "phase.json", state)
        return state, None
    finally:
        module.atomic, module.trainer_command = original_atomic, original_command
        module.terminate(state.get("observer"))
        module.terminate(state.get("watchdog"))
        for child in (observer, watchdog):
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                raise ValueError("Owned monitor/watchdog closure unresolved")


def heartbeat(supervisor, phase, state):
    evidence.atomic(Path(supervisor["output"]) / "status.json", {
        "schema": SCHEMA, "owner": evidence.identity(os.getpid()), "observed_at": time.time(),
        "active_plan": str(Path(phase["output"]) / "plan.json"),
        "active_plan_sha256": sha(Path(phase["output"]) / "plan.json"),
        "phase_file_sha256": sha(Path(phase["output"]) / "phase.json"),
        "status": state["status"], "optimizer_step": state.get("progress_summary", {}).get("committed_step"),
        "completed_phases": supervisor.get("completed_phases", [])})


def validate_original(path, digest, remote=False):
    # Its operations validator deliberately binds __file__ to the original
    # immutable operations directory. Never impersonate that directory from
    # the new recovery release or weaken the original provenance check.
    plan = expanded.pinned(path, digest)
    code = '''import pathlib,sys
sys.path.insert(0,sys.argv[1])
import run_spark_expanded_continuation as controller
plan=controller.pinned(sys.argv[2],sys.argv[3])
module=None
if sys.argv[4]=='remote':
 module=controller.ordered.helper(dict(plan,source_directory=plan['operations_directory']))
 module.SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=120','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6']
controller.validate_plan(plan,module)
'''
    result = subprocess.run([sys.executable, "-c", code,
        str(Path(plan["operations_directory"]) / "scripts/qwen_exo"), str(path), digest,
        "remote" if remote else "local"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=900)
    require(result.returncode == 0, "Original bound operations validation failed")


def controller_repair(plan, original, state, module):
    receipt = expanded.resolve_pin(plan["controller_repair"])
    require(receipt.get("schema") == "spark-expanded-controller-repair-v1"
            and receipt.get("reason") == "expanded_metadata_bound"
            and receipt["parent_plan_sha256"] == sha(Path(original["output"]) / "plan.json"),
            "Not the explicitly authorized expanded metadata repair")
    require(state["status"] == "failed" and state.get("error_type") == "ValueError"
            and not any(module.alive(state.get(key)) for key in ("owner", "controller")),
            "Controller repair requires terminal closed owners")
    require(Path(receipt["parent_phase"]["path"]).resolve() == Path(original["output"]).resolve() / "phase.json"
            and expanded.resolve_pin(receipt["parent_phase"]) == state, "Repair terminal phase differs")
    shutdown = state.get("shutdown_receipts", [])
    require(len(shutdown) == 4 and all(item.get("status") in ("stopped", "absent") for item in shutdown),
            "Repair needs all four closed owner receipts")
    old_monitor = Path(original["operations_directory"]) / "scripts/qwen_exo/monitor_spark_replay.py"
    require(Path(receipt["failed_monitor"]["path"]).resolve() == old_monitor.resolve()
            and receipt["failed_monitor"]["sha256"] == original["monitor_sha256"]
            and sha(old_monitor) == original["monitor_sha256"], "Failed monitor source differs")
    require(Path(receipt["fixed_monitor"]["path"]).resolve() == Path(evidence.__file__).resolve()
            and sha(evidence.__file__) == receipt["fixed_monitor"]["sha256"]
            and type(evidence.MAX_JSON) is int and 0 < evidence.MAX_JSON <= 512 * 1024 * 1024,
            "Fixed bounded metadata monitor differs")
    logfile = Path(receipt["failure_log"]["path"])
    require(logfile.resolve().is_relative_to(Path(plan["root"]).resolve())
            and sha(logfile) == receipt["failure_log"]["sha256"], "Repair failure log differs")
    trace, final_line = False, ""
    with logfile.open(errors="replace") as stream:
        for line in stream:
            trace = trace or "monitor_spark_replay.py" in line
            if line.strip():
                final_line = line.strip()
    require(trace and final_line.endswith("ValueError: Metadata exceeds bounded JSON size"),
            "Repair is restricted to the exact metadata-bound traceback")
    require(Path(receipt["authorization"]["path"]).resolve() == Path(original["output"]).resolve() / "authorization.json",
            "Repair authorization path differs")
    authorization = expanded.resolve_pin(receipt["authorization"])
    _, migration = expanded.validate_authorization(original, authorization)
    checkpoint = receipt["newest_checkpoint"]
    manifest_path = Path(checkpoint["directory"]) / "COMPLETE.json"
    require(manifest_path.stat().st_size <= evidence.MAX_JSON,
            "Fixed monitor cannot read committed metadata")
    manifest = expanded.pinned(manifest_path, checkpoint["complete_sha256"])
    require(manifest["source"] == {"adapter_sha256":migration["adapter"]["sha256"],
                                   "state_sha256":migration["training_state"]["sha256"]}
            and manifest["progress"]["optimizer_step"] == checkpoint["optimizer_step"]
            and manifest["progress"]["next_sample_index"] == checkpoint["cursor"],
            "Repair checkpoint binding pair or cursor differs")
    return receipt, migration, authorization["migration_receipt"]


def claim_supervisor(plan, parent_sha):
    directory = Path(plan["root"]) / "expanded-oom-supervisor-claims"
    directory.mkdir(exist_ok=True)
    original = directory / (parent_sha + ".json")
    repair_pin = plan.get("controller_repair")
    with owner_lock(directory):
        target = original
        if repair_pin:
            repair = expanded.resolve_pin(repair_pin)
            require(repair.get("schema") == "spark-expanded-controller-repair-v1"
                    and repair.get("reason") == "expanded_metadata_bound"
                    and repair.get("parent_plan_sha256") == parent_sha,
                    "Repair claim authorization differs")
            previous = repair.get("previous_supervisor")
            if original.exists():
                require(isinstance(previous, dict)
                        and Path(previous["claim"]["path"]).resolve() == original.resolve(),
                        "Existing supervisor claim needs pinned previous_supervisor")
                old = expanded.resolve_pin(previous["claim"])
                require(old.get("owner") is not None and not evidence.alive(old["owner"]),
                        "Previous claimed supervisor remains alive")
                old_plan = expanded.resolve_pin(old["plan"])
                require(old_plan.get("schema") == SCHEMA and old_plan["parent"] == plan["parent"]
                        and old_plan["root"] == plan["root"]
                        and Path(previous["failure"]["path"]).resolve() ==
                            Path(old_plan["output"]).resolve() / "failure.json",
                        "Previous supervisor terminal artifact belongs to another run")
                failure = expanded.resolve_pin(previous["failure"])
                require(failure.get("schema") == SCHEMA and failure.get("error_type") == "ValueError"
                        and failure.get("automatic_restart") is False,
                        "Previous supervisor is not terminal failed")
            else:
                require(previous is None, "Pinned prior supervisor claim is missing")
            # A second receipt cannot create a second repair from the same
            # terminal parent. Existing repair claims are never cleared.
            require(not any(directory.glob(parent_sha + "-repair-*.json")),
                    "This terminal parent already has an explicit repair claim")
            target = directory / (parent_sha + "-repair-" + repair_pin["sha256"] + ".json")
        expanded.exclusive_json(target, {"plan":expanded.pin(Path(plan["output"]) / "plan.json"),
                                        "owner":evidence.identity(os.getpid())})
    return target


def supervise(cli):
    require(cli.authorize_oom_recovery, "Explicit OOM recovery authorization required")
    original = expanded.pinned(cli.parent / "plan.json", cli.parent_plan_sha256)
    validate_original(cli.parent / "plan.json", cli.parent_plan_sha256)
    repair_pin = None
    if getattr(cli, "authorize_controller_repair", False):
        require(cli.controller_repair_receipt is not None and cli.controller_repair_receipt_sha256,
                "Explicit SHA-bound controller repair receipt required")
        expanded.pinned(cli.controller_repair_receipt, cli.controller_repair_receipt_sha256)
        repair_pin = {"path":str(cli.controller_repair_receipt), "sha256":cli.controller_repair_receipt_sha256}
    else:
        require(not getattr(cli, "controller_repair_receipt", None), "Repair receipt requires explicit authorization")
    require(cli.output.is_relative_to(Path(original["root"])) and not cli.output.exists(), "Fresh mounted output required")
    plan = dict(original, schema=SCHEMA, output=str(cli.output), parent=str(cli.parent),
                source_directory=str(cli.source_directory), source_manifest=str(cli.source_manifest),
                source_manifest_sha256=cli.source_manifest_sha256, supervisor_sha256=sha(__file__),
                interval=cli.interval, run_timeout=cli.run_timeout, progress_timeout=cli.progress_timeout,
                migration_timeout=cli.migration_timeout, completed_phases=[],
                cpu_prefix=expanded.pin(cli.cpu_prefix_json),
                controller_repair=repair_pin,
                authorized_numeric_drift=True, authorized_reduced_layer_coverage=True,
                policy_order=[list(item) for item in POLICIES], max_recoveries=len(POLICIES)-1)
    validate_release(plan)
    cpu_prefix(plan)
    cli.output.mkdir(mode=0o700)
    expanded.exclusive_json(cli.output / "plan.json", plan)
    claim_supervisor(plan, cli.parent_plan_sha256)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: (cli.output / "STOP").touch(exist_ok=True))
    with owner_lock(cli.output):
        module = ordered.helper(plan)
        module.SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=120",
                      "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6"]
        deadline, last_progress, last_step = time.monotonic()+cli.run_timeout, time.monotonic(), None
        while True:
            check_markers(plan)
            require(sha(cli.parent / "plan.json") == cli.parent_plan_sha256, "Parent plan changed")
            state = load(cli.parent / "phase.json")
            require(state["plan_sha256"] == cli.parent_plan_sha256, "Parent phase identity changed")
            heartbeat(plan, original, state)
            if state["status"] == "completed":
                if not (cli.parent / "monitor/final.json").exists():
                    require(time.monotonic() < deadline and expanded.monitor_ready(original, cli.parent_plan_sha256),
                            "Parent final monitor unavailable")
                    time.sleep(cli.interval)
                    continue
                final = load(cli.parent / "monitor/final.json")
                require(final["state"] == "verified_completed", "Parent final evidence missing")
                verify_completed(state["completed_phases"])
                require(len(state["completed_phases"]) == 3 and state["optimizer_step"] == 10186
                        and state["phase_cursor"] == 2637, "Parent final endpoint differs")
                evidence.atomic(cli.output / "final.json", {"state": "verified_completed", "recovery_count": 0,
                    "parent_final": expanded.pin(cli.parent / "monitor/final.json")})
                return 0
            if state["status"] in ("failed", "reconciliation_required") or not module.alive(state.get("owner")):
                break
            step = state.get("progress_summary", {}).get("committed_step")
            if step != last_step:
                last_progress, last_step = time.monotonic(), step
            require(time.monotonic() < deadline and time.monotonic()-last_progress < cli.progress_timeout,
                    "Parent bounded observation expired; no speculative restart")
            require(time.time()-state.get("updated_at", 0) < 1800, "Parent heartbeat stale; no speculative restart")
            try:
                monitor_available = expanded.monitor_ready(original, cli.parent_plan_sha256)
            except ValueError:
                monitor_available = False
            if not monitor_available:
                require(state.get("attempts"), "Parent monitor lost before worker launch")
                oom_evidence(module, Path(plan["root"]), state["attempts"][-1])
                break
            time.sleep(cli.interval)
        require(state.get("attempts"), "Failure before worker launch is not OOM recovery")
        repair, receipt, migration_pin = None, None, None
        if repair_pin:
            repair, receipt, migration_pin = controller_repair(plan, original, state, module)
            proof = None
        else:
            proof = oom_evidence(module, Path(plan["root"]), state["attempts"][-1])
        stop_owned(module, state)
        # Parent may have committed during signal-driven cleanup. Re-read it.
        state = load(cli.parent / "phase.json")
        completed = list(state["completed_phases"])
        verify_completed(completed)
        plan["completed_phases"] = completed
        checkpoint, committed, _ = reconcile(module, original, state)
        if repair is not None:
            require(committed and checkpoint == repair["newest_checkpoint"],
                    "Actual latest COMPLETE differs from authorized repair; never fall back")
        phase = select_phase(original, completed, state["attempts"][-1]["name"], checkpoint, committed)
        policy = (128, 47)
        source_manifest = expanded.pinned(Path(checkpoint["directory"]) / "COMPLETE.json", checkpoint["complete_sha256"])
        require((source_manifest["training"]["context_query_chunk_size"],
                 source_manifest["adapter_metadata"]["config"]["last_layer"]) == policy,
                "Initial recovery policy differs from actual checkpoint")
        retries = 0
        while len(completed) < 3:
            check_markers(plan)
            if proof is not None:
                policy = next_policy(*policy)
                retries += 1
                checkpoint, receipt, migration_pin = migrate(module, plan, checkpoint,
                    cli.output / f"migration-{retries}", policy)
            require(receipt is not None, "Recovery artifacts unavailable")
            run_id = "oom-"+phase["name"]+"-"+uuid.uuid4().hex[:12]
            current = dict(phase, source_directory=plan["source_directory"], source_manifest=plan["source_manifest"],
                source_manifest_sha256=plan["source_manifest_sha256"], output=str(cli.output/run_id),
                parent=str(cli.parent), run_id=run_id, checkpoint=checkpoint,
                options=dict(original["options"], query_chunk_size=policy[0], output=str(cli.output/run_id)),
                run_timeout=cli.run_timeout, progress_timeout=cli.progress_timeout,
                cpu_prefix=plan["cpu_prefix"], supervisor_output=plan["output"],
                controller_repair=repair_pin if retries == 0 else None,
                migration=migration_pin, recovery_index=retries, oom_evidence=proof,
                completed_phases=list(completed), authorized_numeric_drift=True,
                reduced_layer_coverage={"first_layer":16,"last_layer":policy[1]},
                execution_memory_policy={"context_query_chunk_size":policy[0],"numerical_parity_claimed":False})
            claims = Path(plan["root"]) / "expanded-oom-recovery-claims"
            claims.mkdir(exist_ok=True)
            expanded.exclusive_json(claims / (checkpoint["complete_sha256"]+"-"+phase["name"]+".json"),
                {"supervisor_plan":expanded.pin(cli.output/"plan.json"),"output":current["output"],"run_id":run_id})
            validate_release(plan, module)
            validate_original(cli.parent / "plan.json", cli.parent_plan_sha256, remote=True)
            state, closure = execute_phase(module, current, receipt, plan)
            if closure:
                completed.append(closure)
                plan["completed_phases"] = completed
                evidence.atomic(cli.output/"completed-phases.json", completed)
                checkpoint = closure["checkpoint"]
                if len(completed) == 3:
                    break
                phase = select_phase(original, completed, NAMES[len(completed)], checkpoint, False)
                proof = None
            else:
                check_markers(plan)
                proof = state["oom_evidence"]
                checkpoint, committed, _ = reconcile(module, current, state)
                phase = select_phase(original, completed, current["name"], checkpoint, committed)
        verify_completed(completed)
        require(checkpoint["optimizer_step"] == 10186 and checkpoint["cursor"] == 2637, "Final endpoint differs")
        evidence.atomic(cli.output/"final.json", {"state":"verified_completed","recovery_count":retries,
            "phases":completed,"policy":list(policy),"numerical_parity_claimed":False})
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--parent-plan-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-directory", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--source-manifest-sha256")
    parser.add_argument("--cpu-prefix-json", type=Path)
    parser.add_argument("--authorize-oom-recovery", action="store_true")
    parser.add_argument("--authorize-controller-repair", action="store_true")
    parser.add_argument("--controller-repair-receipt", type=Path)
    parser.add_argument("--controller-repair-receipt-sha256")
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("--run-timeout", type=float, default=30*86400)
    parser.add_argument("--progress-timeout", type=float, default=12*3600)
    parser.add_argument("--migration-timeout", type=float, default=3600)
    cli = parser.parse_args()
    require(all(math.isfinite(value) and value > 0 for value in (cli.interval, cli.run_timeout, cli.progress_timeout, cli.migration_timeout)),
            "All deadlines must be finite positive values")
    if cli.monitor:
        require(cli.plan is not None and cli.plan_sha256, "Monitor plan required")
        return monitor(cli)
    require(all(getattr(cli,key) is not None for key in ("parent","parent_plan_sha256","output",
        "source_directory","source_manifest","source_manifest_sha256","cpu_prefix_json")), "Pinned parent/release/output required")
    try:
        return supervise(cli)
    except BaseException as error:
        if cli.output.is_dir():
            evidence.atomic(cli.output/"failure.json", {"schema":SCHEMA,"error_type":type(error).__name__,
                "observed_at":time.time(),"automatic_restart":False})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
