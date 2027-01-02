"""Independently observe one admitted, finite Spark replay; never control training.

Run as a separate systemd --user service with Restart=no and the same SSH identity
as the controller. Required CLI pins bind the new plan, original plan, start and
end steps, and number of new updates. The service exits zero only after the phase
is completed AND every new commit/event and all four final owner payloads verify.
A process exit, loss metric, or COMPLETE marker alone is not success.

Only monitor/status.json, monitor/final.json and monitor/failure.json are written.
Status is bounded and atomic; terminal evidence is retained and never overwritten.
No signals, GPU imports, Docker commands, training retries, or state edits occur.
A stale heartbeat is an alert, not a deadline for a legitimate long update. Dead
owners, rank failures, invalid lineage, and unavailable evidence exit nonzero for
systemd inspection. Metadata-only remote probes use Python's standard library;
checkpoint tensor bytes are hashed but never materialized or executed.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid
import zipfile

HEX = re.compile(r"[0-9a-f]{64}")
# Routed rank16 v7 COMPLETE is 169,389,360 bytes. Keep a bounded ceiling for
# JSON, metadata pickles and owner responses rather than accepting arbitrary input.
MAX_JSON = 512 * 1024 * 1024
MAX_EVENT = 1024 * 1024
AGES = ("parameter_step_offsets", "parameter_birth_steps", "parameter_inactive_steps")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    require(len(raw) <= MAX_JSON, "Metadata exceeds bounded JSON size")
    return json.loads(raw)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"host": socket.gethostname(), "pid": pid, "start_ticks": int(fields[19]),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(saved):
    return bool(saved and type(saved.get("pid")) is int and identity(saved["pid"]) == saved)


def tensor_placeholder(*_args, **_kwargs):
    return None


class MetadataUnpickler(pickle.Unpickler):
    """Read primitive ownership metadata, with inert tensor/storage replacements.

    No Torch/NumPy modules are imported. No arbitrary pickle global, extension,
    persistent loader, or tensor rebuild code is allowed to run.
    """
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
            return tensor_placeholder
        if module == "torch" and name in ("FloatStorage", "DoubleStorage", "HalfStorage",
                "BFloat16Storage", "LongStorage", "IntStorage", "ShortStorage", "CharStorage",
                "ByteStorage", "BoolStorage", "UntypedStorage"):
            return tensor_placeholder
        raise ValueError("Checkpoint contains an unsupported pickle global")

    def persistent_load(self, value):
        require(isinstance(value, tuple) and len(value) >= 1 and value[0] == "storage",
                "Unsupported checkpoint persistent reference")
        return None


def payload_metadata(path):
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if entry.filename.endswith("/data.pkl")]
        require(len(entries) == 1 and entries[0].file_size <= MAX_JSON,
                "Checkpoint requires one bounded metadata pickle")
        with archive.open(entries[0]) as stream:
            raw = stream.read(MAX_JSON + 1)
        require(len(raw) <= MAX_JSON, "Checkpoint metadata too large")
    value = MetadataUnpickler(io.BytesIO(raw)).load()
    require(isinstance(value, dict), "Checkpoint payload is not a metadata mapping")
    return {key: value[key] for key in ("schema", "rank", "world_size", "source",
            "parameter_names", "global_parameter_names", "global_optimizer_groups",
            "adapter_metadata", "training", "progress")}


def checkpoint_steps(start, target, interval):
    """First-update proof, regular durable points and the final short tail."""
    require(type(interval) is int and interval in (1, 5), "Invalid checkpoint cadence")
    steps = list(range(start + 1, target + 1, interval))
    if steps and steps[-1] != target:
        steps.append(target)
    return steps


def schedule(plan, start):
    return checkpoint_steps(start, plan["target_step"], plan.get("performance_flags", {}).get("checkpoint_interval", 1))


def scan_events(path, start_cursor, target_count, base_step, expected_transfer=None, expected_restart=None,
                checkpoint_interval=1):
    scheduled = checkpoint_steps(base_step + start_cursor, base_step + target_count, checkpoint_interval)
    require(expected_transfer is None or expected_restart is None, "Conflicting dataset epoch expectations")
    result = {"verified": [], "committed": [], "first_update": None, "latest_update": None,
              "last_event": None, "last_event_at": None, "completed": False, "ready": None,
              "dataset_transfer": None, "dataset_restart": None}
    if not path.exists():
        return result
    with path.open("rb") as stream:
        while True:
            line = stream.readline(MAX_EVENT + 1)
            if not line:
                break
            require(len(line) <= MAX_EVENT, "Oversized training event")
            if not line.endswith(b"\n"):
                break  # Writer may be between append and flush; never accept a partial record.
            event = json.loads(line)
            kind = event.get("event")
            result.update(last_event=kind, last_event_at=event.get("time"))
            if kind in ("dataset_transferred", "dataset_restarted"):
                expected = expected_transfer if kind == "dataset_transferred" else expected_restart
                key = "dataset_transfer" if kind == "dataset_transferred" else "dataset_restart"
                require(expected is not None and result[key] is None
                        and result["ready"] is None and not result["verified"],
                        "Unexpected/repeated dataset epoch transition")
                require({key: event.get(key) for key in expected} == expected,
                        "Dataset epoch lineage mismatch")
                result[key] = dict(expected)
            if kind == "ready":
                require((expected_transfer is None or result["dataset_transfer"] == expected_transfer)
                        and (expected_restart is None or result["dataset_restart"] == expected_restart),
                        "Worker ready before the required dataset epoch transition")
                require(result["ready"] is None, "Worker restarted within the finite run")
                require(event.get("cursor") == start_cursor and event.get("optimizer_step") == base_step + start_cursor
                        and event.get("mode") == "train", "Worker resumed from the wrong cursor")
                result["ready"] = {key: event[key] for key in ("cursor", "optimizer_step", "mode")}
            elif kind == "step_verified":
                cursor = event.get("sample_index")
                require(type(cursor) is int and cursor == start_cursor + len(result["verified"])
                        and cursor < target_count, "Repeated, missing, or excess verified update")
                for key in ("loss", "gradient_norm_before_clip", "seconds"):
                    require(type(event.get(key)) in (float, int) and math.isfinite(event[key]),
                            "Invalid loss/norm/time metadata")
                require(event["gradient_norm_before_clip"] >= 0 and event["seconds"] >= 0
                        and event.get("full_backward") is True
                        and event.get("optimizer_update_performed") is True,
                        "Update lacks full backward/Adam evidence")
                update = {key: event.get(key) for key in ("sample_index", "loss", "gradient_norm_before_clip",
                           "seconds", "forward_seconds", "backward_seconds", "tokens", "time")}
                if "source_end" in event:
                    start, end = event.get("source_start"), event["source_end"]
                    require(type(start) is int and type(end) is int and start >= cursor
                            and 1 <= end - start <= 4 and event.get("joint_turns") == end - start,
                            "Invalid joint source interval")
                    if result["latest_update"] is not None:
                        require(result["latest_update"].get("source_end") == start,
                                "Non-contiguous joint source interval")
                    update.update(source_start=start, source_end=end, supervised_tokens=event["supervised_tokens"])
                elif result["latest_update"] and "source_end" in result["latest_update"]:
                    raise ValueError("Missing joint source interval")
                update["optimizer_step"] = base_step + cursor + 1
                result["verified"].append(cursor)
                result["first_update"] = result["first_update"] or update
                result["latest_update"] = update
            elif kind == "checkpoint_committed":
                step = event.get("optimizer_step")
                index = len(result["committed"])
                require(type(step) is int and index < len(scheduled) and step == scheduled[index],
                        "Repeated, missing, or excess commit event")
                require(step <= base_step + start_cursor + len(result["verified"]), "Commit lacks verified update")
                digest = event.get("complete_sha256")
                require(isinstance(digest, str) and HEX.fullmatch(digest), "Invalid commit digest")
                result["committed"].append({"step": step, "sha256": digest})
            elif kind == "completed":
                if checkpoint_interval != 1:
                    require(len(result["verified"]) == target_count - start_cursor
                            and len(result["committed"]) == len(scheduled), "Incomplete sparse worker history")
                require(not result["completed"], "Repeated worker completion")
                result["completed"] = True
    return result


def probe(cli):
    run = cli.run
    rank_dir = run / f"rank-{cli.rank:02d}"
    failure = rank_dir / "failure.json"
    result = {"rank": cli.rank, "host": socket.gethostname(), "observed_at": time.time(),
              "failure": None, "events": scan_events(rank_dir / "events.jsonl", cli.start_cursor,
                                                       cli.target_count, cli.base_step,
                                                       getattr(cli, "expected_transfer", None),
                                                       getattr(cli, "expected_restart", None),
                                                       getattr(cli, "checkpoint_interval", 1))}
    if failure.exists():
        value = load(failure)
        result["failure"] = {"path": str(failure), "sha256": sha(failure),
                             "error_type": value.get("error_type"),
                             "publication_status": value.get("publication_status")}
    if cli.final_step is not None:
        path = run / f"step-{cli.final_step:06d}" / f"rank-{cli.rank:05d}.pt"
        before = path.stat()
        result["payload"] = {"sha256": sha(path), "bytes": before.st_size,
                             "metadata": payload_metadata(path)}
        after = path.stat()
        require((before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns), "Owner payload changed during observation")
    return result


def rank_probe(host, rank, plan, root, timeout, final_step=None):
    arguments = ["--probe", "--run", str(root / "runs" / plan["run_id"]), "--rank", str(rank),
                 "--start-cursor", str(plan["start_cursor"]), "--target-count", str(plan["target_count"]),
                 "--base-step", str(plan["base_step"])]
    arguments += ["--checkpoint-interval", str(plan.get("performance_flags", {}).get("checkpoint_interval", 1))]
    if plan.get("expected_transfer") is not None:
        arguments += ["--expected-transfer", json.dumps(plan["expected_transfer"], separators=(",", ":"))]
    if plan.get("expected_restart") is not None:
        arguments += ["--expected-restart", json.dumps(plan["expected_restart"], separators=(",", ":"))]
    if final_step is not None:
        arguments += ["--final-step", str(final_step)]
    # Source is sent over stdin, not installed into the admitted runtime tree.
    command = "python3 - " + shlex.join(arguments)
    argv = ([sys.executable, "-", *arguments] if host == socket.gethostname() else
            ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
             "-o", "ConnectTimeout=10", host, command])
    completed = subprocess.run(argv, input=Path(__file__).read_bytes(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    require(completed.returncode == 0, f"Rank {rank} metadata probe failed (exit {completed.returncode})")
    require(len(completed.stdout) <= MAX_JSON, "Owner probe output exceeds metadata bound")
    result = json.loads(completed.stdout)
    require(result.get("rank") == rank, "Owner probe rank mismatch")
    return result


def checkpoint(path, plan, parent):
    manifest = load(path)
    step = manifest.get("progress", {}).get("optimizer_step")
    require(manifest.get("schema") == "native-pipeline-lora-complete-v1"
            and manifest.get("world_size") == 4 and type(step) is int,
            "Invalid COMPLETE schema")
    require(plan["checkpoint"]["optimizer_step"] < step <= plan["target_step"]
            and path.parent.name == f"step-{step:06d}"
            and manifest["progress"]["next_sample_index"] == step - plan["base_step"],
            "Committed step/cursor exceeds exact plan")
    selection = plan.get("selection", {})
    joint = selection.get("joint")
    if joint is not None:
        ends = joint["source_ends"]
        cursor = manifest["progress"]["next_sample_index"]
        origin = joint["source_order_sha256"]
        order = selection["sample_order_sha256"]
        require(len(ends) == selection["target_count"] == plan["target_step"] - plan["base_step"]
                and ends[-1] == joint["source_count"] and 0 < cursor <= len(ends)
                and manifest["progress"].get("joint_source_cursor") == ends[cursor - 1]
                and parent["training"]["prepared_sha256"] == selection["data_sha256"]
                and parent["training"]["precomputed_think_sha256"] == selection["precomputed_think_sha256"],
                "Joint checkpoint coverage mismatch")
        if parent["training"]["sample_order_sha256"] != order:
            require(parent["training"]["sample_order_sha256"] == origin
                    and parent["progress"]["next_sample_index"] == joint["start_cursor"]
                    and "joint_source_cursor" not in parent["progress"], "Wrong joint order transition")
            parent = dict(parent, training=dict(parent["training"], sample_order_sha256=order))
    else:
        require("joint_source_cursor" not in manifest["progress"], "Unexpected joint supervision")
    for key in ("source", "training", "global_parameter_names", "global_optimizer_groups",
                "adapter_metadata", "rank_parameter_names"):
        require(manifest.get(key) == parent[key], f"Checkpoint lineage changed: {key}")
    require(manifest["progress"]["optimizer_session_step"] == parent["progress"]["optimizer_session_step"]
            + step - plan["checkpoint"]["optimizer_step"], "Adam session age reset")
    names = manifest["global_parameter_names"]
    partitions = manifest["rank_parameter_names"]
    require(len(names) == len(set(names)) and len(partitions) == 4
            and len([name for part in partitions for name in part]) == len(names)
            and set(name for part in partitions for name in part) == set(names), "Invalid owner partition")
    receipts = manifest["shards"]
    require(len(receipts) == 4, "Missing owner receipts")
    for rank, receipt in enumerate(receipts):
        require(receipt.get("rank") == rank and receipt.get("file") == f"rank-{rank:05d}.pt"
                and type(receipt.get("bytes")) is int and receipt["bytes"] > 0
                and isinstance(receipt.get("sha256"), str) and HEX.fullmatch(receipt["sha256"]),
                "Invalid owner payload receipt")
    return manifest


PRUNE_SCHEMA = "spark-latest-only-prune-v1"


def prune_intent(path, run, plan, start_step):
    """Read compact durable authorization, never infer pruning from missing files."""
    require(plan.get("retention") == {"mode": "latest_only", "latest": 2},
            "Prune receipts require explicit latest-only policy")
    require(not path.is_symlink() and not path.parent.is_symlink(), "Unsafe prune journal")
    item = load(path)
    step = item.get("step")
    require(item.get("schema") == PRUNE_SCHEMA and item.get("run_id") == run.name
            and item.get("parent_complete_sha256") == plan["checkpoint"]["complete_sha256"]
            and type(step) is int and start_step < step <= plan["target_step"]
            and path.name == f"step-{step:06d}.json"
            and item.get("policy") == plan["retention"], "Prune intent lineage mismatch")
    require(isinstance(item.get("complete_sha256"), str) and HEX.fullmatch(item["complete_sha256"]),
            "Invalid pruned commit digest")
    shards = item.get("shards", [])
    require(len(shards) == 4 and all(s.get("rank") == rank
            and s.get("file") == f"rank-{rank:05d}.pt" and type(s.get("bytes")) is int
            and s["bytes"] > 0 and isinstance(s.get("sha256"), str) and HEX.fullmatch(s["sha256"])
            for rank, s in enumerate(shards)), "Invalid prune owner receipts")
    protected = item.get("protected", [])
    planned = schedule(plan, start_step)
    require(step in planned, "Off-cadence prune intent")
    require(len(protected) == 2 and all(type(p.get("step")) is int
            and step < p["step"] <= plan["target_step"]
            and isinstance(p.get("sha256"), str) and HEX.fullmatch(p["sha256"]) for p in protected)
            and protected[0]["step"] in planned and protected[1]["step"] in planned
            and planned.index(protected[1]["step"]) == planned.index(protected[0]["step"]) + 1,
            "Prune intent lacks two newer protected commits")
    update = item.get("update", {})
    require(update.get("optimizer_step") == step and update.get("full_backward") is True
            and update.get("optimizer_update_performed") is True
            and type(update.get("loss")) in (float, int) and math.isfinite(update["loss"]),
            "Prune intent lacks committed loss evidence")
    done = path.with_suffix(".done.json")
    if done.exists():
        require(not done.is_symlink() and load(done) == {"schema": PRUNE_SCHEMA,
                "intent_sha256": sha(path), "step": step, "completed": True},
                "Prune completion receipt changed")
        require(not (run / f"step-{step:06d}" / "COMPLETE.json").exists(),
                "Completed prune metadata reappeared")
    return item


def _retention_records(run, plan, start_step, validate, cache=None, final=False):
    """Return a contiguous commit ledger across full metadata and explicit prunes.

    An intent is durable before deletion; accepting it during the final unlink /
    done-receipt window is safe only with both newer digests in the same ledger.
    The newest two always require full metadata, never a receipt or fallback.
    """
    cache = {} if cache is None else cache
    require(not run.is_symlink() and run.resolve() == run, "Unsafe checkpoint root")
    journals = run / "retention-prunes"
    require(not journals.is_symlink(), "Unsafe prune journal root")
    paths = {int(p.parent.name[5:]): p for p in run.glob("step-*/COMPLETE.json")}
    intents = {}
    for path in sorted(journals.glob("step-*.json")):
        if path.name.endswith(".done.json"):
            require(path.with_name(path.name.replace(".done.json", ".json")).is_file(),
                    "Orphan prune completion receipt")
            continue
        item = prune_intent(path, run, plan, start_step)
        intents[item["step"]] = item
    # Include newer publications referenced by journals created after the first
    # directory snapshot, while retaining old names for unlink-race recovery.
    paths.update({int(p.parent.name[5:]): p for p in run.glob("step-*/COMPLETE.json")})
    steps = sorted(set(paths) | set(intents))
    require(steps == schedule(plan, start_step)[:len(steps)], "Durable commits have gaps or exceed plan")
    require(all(int(p.parent.name[5:]) in steps for p in cache), "Previously durable checkpoint disappeared")
    if plan.get("retention", {}).get("mode") == "latest_only":
        require(all(s in paths and s not in intents for s in steps[-2:]),
                "Protected newest checkpoint missing or marked pruned")
    digests, latest = [], None
    for step in steps:
        path = run / f"step-{step:06d}" / "COMPLETE.json"
        intent = intents.get(step)
        if intent is not None:
            digest = {"step": step, "sha256": intent["complete_sha256"]}
            require(path not in cache or cache[path][1] == digest, "Pruned immutable digest changed")
            if path.exists():
                require(not path.is_symlink() and sha(path) == digest["sha256"], "Pending prune commit changed")
        else:
            require(not path.is_symlink() and not path.parent.is_symlink(), "Unsafe checkpoint metadata")
            stat = path.stat()
            signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            saved = cache.get(path)
            require(not saved or signature == saved[0], "Immutable COMPLETE was replaced or modified")
            if not saved or final or step == steps[-1]:
                manifest = validate(path)
                digest = {"step": step, "sha256": sha(path)}
                require(not saved or saved[1] == digest, "Immutable COMPLETE digest changed")
                cache[path] = (signature, digest)
                if step == steps[-1]:
                    latest = manifest
            else:
                digest = saved[1]
        digests.append(digest)
    by_step = {d["step"]: d for d in digests}
    for item in intents.values():
        require(all(by_step.get(p["step"]) == p for p in item["protected"]),
                "Prune intent newer commit proof missing or changed")
    return digests, latest


def retention_records(run, plan, start_step, validate, cache=None, final=False):
    cache = {} if cache is None else cache
    recovered = {}
    # Each in-plan commit can vanish at most once; the newest two cannot prune.
    recovery_limit = max(0, plan["target_step"] - start_step - 2)
    while True:
        try:
            records, latest = _retention_records(run, plan, start_step, validate, cache, final)
        except FileNotFoundError as error:
            # Refresh only for this exact vanished COMPLETE with durable authority.
            # Missing owners/newest metadata and repeated identities fail closed.
            missing = Path(error.filename) if error.filename else None
            require(missing is not None and missing.name == "COMPLETE.json"
                    and missing.parent.parent == run and not missing.exists(),
                    "Missing checkpoint evidence")
            journal = run / "retention-prunes" / (missing.parent.name + ".json")
            intent = prune_intent(journal, run, plan, start_step)
            step = intent["step"]
            require(step not in recovered, "Repeated checkpoint disappearance")
            require(len(recovered) < recovery_limit, "Checkpoint prune recovery bound exceeded")
            recovered[step] = {"step": step, "sha256": intent["complete_sha256"]}
            continue
        by_step = {record["step"]: record for record in records}
        require(all(by_step.get(step) == digest for step, digest in recovered.items()),
                "Recovered prune evidence disappeared or changed")
        return records, latest


def retention_commit(run, plan, step):
    """Resolve a publication-race digest without assuming historical full metadata."""
    records, _ = retention_records(run, plan, plan["checkpoint"]["optimizer_step"],
                                   lambda path: load(path))
    found = next((record for record in records if record["step"] == step), None)
    require(found is not None, "Published commit metadata missing")
    return found


def verify_owner(result, manifest, rank):
    payload = result["payload"]
    receipt = manifest["shards"][rank]
    require(payload["sha256"] == receipt["sha256"] and payload["bytes"] == receipt["bytes"],
            f"Rank {rank} owner payload hash/size mismatch")
    meta = payload["metadata"]
    require(meta["schema"] == "native-pipeline-lora-shard-v1" and meta["rank"] == rank
            and meta["world_size"] == 4 and meta["parameter_names"] == manifest["rank_parameter_names"][rank],
            f"Rank {rank} owner metadata mismatch")
    require({key: meta["source"][key] for key in manifest["source"]} == manifest["source"], "Owner source mismatch")
    for key in ("global_parameter_names", "global_optimizer_groups", "adapter_metadata", "training"):
        value = meta[key]
        if key == "global_optimizer_groups":
            # torch saves Adam betas as tuples; the COMPLETE JSON encodes
            # those same ordered values as arrays. Compare their wire form.
            value = json.loads(json.dumps(value, allow_nan=False))
        require(value == manifest[key], f"Owner metadata changed: {key}")
    require({key: value for key, value in meta["progress"].items() if key not in AGES} ==
            {key: value for key, value in manifest["progress"].items() if key not in AGES}, "Owner progress mismatch")
    for key in AGES:
        for name in meta["parameter_names"]:
            require(meta["progress"].get(key, {}).get(name) == manifest["progress"].get(key, {}).get(name),
                    "Owner Adam parameter age mismatch")
    return {"rank": rank, "host": result["host"], "sha256": payload["sha256"], "bytes": payload["bytes"],
            "owned_parameters": len(meta["parameter_names"]), "metadata_verified": True}


def observe(cli, directory, status):
    plan_path = cli.output / "plan.json"
    require(sha(plan_path) == cli.plan_sha256, "Resume plan digest mismatch")
    plan = load(plan_path)
    require(plan.get("schema") == "spark-truncated-replay-resume-v1"
            and plan.get("original_plan_sha256") == cli.original_plan_sha256, "Original replay plan mismatch")
    require(plan["checkpoint"]["optimizer_step"] == cli.start_step and plan["target_step"] == cli.target_step
            and plan["remaining_steps"] == cli.expected_updates == cli.target_step - cli.start_step
            and plan["target_count"] - plan["start_cursor"] == cli.expected_updates
            and plan["checkpoint"]["cursor"] == plan["start_cursor"]
            and plan["base_step"] + plan["target_count"] == cli.target_step, "Exact replay cap mismatch")
    root = Path(plan["options"]["root"]).resolve()
    run = root / "runs" / plan["run_id"]
    require(run.parent == root / "runs" and run.name not in ("", ".", ".."), "Unsafe run identifier")
    hosts = plan["options"]["hosts"]
    require(len(hosts) == 4 and len(set(hosts)) == 4 and all(isinstance(h, str) and not h.startswith("-") for h in hosts),
            "Expected four distinct owner hosts")
    parent_path = Path(plan["checkpoint"]["directory"]) / "COMPLETE.json"
    require(sha(parent_path) == plan["checkpoint"]["complete_sha256"], "Resume checkpoint changed")
    parent = load(parent_path)
    require(parent["progress"]["optimizer_step"] == cli.start_step
            and parent["progress"]["next_sample_index"] == plan["start_cursor"]
            and parent["training"]["prepared_sha256"] == plan["selection"]["data_sha256"], "Parent cursor/data mismatch")
    status.update(run_id=plan["run_id"], start_step=cli.start_step, target_step=cli.target_step,
                  expected_updates=cli.expected_updates, original_plan_sha256=cli.original_plan_sha256,
                  latest_committed_step=cli.start_step, logical_cursor=plan["start_cursor"])
    started = time.monotonic()
    missing_since = None
    controller_missing_since = None
    probe_failures = 0
    commit_cache = {}
    latest = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            now = time.time()
            status.update(observed_at=now, elapsed_seconds=time.monotonic() - started, alerts=[])
            require(sha(plan_path) == cli.plan_sha256, "Resume plan changed during observation")
            phase_path = cli.output / "phase.json"
            if not phase_path.exists():
                require(time.monotonic() - started <= cli.startup_grace, "Controller never published phase ownership")
                status["state"] = "waiting_for_owner"
                atomic(directory / "status.json", status)
                time.sleep(cli.interval)
                continue
            state = load(phase_path)
            require(state.get("plan_sha256") == cli.plan_sha256 and state.get("phase") == "replay", "Phase lineage mismatch")
            require(state.get("status") not in ("failed", "stopped"), "Controller terminal failure; inspect phase.json")
            require(not (cli.output / "STOP").exists(), "Replay STOP marker present")
            attempts = state.get("attempts", [])
            require(len(attempts) <= 1 and all(a.get("run_id") == plan["run_id"] for a in attempts), "Unexpected repeated attempt")
            status.update(state="observing", phase_status=state.get("status"), owner_alive=alive(state.get("owner")),
                          phase_age_seconds=max(0, now - state.get("updated_at", phase_path.stat().st_mtime)))
            heartbeat = cli.output / "heartbeat.json"
            status["heartbeat_age_seconds"] = max(0, now - load(heartbeat)["time"]) if heartbeat.exists() else None
            if status["phase_age_seconds"] > cli.stale_seconds or (status["heartbeat_age_seconds"] is not None
                    and status["heartbeat_age_seconds"] > cli.stale_seconds):
                status["alerts"].append("stale_control_heartbeat_no_training_deadline")
            if not status["owner_alive"] and state.get("status") != "completed":
                missing_since = missing_since or time.monotonic()
                status["alerts"].append("owner_identity_dead_or_replaced")
                require(time.monotonic() - missing_since < cli.owner_grace, "Owner exited without verified completion")
            else:
                missing_since = None
            status["controller_alive"] = alive(state.get("controller"))
            if state.get("status") == "running" and not status["controller_alive"]:
                controller_missing_since = controller_missing_since or time.monotonic()
                status["alerts"].append("launcher_identity_dead_or_replaced")
                require(time.monotonic() - controller_missing_since < cli.owner_grace,
                        "Launcher exited but owner has not reconciled the finite run")
            else:
                controller_missing_since = None
            final = state.get("status") == "completed"
            digests, latest = retention_records(run, plan, cli.start_step,
                lambda path: checkpoint(path, plan, parent), commit_cache, final)
            if latest:
                status.update(latest_committed_step=latest["progress"]["optimizer_step"],
                              logical_cursor=latest["progress"]["next_sample_index"])
            status["new_committed_updates"] = len(digests)
            futures = [pool.submit(rank_probe, host, rank, plan, root,
                       cli.final_probe_timeout if final else cli.probe_timeout, cli.target_step if final else None)
                       for rank, host in enumerate(hosts)]
            try:
                results = [future.result() for future in futures]
            except (OSError, subprocess.TimeoutExpired, ValueError) as error:
                probe_failures += 1
                status["alerts"].append("owner_evidence_unavailable")
                status["consecutive_probe_failures"] = probe_failures
                atomic(directory / "status.json", status)
                require(probe_failures < cli.max_probe_failures, "Repeated owner evidence failure: " + str(error))
                time.sleep(cli.interval)
                continue
            probe_failures = 0
            status["consecutive_probe_failures"] = 0
            status["ranks"] = []
            for rank, result in enumerate(results):
                require(result["failure"] is None, f"Rank {rank} wrote durable failure.json")
                events = result["events"]
                for commit in events["committed"]:
                    offset = commit["step"] - cli.start_step - 1
                    # COMPLETE may publish during the parallel event probes. Re-read
                    # that immutable record instead of reporting a false missing commit.
                    if offset >= len(digests):
                        require(retention_commit(run, plan, commit["step"]) == commit,
                                "Published commit digest mismatch")
                    else:
                        require(commit == digests[offset], "Published commit digest mismatch")
                status["ranks"].append({"rank": rank, "verified_updates": len(events["verified"]),
                    "committed_updates": len(events["committed"]), "last_event": events["last_event"],
                    "last_event_at": events["last_event_at"], "completed": events["completed"]})
            status["first_update"] = results[0]["events"]["first_update"]
            status["latest_update"] = results[0]["events"]["latest_update"]
            if final:
                require(len(digests) == cli.expected_updates and latest is not None,
                        "Completed phase lacks all new durable updates")
                require(state.get("phase_cursor") == plan["target_count"] and state.get("optimizer_step") == cli.target_step,
                        "Completed phase has wrong final cursor")
                require(len(attempts) == 1 and attempts[0].get("controller_exit_code") == 0,
                        "Completed phase lacks successful controller exit")
                owners = []
                for rank, result in enumerate(results):
                    events = result["events"]
                    require(events["ready"] is not None and events["completed"]
                            and events["verified"] == list(range(plan["start_cursor"], plan["target_count"]))
                            and events["committed"] == digests, f"Rank {rank} lacks the complete new update sequence")
                    owners.append(verify_owner(result, latest, rank))
                parent_checkpoint = state.get("parent_checkpoint", {})
                require(parent_checkpoint.get("optimizer_step") == cli.target_step
                        and parent_checkpoint.get("complete_sha256") == digests[-1]["sha256"], "Final reconciled checkpoint mismatch")
                status.update(state="verified_completed", completed_at=time.time(), owners=owners,
                              commits=digests, all_new_updates_verified=True)
                atomic(directory / "final.json", status)
                atomic(directory / "status.json", status)
                return 0
            atomic(directory / "status.json", status)
            time.sleep(cli.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--expected-transfer", type=json.loads, help=argparse.SUPPRESS)
    parser.add_argument("--expected-restart", type=json.loads, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-interval", type=int, choices=(1, 5), default=1)
    for name in ("rank", "start-cursor", "target-count", "base-step", "final-step"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--original-plan-sha256")
    for name in ("start-step", "target-step", "expected-updates"):
        parser.add_argument("--" + name, type=int)
    for name, default in (("interval", 30), ("probe-timeout", 60), ("final-probe-timeout", 1800),
                          ("startup-grace", 300), ("stale-seconds", 180), ("owner-grace", 30),
                          ("max-probe-failures", 3)):
        parser.add_argument("--" + name, type=int, default=default)
    cli = parser.parse_args()
    if cli.probe:
        require(cli.run is not None and cli.rank in range(4)
                and all(getattr(cli, key) is not None for key in ("start_cursor", "target_count", "base_step")),
                "Probe arguments missing")
        print(json.dumps(probe(cli), allow_nan=False))
        return 0
    require(cli.output is not None and all(getattr(cli, key) is not None for key in
            ("start_step", "target_step", "expected_updates")), "Explicit finite observer bounds are required")
    require(all(isinstance(value, str) and HEX.fullmatch(value) for value in
                (cli.plan_sha256, cli.original_plan_sha256)), "Both immutable plan hashes are required")
    require(all(getattr(cli, key) > 0 for key in ("interval", "probe_timeout", "final_probe_timeout",
            "startup_grace", "stale_seconds", "owner_grace", "max_probe_failures", "expected_updates")),
            "Observer timings and update bound must be positive")
    cli.output = cli.output.resolve()
    require((cli.output / "plan.json").is_file(), "Prepare a fresh resume output first")
    directory = cli.output / "monitor"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any((directory / name).exists() for name in ("final.json", "failure.json")),
                "Observer terminal evidence exists; no automatic repeat")
        status = {"schema": "spark-replay-observer-v1", "state": "starting", "started_at": time.time(),
                  "observer": identity(os.getpid()), "plan_sha256": cli.plan_sha256}
        try:
            return observe(cli, directory, status)
        except BaseException as error:
            status.update(state="failed", failed_at=time.time(), error_type=type(error).__name__, error=str(error)[:2000])
            atomic(directory / "failure.json", status)
            atomic(directory / "status.json", status)
            print(json.dumps({"observer_failed": True, "evidence": str(directory / "failure.json"),
                              "error_type": type(error).__name__, "error": str(error)[:2000]}), file=sys.stderr, flush=True)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
