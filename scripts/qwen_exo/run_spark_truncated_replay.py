"""Queue one full-history replay of targets truncated by the original 64K export.

The active continuation is not restarted. Its NO_REPLAY marker suppresses the
old full-corpus replay; this controller waits for its successful remaining phase
and then reuses the admitted selection, launcher and checkpoint machinery.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def helper(root):
    spec = importlib.util.spec_from_file_location(
        "admitted_spark_continuation", root / "source/scripts/qwen_exo/run_spark_continuation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(cli, parent, directory):
    argv = parent["attempts"][-1]["launch"]["trainer_arguments"]
    def value(flag):
        return argv[argv.index(flag) + 1]
    result = argparse.Namespace(root=str(cli.root), output=str(directory),
        catalog=str(directory / "admitted-catalog.json"), admission=str(cli.admission),
        admission_sha256=cli.admission_sha256, source_manifest=str(cli.source_manifest),
        hosts=list(parent["hosts"]), master_addr=parent["attempts"][-1]["launch"]["master_addr"],
        master_port=cli.master_port, offload_checkpoints="--offload-checkpoints" in argv)
    for key in ("profile", "initial-adapter", "training-state", "adapter-sha256",
                "state-sha256", "weight-manifest", "weight-manifest-sha256"):
        setattr(result, key.replace("-", "_"), value("--" + key))
    for key in ("query-chunk-size", "checkpoint-group-size", "head-chunk-size",
                "transfer-chunk-mib", "collective-timeout-seconds"):
        setattr(result, key.replace("-", "_"), int(value("--" + key)))
    result.gpu_memory_fraction = float(value("--gpu-memory-fraction"))
    return result


def mapped(root, path):
    path = Path(path)
    return root / path.relative_to("/training") if path.is_relative_to("/training") else path


def truncated_targets(catalog, root):
    old, full = catalog["windows"]["65536"], catalog["windows"]["262144"]
    selected, all_old, all_full, full_removed = set(), set(), set(), set()
    for definition, historical in ((old, True), (full, False)):
        path = mapped(root, definition["data"])
        require(sha(path) == definition["data_sha256"], "Prepared data digest changed")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                provenance = row["provenance"]
                identity = f"{provenance['source_line']}:{provenance['teacher_target_original_index']}"
                seen = all_old if historical else all_full
                require(identity not in seen, "Duplicate target identity")
                seen.add(identity)
                if provenance.get("removed_message_indices"):
                    (selected if historical else full_removed).add(identity)
    order = catalog["ordered_target_identities"]
    require(len(order) == len(set(order)) and set(order) == all_old == all_full,
            "Original and full-history target sets differ")
    require(selected and not selected.intersection(full_removed),
            "Requested replay has no targets or still contains truncated history")
    return [identity for identity in order if identity in selected], [
        identity for identity in order if identity not in selected]


def prepare(cli):
    parent = load(cli.parent / "phase.json")
    require(parent["phase"] == "remaining" and parent["status"] in ("running", "completed"),
            "Parent must be in its original remaining phase")
    require((cli.parent / "NO_REPLAY").exists(), "Suppress old full replay before preparing replacement")
    require(not (cli.parent / "STOP").exists(), "Parent was stopped")
    cli.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("admitted-catalog.json", "admitted-continuation-proof.json"):
        with (cli.output / name).open("xb") as stream:
            stream.write((cli.parent / name).read_bytes())
        (cli.output / name).chmod(0o400)
    module = helper(cli.root)
    args = options(cli, parent, cli.output)
    catalog, bindings = module.verify_admission(args, cli.root, cli.output)
    require(bindings == parent["bindings"], "Replay and active training admission differ")
    identities, excluded = truncated_targets(catalog, cli.root)
    run_id = "trunc64-" + uuid.uuid4().hex[:10]
    attempt = {"run_id": run_id, "window": 262144,
               "catalog_sha256": bindings["data_catalog_sha256"]}
    selection = module.prepare_selection(args, cli.root, cli.output, attempt, identities)
    require(selection["target_count"] == len(identities), "Selection count mismatch")
    plan = {"schema": "spark-truncated-only-replay-v1", "parent": str(cli.parent),
            "parent_bindings": parent["bindings"], "bindings": bindings,
            "runner_sha256": sha(__file__), "options": vars(args), "run_id": run_id,
            "target_identities": identities, "excluded_target_identities": excluded,
            "selection": selection, "window": 262144, "passes": 1,
            "capacity_fallback": False, "reason": "original_64k_removed_message_indices"}
    module.atomic(cli.output / "plan.json", plan)
    return {"prepared": True, "selected": len(identities), "excluded": len(excluded),
            "max_tokens": selection["max_actual_tokens"], "plan_sha256": sha(cli.output / "plan.json")}


def run(cli):
    require(sha(cli.output / "plan.json") == cli.plan_sha256, "Replay plan digest changed")
    plan = load(cli.output / "plan.json")
    require(plan["runner_sha256"] == sha(__file__), "Replay controller changed")
    module = helper(cli.root)
    args = argparse.Namespace(**plan["options"])
    with (cli.output / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = cli.output / "phase.json"
        if path.exists():
            state = load(path)
            require(state.get("plan_sha256") == cli.plan_sha256, "Persisted replay plan changed")
            if state["status"] == "completed":
                return 0
            require(state["status"] == "waiting" and not module.alive(state.get("owner")),
                    "Replay already launched or terminal; refusing duplicate updates")
        else:
            state = {"status": "waiting", "phase": "replay", "phase_cursor": 0,
                     "root": str(cli.root), "hosts": args.hosts, "attempts": [],
                     "controller": None, "parent_checkpoint": None, "plan_sha256": cli.plan_sha256}
        state["owner"] = module.identity(os.getpid())
        module.atomic(path, state)
        def stop(_signum, _frame):
            (cli.output / "STOP").touch(exist_ok=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        try:
            while True:
                if (cli.output / "STOP").exists() or (cli.output / "NO_REPLAY").exists():
                    state["status"] = "stopped"
                    module.atomic(path, state)
                    return 1
                parent = load(cli.parent / "phase.json")
                require(parent["bindings"] == plan["parent_bindings"], "Parent admission changed")
                require((cli.parent / "NO_REPLAY").exists(), "Old full replay no longer suppressed")
                require(not (cli.parent / "STOP").exists(), "Parent explicitly stopped")
                require(parent["phase"] == "remaining", "Parent entered unexpected full replay")
                require(parent["status"] not in ("failed", "stopped"), "Parent did not complete successfully")
                if parent["status"] == "completed":
                    require(parent["phase_cursor"] == 188 and parent.get("replay_suppressed"),
                            "Parent completion/cursor is not verified")
                    break
                require(module.alive(parent.get("owner")), "Parent owner exited before completion")
                state.update(updated_at=time.time(), parent_observed_progress=parent.get("observed_progress"))
                module.atomic(path, state)
                time.sleep(5)
            module.require_stopped(parent)
            _, bindings = module.verify_admission(args, cli.root, cli.output)
            require(bindings == plan["bindings"], "Replay admission changed before launch")
            for key in ("data", "precomputed_think", "sample_order"):
                require(sha(plan["selection"][key]) == plan["selection"][key + "_sha256"],
                        "Prepared replay selection changed")
            checkpoint, _ = module.collect_latest(args, cli.root, parent["attempts"][-1])
            require(checkpoint == parent["parent_checkpoint"], "Parent latest checkpoint changed")
            state.update(parent_checkpoint=checkpoint, optimizer_step=checkpoint["optimizer_step"])
            attempt = {"run_id": plan["run_id"], "phase": "replay", "start_cursor": 0,
                       "base_step": checkpoint["optimizer_step"], "window": 262144,
                       "hosts": args.hosts, "selection": plan["selection"], "started_at": time.time()}
            state["attempts"] = [attempt]
            module.atomic(path, state)
            watcher = subprocess.Popen([sys.executable, str(cli.root / "source/scripts/qwen_exo/run_spark_continuation.py"),
                "--watchdog", str(cli.output), "--owner-json", json.dumps(state["owner"])],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)
            state["watchdog"] = module.identity(watcher.pid)
            module.atomic(path, state)
            module.supervise(args, cli.root, cli.output, state, attempt)
            state["shutdown_receipts"] = module.require_stopped(state)
            _, consumed = module._reconcile_checkpoint(args, cli.root, state, attempt)
            module.atomic(path, state)
            require(attempt.get("controller_exit_code") == 0 and consumed == len(plan["target_identities"]),
                    "Selective replay stopped early; committed progress preserved, no automatic repeat")
            state.update(status="completed", completed_at=time.time())
            module.atomic(path, state)
            return 0
        except BaseException as error:
            state.update(status="failed", error_type=type(error).__name__, error=str(error))
            module.atomic(path, state)
            module.terminate(state.get("controller"))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "output", "source-manifest", "admission"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--admission-sha256", required=True)
    parser.add_argument("--master-port", type=int, default=29679)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--detach", action="store_true")
    cli = parser.parse_args()
    cli.root, cli.parent, cli.output = (p.resolve() for p in (cli.root, cli.parent, cli.output))
    require(cli.parent.is_relative_to(cli.root) and cli.output.is_relative_to(cli.root)
            and cli.output not in (cli.root, cli.root / "runs", cli.parent)
            and not cli.output.is_relative_to(cli.root / "source"),
            "Replay directories must be distinct private training-root directories")
    if cli.prepare_only:
        print(json.dumps(prepare(cli)), flush=True)
        return 0
    require(bool(cli.plan_sha256), "Explicit replay plan digest required")
    if cli.detach:
        with (cli.output / ("controller-" + uuid.uuid4().hex + ".log")).open("xb") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                *[arg for arg in sys.argv[1:] if arg != "--detach"]],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"launched": True, "pid": child.pid, "training_started": False}), flush=True)
        return 0
    return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
