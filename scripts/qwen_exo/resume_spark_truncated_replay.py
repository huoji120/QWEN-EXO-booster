"""Resume a terminal selective replay once, with its original data and Adam cursor.

Install this driver OUTSIDE root/source. Preparation verifies metadata, source
admission and all checkpoint owners, but never starts GPU workers. Execution
requires the new plan digest and --authorize-run. A failed attempt is never
relaunched: preserve all progress for explicit re-admission from the newest commit.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid


HEX = re.compile(r"[0-9a-f]{64}")
HELPER = "scripts/qwen_exo/run_spark_continuation.py"


def transition(cli):
    if not getattr(cli, "transition", None):
        return None
    import transition_spark_replay
    return transition_spark_replay.read_transition(cli)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def event(directory, name, **metadata):
    with (directory / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": name, "time": time.time(), **metadata}, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def owner_lock(directory, *, existing=False):
    # Never replace, truncate or clear the predecessor's lock or STOP evidence.
    with (directory / "owner.lock").open("r+" if existing else "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def admitted_helper(root, original):
    options = original["options"]
    bindings = original["bindings"]
    manifest = Path(options["source_manifest"])
    require(sha(manifest) == bindings["source_manifest_sha256"], "Source manifest changed")
    receipt = Path(options["admission"])
    require(sha(receipt) == bindings["admission_sha256"] == options["admission_sha256"],
            "Admission receipt changed")
    admission = load(receipt)
    require(admission.get("passed") is True and admission.get("strict_passed") is True
            and admission.get("source_manifest_sha256") == sha(manifest),
            "Strict source admission missing")
    files = load(manifest)["files"]
    require(sha(root / "source" / HELPER) == files[HELPER], "Bound helper bytes changed")
    spec = importlib.util.spec_from_file_location("admitted_replay_resume_helper", root / "source" / HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_plan(cli):
    change = transition(cli)
    predecessor = Path(change["original_directory"]) if change else cli.predecessor
    path = predecessor / "plan.json"
    require(sha(path) == cli.original_plan_sha256, "Original replay plan digest changed")
    original = load(path)
    require(original.get("schema") == "spark-truncated-only-replay-v1"
            and original.get("passes") == 1 and original.get("capacity_fallback") is False
            and original.get("window") == 262144
            and original.get("reason") == "original_64k_removed_message_indices",
            "Not the admitted one-pass selective replay")
    require(Path(original["options"]["root"]).resolve() == cli.root
            and Path(original["options"]["output"]).resolve() == predecessor,
            "Original replay root/output changed")
    return original


def verify_selection(module, cli, original, args, directory):
    catalog, bindings = module.verify_admission(args, cli.root, directory)
    require(bindings == original["bindings"], "Original numerical admission changed")
    selection = original["selection"]
    identities = original["target_identities"]
    excluded = original["excluded_target_identities"]
    ordered = catalog["ordered_target_identities"]
    require(isinstance(identities, list) and identities and len(set(identities)) == len(identities)
            and len(set(excluded)) == len(excluded) and not set(identities).intersection(excluded)
            and set(identities).union(excluded) == set(ordered)
            and identities == [item for item in ordered if item in set(identities)]
            and excluded == [item for item in ordered if item in set(excluded)],
            "Selective replay does not preserve original catalog order/partition")
    require(selection["catalog_sha256"] == bindings["data_catalog_sha256"]
            and selection["ordered_target_identities"] == identities
            and selection["target_count"] == len(identities)
            and type(selection["max_actual_tokens"]) is int
            and 2 <= selection["max_actual_tokens"] <= original["window"],
            "Original selection metadata changed")
    for key in ("data", "precomputed_think", "sample_order"):
        path = Path(selection[key]).resolve()
        origin = Path(original["options"]["output"]).resolve()
        require(path.is_relative_to(origin) and path.is_file()
                and sha(path) == selection[key + "_sha256"], "Original selection bytes changed: " + key)
    order = load(selection["sample_order"])
    require(order.get("schema") == "native-pipeline-sample-order-v1"
            and order.get("prepared_sha256") == selection["data_sha256"]
            and order.get("indices") == list(range(len(identities)))
            and len(order.get("sample_hashes", [])) == len(identities),
            "Original explicit sample order changed")
    # Do not decode prompt/Think data. Every remote owner must have the exact
    # original files; the trainer additionally validates each ordered sample hash.
    code = """import hashlib,json,pathlib,sys
out={}
for name in sys.argv[1:]:
 p=pathlib.Path(name)
 with p.open('rb') as f: out[name]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(out))
"""
    expected = {selection[key]: selection[key + "_sha256"]
                for key in ("data", "precomputed_think", "sample_order")}
    for host in args.hosts:
        require(module.remote_json(host, code, *expected) == expected,
                "Original selection missing/changed on " + host)
    return bindings


def predecessor_checkpoint(module, cli, original, args):
    if transition(cli):
        import transition_spark_replay
        return transition_spark_replay.predecessor_checkpoint(module, cli, original, args)
    state = load(cli.predecessor / "phase.json")
    require(state.get("status") in ("failed", "stopped") and state.get("phase") == "replay"
            and state.get("plan_sha256") == cli.original_plan_sha256
            and Path(state["root"]).resolve() == cli.root
            and state["hosts"] == args.hosts, "Predecessor is not this terminal replay")
    require((cli.predecessor / "STOP").is_file(), "Paused predecessor STOP evidence missing")
    processes = [state.get(key) for key in ("owner", "controller", "watchdog")]
    for attempt in state.get("attempts", []):
        processes += [attempt.get("controller"), *attempt.get("local_child_identities", [])]
    require(all(not module.alive(item) for item in processes), "Predecessor process still alive")
    require(len(state.get("attempts", [])) == 1, "Ambiguous predecessor attempts")
    attempt = state["attempts"][0]
    require(attempt["run_id"] == original["run_id"] and attempt["selection"] == original["selection"]
            and attempt["start_cursor"] == 0 and attempt["window"] == original["window"]
            and attempt["hosts"] == args.hosts, "Predecessor attempt identity changed")
    shutdown = module.require_stopped(state)
    checkpoint, _ = module.collect_latest(args, cli.root, attempt)
    require(checkpoint is not None and Path(checkpoint["directory"]).resolve() == cli.checkpoint_directory
            and checkpoint["complete_sha256"] == cli.checkpoint_sha256,
            "Explicit checkpoint is not the newest verified durable COMPLETE")
    count, cursor = original["selection"]["target_count"], checkpoint["cursor"]
    require(type(cursor) is int and 0 < cursor < count
            and cli.target_step == attempt["base_step"] + count
            and 0 < cli.target_step - checkpoint["optimizer_step"] == count - cursor,
            "No nonempty bounded original remainder, or target step changed")
    manifest = load(cli.checkpoint_directory / "COMPLETE.json")
    training = manifest["training"]
    require(training["prepared_sha256"] == original["selection"]["data_sha256"]
            and training["precomputed_think_sha256"] == original["selection"]["precomputed_think_sha256"]
            and training["sample_order_sha256"] == original["selection"]["sample_order_sha256"]
            and training.get("precomputed_think_manifest_sha256") is None
            and manifest["progress"]["accepted_example_indices"] == list(range(cursor)),
            "Checkpoint same-data/order/accepted cursor contract changed")
    return checkpoint, attempt["base_step"], shutdown


def prepare(cli):
    original = original_plan(cli)
    module = admitted_helper(cli.root, original)
    with owner_lock(cli.predecessor, existing=True):
        cli.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        with owner_lock(cli.output):
            try:
                for name in ("admitted-catalog.json", "admitted-continuation-proof.json"):
                    with (cli.output / name).open("xb") as stream:
                        origin = Path(original["options"]["output"])
                        stream.write((origin / name).read_bytes())
                        stream.flush()
                        os.fsync(stream.fileno())
                    (cli.output / name).chmod(0o400)
                args = argparse.Namespace(**original["options"])
                args.output = str(cli.output)
                args.catalog = str(cli.output / "admitted-catalog.json")
                bindings = verify_selection(module, cli, original, args, cli.output)
                checkpoint, base_step, shutdown = predecessor_checkpoint(module, cli, original, args)
                plan = {"schema": "spark-truncated-replay-resume-v1", "root": str(cli.root),
                        "predecessor": str(cli.predecessor), "output": str(cli.output),
                        "original_plan_sha256": cli.original_plan_sha256,
                        "runner_sha256": sha(__file__), "checkpoint": checkpoint,
                        "start_cursor": checkpoint["cursor"], "base_step": base_step,
                        "target_count": original["selection"]["target_count"],
                        "target_step": cli.target_step,
                        "remaining_steps": cli.target_step - checkpoint["optimizer_step"],
                        "selection": original["selection"], "bindings": bindings,
                        "options": vars(args), "window": original["window"],
                        "run_id": "trunc64-resume-" + uuid.uuid4().hex[:10],
                        "capacity_fallback": False, "dataset_transfer": False,
                        "predecessor_shutdown_receipts": shutdown}
                if transition(cli):
                    import transition_spark_replay
                    plan["transition"] = transition_spark_replay.admit(cli, original, checkpoint, module)
                    plan["transition_helper_sha256"] = sha(transition_spark_replay.__file__)
                module.atomic(cli.output / "plan.json", plan)
                digest = sha(cli.output / "plan.json")
                module.atomic(cli.output / "phase.json", {"status": "prepared", "phase": "replay",
                    "root": str(cli.root), "hosts": args.hosts, "owner": None, "controller": None,
                    "attempts": [], "plan_sha256": digest, "phase_cursor": checkpoint["cursor"],
                    "optimizer_step": checkpoint["optimizer_step"], "parent_checkpoint": checkpoint})
                event(cli.output, "prepared", plan_sha256=digest, checkpoint=checkpoint,
                      remaining_steps=plan["remaining_steps"], target_step=cli.target_step,
                      training_started=False)
                return {"prepared": True, "plan_sha256": digest, "run_id": plan["run_id"],
                        "remaining_steps": plan["remaining_steps"], "training_started": False}
            except BaseException as error:
                event(cli.output, "prepare_failed", error_type=type(error).__name__, error=str(error))
                raise


def same_data_command(module, plan):
    original_command = module.trainer_command

    def command(args, root, attempt, parent):
        require(parent == plan["checkpoint"] and attempt["selection"] == plan["selection"],
                "Resume parent/selection changed before launch")
        argv = original_command(args, root, attempt, parent)
        require(argv.count("--transfer-dataset") == 1 and argv.count("--steps") == 1,
                "Admitted launch helper contract changed")
        argv.remove("--transfer-dataset")
        argv[argv.index("--steps") + 1] = str(plan["remaining_steps"])
        return argv

    # Adapter local to this imported module instance, never an admitted-file edit.
    # Same-data trainer restores next_sample_index and Adam/RNG from COMPLETE.
    module.trainer_command = command


def reconcile(module, args, cli, state, attempt, plan):
    checkpoint, summary = module.collect_latest(args, cli.root, attempt)
    state["progress_summary"] = summary
    if checkpoint:
        require(plan["start_cursor"] < checkpoint["cursor"] <= plan["target_count"],
                "New run published a non-advancing cursor")
        state.update(parent_checkpoint=checkpoint, optimizer_step=checkpoint["optimizer_step"],
                     phase_cursor=checkpoint["cursor"])
    # No new COMPLETE means retain the original committed parent, never cursor0.
    consumed = state["phase_cursor"] - plan["start_cursor"]
    attempt.update(reconciled=True, consumed=consumed, checkpoint=checkpoint, finished_at=time.time())
    module.atomic(cli.output / "phase.json", state)
    event(cli.output, "reconciled", checkpoint=state["parent_checkpoint"], consumed=consumed)
    return consumed


def run(cli):
    require(sha(cli.output / "plan.json") == cli.plan_sha256, "Resume plan digest changed")
    plan = load(cli.output / "plan.json")
    require(plan.get("schema") == "spark-truncated-replay-resume-v1"
            and plan["runner_sha256"] == sha(__file__)
            and plan["original_plan_sha256"] == cli.original_plan_sha256
            and plan["root"] == str(cli.root) and plan["predecessor"] == str(cli.predecessor)
            and plan["output"] == str(cli.output) and plan["target_step"] == cli.target_step
            and plan["checkpoint"]["directory"] == str(cli.checkpoint_directory)
            and plan["checkpoint"]["complete_sha256"] == cli.checkpoint_sha256,
            "Resume plan/driver/CLI identity changed")
    if plan.get("transition") is not None or transition(cli):
        import transition_spark_replay
        require(plan.get("transition_helper_sha256") == sha(transition_spark_replay.__file__),
                "Transition helper changed after preparation")
        require(plan.get("transition") == transition(cli), "Transition config changed")
    original = original_plan(cli)
    module = admitted_helper(cli.root, original)
    args = argparse.Namespace(**plan["options"])
    with owner_lock(cli.predecessor, existing=True), owner_lock(cli.output):
        state = load(cli.output / "phase.json")
        require(state.get("status") == "prepared" and state.get("plan_sha256") == cli.plan_sha256
                and not state.get("attempts") and not module.alive(state.get("owner")),
                "Output already claimed/launched/terminal; refusing duplicate updates")
        state.update(status="validating", owner=module.identity(os.getpid()))
        require(state["owner"] is not None, "Cannot establish durable owner identity")
        module.atomic(cli.output / "phase.json", state)
        event(cli.output, "owner_claimed", owner=state["owner"], plan_sha256=cli.plan_sha256)
        watcher = None
        attempt = None

        def stop(_signum, _frame):
            (cli.output / "STOP").touch(exist_ok=True)

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        try:
            require(not (cli.output / "STOP").exists() and not (cli.output / "NO_REPLAY").exists(),
                    "Resume output explicitly stopped/suppressed")
            require(verify_selection(module, cli, original, args, cli.output) == plan["bindings"],
                    "Admission changed after preparation")
            checkpoint, base_step, shutdown = predecessor_checkpoint(module, cli, original, args)
            require(checkpoint == plan["checkpoint"] and base_step == plan["base_step"],
                    "Predecessor checkpoint changed after preparation")
            if plan.get("transition"):
                import transition_spark_replay
                require(transition_spark_replay.admit(cli, original, checkpoint, module) == plan["transition"],
                        "Transition admission changed before launch")
            attempt = {"run_id": plan["run_id"], "phase": "replay", "start_cursor": 0,
                       "base_step": base_step, "resume_cursor": checkpoint["cursor"],
                       "resume_step": checkpoint["optimizer_step"], "window": plan["window"],
                       "hosts": args.hosts, "selection": plan["selection"], "started_at": time.time()}
            require(not (cli.root / "runs" / attempt["run_id"]).exists(), "Run ID already exists")
            # A different output directory must not replay this same predecessor
            # again after our owner lock is released. Never remove this claim,
            # including when launch fails before the first committed update.
            claims = cli.root / "replay-resume-claims"
            claims.mkdir(mode=0o700, exist_ok=True)
            claim_key = (plan["transition"]["predecessor_plan_sha256"]
                         if plan.get("transition") else cli.original_plan_sha256)
            claim = claims / (claim_key + ".json")
            with claim.open("x", encoding="utf-8") as stream:
                json.dump({"output": str(cli.output), "plan_sha256": cli.plan_sha256,
                           "run_id": plan["run_id"], "checkpoint": checkpoint,
                           "owner": state["owner"], "time": time.time()}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            for directory in (claims, cli.root):
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            state["predecessor_claim"] = str(claim)
            state.update(attempts=[attempt], predecessor_shutdown_receipts=shutdown)
            module.atomic(cli.output / "phase.json", state)
            same_data_command(module, plan)
            if plan.get("transition"):
                transition_spark_replay.configure_command(module, plan)
            watcher = subprocess.Popen([sys.executable, str(cli.root / "source" / HELPER),
                "--watchdog", str(cli.output), "--owner-json", json.dumps(state["owner"])],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)
            state["watchdog"] = module.identity(watcher.pid)
            require(state["watchdog"] is not None, "Watchdog exited before ownership handoff")
            module.atomic(cli.output / "phase.json", state)
            event(cli.output, "launch_requested", run_id=attempt["run_id"],
                  start_cursor=plan["start_cursor"], steps=plan["remaining_steps"], dataset_transfer=False)
            module.supervise(args, cli.root, cli.output, state, attempt)
            state["shutdown_receipts"] = module.require_stopped(state)
            consumed = reconcile(module, args, cli, state, attempt, plan)
            require(attempt.get("controller_exit_code") == 0 and consumed == plan["remaining_steps"]
                    and state["phase_cursor"] == plan["target_count"]
                    and state["optimizer_step"] == plan["target_step"],
                    "Replay incomplete; durable progress preserved without automatic retry")
            state.update(status="completed", completed_at=time.time())
            module.atomic(cli.output / "phase.json", state)
            event(cli.output, "completed", checkpoint=state["parent_checkpoint"], consumed=consumed)
            return 0
        except BaseException as error:
            state.update(status="failed", error_type=type(error).__name__, error=str(error),
                         termination_requested=state.get("controller"))
            module.atomic(cli.output / "phase.json", state)
            event(cli.output, "failed", error_type=type(error).__name__, error=str(error))
            module.terminate(state.get("controller"))
            if attempt is not None:
                try:
                    controller = state.get("controller")
                    deadline = time.monotonic() + 180
                    while module.alive(controller) and time.monotonic() < deadline:
                        try:
                            os.waitpid(controller["pid"], os.WNOHANG)
                        except ChildProcessError:
                            pass
                        if module.alive(controller):
                            time.sleep(1)
                    require(not module.alive(controller),
                            "Controller still active; watchdog owns cleanup, reconciliation deferred")
                    # Stop publication before collecting; never select an older
                    # checkpoint if the newest COMPLETE/owner shard is corrupt.
                    state["shutdown_receipts"] = module.require_stopped(state)
                    reconcile(module, args, cli, state, attempt, plan)
                except BaseException as cleanup_error:
                    state["reconciliation_error"] = {"type": type(cleanup_error).__name__,
                                                     "error": str(cleanup_error)}
                    module.atomic(cli.output / "phase.json", state)
                    event(cli.output, "reconciliation_failed", **state["reconciliation_error"])
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "predecessor", "output", "checkpoint-directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("original-plan-sha256", "checkpoint-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--target-step", type=int, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--authorize-run", action="store_true")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--transition", type=Path, help="Explicit checkpoint-bound source decision JSON")
    parser.add_argument("--transition-sha256")
    parser.add_argument("--detach", action="store_true")
    cli = parser.parse_args()
    for name in ("root", "predecessor", "output", "checkpoint_directory"):
        setattr(cli, name, getattr(cli, name).resolve())
    for digest in (cli.original_plan_sha256, cli.checkpoint_sha256):
        require(HEX.fullmatch(digest), "Explicit lowercase SHA256 required")
    require(cli.root.is_dir() and cli.predecessor.is_relative_to(cli.root)
            and cli.predecessor != cli.root and cli.output.is_relative_to(cli.root)
            and cli.output != cli.root and cli.output != cli.root / "runs"
            and not cli.output.is_relative_to(cli.root / "runs")
            and not cli.output.is_relative_to(cli.root / "source")
            and not cli.predecessor.is_relative_to(cli.root / "source")
            and not cli.output.is_relative_to(cli.predecessor)
            and not cli.predecessor.is_relative_to(cli.output)
            and cli.checkpoint_directory.is_relative_to(cli.root / "runs")
            and not Path(__file__).resolve().is_relative_to(cli.root / "source"),
            "Driver/output must be outside immutable sources and distinct from predecessor/runs")
    require(bool(cli.transition) == bool(cli.transition_sha256), "Transition path/hash must be paired")
    if cli.transition:
        cli.transition = cli.transition.resolve()
        require(HEX.fullmatch(cli.transition_sha256), "Explicit transition SHA256 required")
    if cli.prepare_only:
        require(not cli.detach and cli.plan_sha256 is None, "Preparation cannot detach or execute a plan")
        print(json.dumps(prepare(cli)), flush=True)
        return 0
    require(cli.plan_sha256 is not None and HEX.fullmatch(cli.plan_sha256),
            "Execution requires explicit prepared plan SHA256")
    if cli.detach:
        # Both detached contenders still acquire the same owner lock; only the
        # first can change prepared -> validating, even after an immediate failure.
        with (cli.output / ("controller-" + uuid.uuid4().hex + ".log")).open("xb") as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                *[argument for argument in sys.argv[1:] if argument != "--detach"]],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"launched": True, "pid": child.pid, "training_started": False}), flush=True)
        return 0
    return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
