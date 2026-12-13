"""Plan (by default) or explicitly execute one four-host DGX GRPO batch.

Remote Python, source, inputs and output root must already exist. This launcher
never copies source, installs dependencies, or changes services. Each remote
supervisor owns a private rank directory and an expiring controller lease.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import PurePosixPath
import re
import secrets
import shlex
import signal
import subprocess
import threading
import time


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
       "-o", "ServerAliveCountMax=3", "-T"]
LEASE_SECONDS = 180
VALUE_OPTIONS = {
    "--batch", "--profile", "--initial-adapter", "--reference-adapter",
    "--resume-directory", "--weight-manifest", "--weight-manifest-sha256",
    "--max-context-tokens", "--query-chunk-size", "--head-chunk-size",
    "--clip-norm", "--beta", "--clip-epsilon", "--learning-rate", "--seed",
    "--collective-timeout-seconds",
}
BOOL_OPTIONS = {"--offload-checkpoints"}
REQUIRED_OPTIONS = {"--batch", "--profile", "--initial-adapter", "--reference-adapter",
                    "--weight-manifest", "--weight-manifest-sha256"}

# Kept inline so execution uses only the explicitly selected, already-present
# remote Python. No helper installation or remote source mutation is necessary.
REMOTE = r'''
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import time

ENV_KEY = "QWEN_EXO_DGX_GRPO_OWNER"

def private_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Run directory is not a private owned directory: " + str(path))

def root_directory(payload):
    root = Path(payload["output_root"])
    if not root.is_dir() or root.resolve() != root:
        raise RuntimeError("Output root must be an existing canonical directory")
    return root

def owned_directory(payload):
    root = root_directory(payload)
    run = root / payload["run_id"]
    private_directory(run)
    directory = run / ("rank-%02d" % payload["rank"])
    private_directory(directory)
    marker = directory / "owner.json"
    info = marker.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError("Unsafe owner marker")
    owner = json.loads(marker.read_text())
    expected = {key: payload[key] for key in ("token", "run_id", "rank")}
    if owner != expected:
        raise RuntimeError("Refusing control of a different run owner")
    return directory

def process_identity(pid, token):
    try:
        root = Path("/proc") / str(pid)
        if root.stat().st_uid != os.getuid():
            return None
        environment = (root / "environ").read_bytes().split(b"\0")
        if (ENV_KEY + "=" + token).encode() not in environment:
            return None
        fields = (root / "stat").read_text().rsplit(") ", 1)[1].split()
        if fields[0] == "Z":
            return None
        return fields[19]  # Linux stat field 22: process start time.
    except (OSError, ValueError, IndexError):
        return None

def owned_pids(token):
    return [(int(item.name), identity) for item in Path("/proc").iterdir()
            if item.name.isdigit()
            and (identity := process_identity(int(item.name), token)) is not None]

def signal_owned(pid, identity, token, signum):
    try:
        handle = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        if process_identity(pid, token) != identity:
            return False
        signal.pidfd_send_signal(handle, signum)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(handle)

def stop_owned(token):
    # No process-group, name-based, service or user-wide kill. The pidfd pins
    # each process, then its UID, random owner token and start time are checked.
    for signum, duration in ((signal.SIGTERM, 12), (signal.SIGKILL, 8)):
        deadline = time.monotonic() + duration
        while True:
            processes = owned_pids(token)
            if not processes:
                return
            for pid, identity in processes:
                signal_owned(pid, identity, token, signum)
            if time.monotonic() >= deadline:
                break
            time.sleep(0.2)
    if owned_pids(token):
        raise RuntimeError("Owned processes remain after cleanup")

def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())

def control(action, payload):
    try:
        directory = owned_directory(payload)
    except FileNotFoundError:
        if action == "stop":
            return {"status": "absent", "lease_seconds": payload["lease_seconds"]}
        raise
    if action == "heartbeat":
        (directory / "lease").write_text(str(time.monotonic()))
        return {"status": "renewed"}
    if action != "stop":
        raise ValueError("Unknown control action")
    (directory / "cancel").touch(exist_ok=True)
    stop_owned(payload["token"])
    return {"status": "stopped"}

def preflight(payload):
    root = root_directory(payload)
    run = root / payload["run_id"]
    if run.exists() or run.is_symlink():
        raise RuntimeError("Run ID already exists on this host; choose a fresh run ID")
    source = Path(payload["source"])
    if root.resolve().is_relative_to(source.resolve()):
        raise RuntimeError("Output root must be outside the source directory")
    if not (source / "scripts/qwen_exo/train_dgx_grpo.py").is_file():
        raise RuntimeError("Selected source lacks train_dgx_grpo.py")
    if not (source / "python/qwen_exo_booster").is_dir():
        raise RuntimeError("Selected source lacks native Python package")
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Linux Python with pidfd support is required")
    fd = os.pidfd_open(os.getpid())
    os.close(fd)
    return {"machine_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}

def supervise(payload):
    os.umask(0o077)
    preflight(payload)
    run = root_directory(payload) / payload["run_id"]
    run.mkdir(mode=0o700, exist_ok=False)
    directory = run / ("rank-%02d" % payload["rank"])
    directory.mkdir(mode=0o700, exist_ok=False)
    save(directory / "owner.json", {key: payload[key] for key in ("token", "run_id", "rank")})
    (directory / "lease").write_text(str(time.monotonic()))
    save(directory / "launch.json", {"argv": payload["argv"], "rank": payload["rank"],
                                    "run_id": payload["run_id"]})
    child = None
    code = 1
    error = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Remote supervisor received signal %s" % signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        environment = dict(os.environ)
        environment.update(payload["environment"])
        environment[ENV_KEY] = payload["token"]
        with (directory / "worker.log").open("xb") as stream:
            child = subprocess.Popen(payload["argv"], cwd=payload["source"], env=environment,
                                     stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            save(directory / "process.json", {"pid": child.pid,
                 "start_time": process_identity(child.pid, payload["token"])})
            lease = time.monotonic()
            while child.poll() is None:
                if (directory / "cancel").exists():
                    raise RuntimeError("Controller cancelled this run")
                try:
                    lease = float((directory / "lease").read_text())
                except (OSError, ValueError):
                    pass
                if time.monotonic() - lease > payload["lease_seconds"]:
                    raise RuntimeError("Controller lease expired")
                time.sleep(0.5)
            code = child.returncode
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)
        code = 1
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        try:
            stop_owned(payload["token"])
            if child is not None:
                child.wait(timeout=10)
        except Exception as exc:
            error = (error or "") + "; cleanup: " + str(exc)
            code = 1
        result = {"run_id": payload["run_id"], "rank": payload["rank"],
                  "exit_code": code, "error": error}
        save(directory / "supervisor-result.json", result)
        print(json.dumps(result), flush=True)
    return code if 0 <= code <= 255 else 1

if __name__ == "__main__":
    action, payload = sys.argv[1], json.loads(sys.argv[2])
    if action == "run":
        raise SystemExit(supervise(payload))
    print(json.dumps(preflight(payload) if action == "preflight" else control(action, payload)), flush=True)
'''


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("--hosts", nargs=4, required=True)
    result.add_argument("--python", required=True, help="Existing absolute remote Python executable")
    result.add_argument("--source-directory", required=True)
    result.add_argument("--output-root", required=True, help="Existing canonical remote directory")
    result.add_argument("--run-id", required=True)
    result.add_argument("--master-addr", required=True)
    result.add_argument("--master-port", type=int, default=29651)
    result.add_argument("--execute", action="store_true")
    result.add_argument("--authorize-gpu", action="store_true")
    result.add_argument("--authorize-training", action="store_true")
    result.add_argument("trainer_arguments", nargs=argparse.REMAINDER)
    return result


def forwarded_arguments(arguments):
    if not arguments or arguments[0] != "--":
        raise ValueError("Trainer arguments must follow --")
    result, seen = [], set()
    index = 1
    while index < len(arguments):
        argument = arguments[index]
        name, equal, value = argument.partition("=")
        if name not in VALUE_OPTIONS | BOOL_OPTIONS:
            raise ValueError("Unsupported or controller-owned trainer argument: " + name)
        if name in seen:
            raise ValueError("Repeated trainer argument: " + name)
        seen.add(name)
        if name in BOOL_OPTIONS:
            if equal:
                raise ValueError("Boolean argument does not take a value: " + name)
            result.append(name)
        else:
            if not equal:
                index += 1
                if index >= len(arguments):
                    raise ValueError("Missing value for " + name)
                value = arguments[index]
            if not value or value.startswith("--") or any(c in value for c in "\0\r\n"):
                raise ValueError("Invalid value for " + name)
            if name == "--max-context-tokens" and not 1 <= int(value) <= 262144:
                raise ValueError("Context limit must be between 1 and 262144")
            result.extend([name, value])
        index += 1
    if REQUIRED_OPTIONS - seen:
        raise ValueError("Missing trainer arguments: " + ", ".join(sorted(REQUIRED_OPTIONS - seen)))
    return result


def absolute_remote_path(value, name):
    path = PurePosixPath(value)
    if (not path.is_absolute() or ".." in path.parts or value.startswith("//")
            or any(c in value for c in "\0\r\n")):
        raise ValueError(name + " must be an absolute POSIX path without traversal")
    return str(path)


def build_plan(args):
    if len(args.hosts) != 4 or len(set(args.hosts)) != 4 or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host) for host in args.hosts):
        raise ValueError("Exactly four distinct safe SSH aliases are required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id):
        raise ValueError("Invalid run ID")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", args.master_addr):
        raise ValueError("Invalid master address")
    if not 1024 <= args.master_port <= 65535:
        raise ValueError("Master port must be between 1024 and 65535")
    if args.execute and not (args.authorize_gpu and args.authorize_training):
        raise ValueError("Execution requires both --authorize-gpu and --authorize-training")
    python = absolute_remote_path(args.python, "Python")
    source = absolute_remote_path(args.source_directory, "Source directory")
    root = absolute_remote_path(args.output_root, "Output root")
    if PurePosixPath(root).is_relative_to(PurePosixPath(source)):
        raise ValueError("Output root must be outside the source directory")
    forwarded = forwarded_arguments(args.trainer_arguments)
    workers = []
    token = secrets.token_hex(32)
    for rank, host in enumerate(args.hosts):
        directory = str(PurePosixPath(root) / args.run_id)
        argv = [python, "-m", "torch.distributed.run", "--nnodes=4", "--nproc-per-node=1",
                f"--node-rank={rank}", "--master-addr=" + args.master_addr,
                f"--master-port={args.master_port}", "--max-restarts=0",
                str(PurePosixPath(source) / "scripts/qwen_exo/train_dgx_grpo.py"),
                "--mode", "train", "--output", directory + "/checkpoint",
                "--authorize-gpu", "--authorize-training", *forwarded]
        payload = {"run_id": args.run_id, "rank": rank, "token": token,
                   "output_root": root, "source": source, "argv": argv,
                   "lease_seconds": LEASE_SECONDS,
                   "environment": {"PYTHONPATH": source + "/python",
                                   "CUDA_VISIBLE_DEVICES": "0",
                                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}}
        workers.append({"host": host, "python": python, "payload": payload})
    return {"schema": "native-dgx-grpo-launch-v1", "execute": args.execute,
            "authorized": args.authorize_gpu and args.authorize_training,
            "run_id": args.run_id, "workers": workers}


def remote_command(worker, action):
    command = [worker["python"], "-c", REMOTE, action,
               json.dumps(worker["payload"], separators=(",", ":"))]
    return SSH + [worker["host"], shlex.join(command)]


def control(worker, action):
    response = subprocess.run(remote_command(worker, action), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=40)
    if response.returncode:
        raise RuntimeError(worker["host"] + " " + action + " failed: " + response.stderr[-2000:])
    return json.loads(response.stdout)


def execute(plan):
    if not plan.get("execute") or not plan.get("authorized"):
        raise ValueError("Execution requires --execute and both authorization flags")
    workers = plan["workers"]
    children, cleanup, codes = [], [], {}
    previous = {}
    heartbeat_stop = threading.Event()
    heartbeat_errors = []
    heartbeat_thread = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Controller interrupted")
    def renew():
        with ThreadPoolExecutor(max_workers=4) as pool:
            while not heartbeat_stop.wait(10):
                active = [worker for worker, child in zip(workers, children) if child.poll() is None]
                futures = [pool.submit(control, worker, "heartbeat") for worker in active]
                for future in futures:
                    try:
                        future.result()
                    except Exception as exc:
                        heartbeat_errors.append(str(exc))
                        return
    try:
        # No remote mutations, imports of torch, or GPUs before four different
        # live Linux node identities have passed the read-only preflight.
        with ThreadPoolExecutor(max_workers=4) as pool:
            identities = list(pool.map(lambda worker: control(worker, "preflight"), workers))
        if len({item["machine_id"] for item in identities}) != 4:
            raise RuntimeError("SSH aliases do not resolve to four distinct machines")
        previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
        for worker in workers:
            children.append(subprocess.Popen(remote_command(worker, "run"), stdin=subprocess.DEVNULL))
        heartbeat_thread = threading.Thread(target=renew, name="dgx-grpo-lease", daemon=True)
        heartbeat_thread.start()
        while len(codes) != 4:
            if heartbeat_errors:
                raise RuntimeError("Controller lease renewal failed: " + heartbeat_errors[0])
            for rank, child in enumerate(children):
                code = child.poll()
                if code is not None:
                    codes[str(rank)] = code
                    if code:
                        raise RuntimeError("DGX GRPO rank %d exited with %d" % (rank, code))
            time.sleep(0.2)
        return {"passed": True, "run_id": plan["run_id"], "exit_codes": codes}
    except BaseException as exc:
        heartbeat_stop.set()
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        # Only hosts whose SSH launch was started are eligible for cleanup.
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [(worker, pool.submit(control, worker, "stop"))
                       for worker in workers[:len(children)]]
            for worker, future in futures:
                try:
                    cleanup.append({"host": worker["host"], **future.result()})
                except Exception as stop_error:
                    cleanup.append({"host": worker["host"], "error": str(stop_error),
                                    "lease_expiry_seconds": LEASE_SECONDS})
        for rank, child in enumerate(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
            codes[str(rank)] = child.returncode
        return {"passed": False, "run_id": plan["run_id"], "error": str(exc),
                "exit_codes": codes, "cleanup": cleanup}
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=45)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        plan = build_plan(arguments)
    except ValueError as exc:
        parser().error(str(exc))
    if not arguments.execute:
        print(json.dumps(plan, indent=2))
        return 0
    result = execute(plan)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
