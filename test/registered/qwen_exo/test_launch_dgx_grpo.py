"""CPU-only launcher policy, transport, lifecycle and ownership tests."""
import importlib.util
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/launch_dgx_grpo.py"
    spec = importlib.util.spec_from_file_location("launch_dgx_grpo_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(extra=(), forwarded=()):
    return ["--hosts", "spark-1", "spark-2", "spark-3", "spark-4",
            "--python", "/opt/grpo/bin/python", "--source-directory", "/srv/grpo/source",
            "--output-root", "/srv/grpo/runs", "--run-id", "batch-193",
            "--master-addr", "192.168.200.11", *extra, "--",
            "--batch", "/data/batch.json", "--profile", "/data/profile",
            "--initial-adapter", "/data/current", "--reference-adapter", "/data/reference",
            "--weight-manifest", "/data/weights.json", "--weight-manifest-sha256", "a" * 64,
            *forwarded]


def plan(launcher, extra=(), forwarded=()):
    return launcher.build_plan(launcher.parser().parse_args(arguments(extra, forwarded)))


def test_default_plan_never_starts_processes_or_writes(launcher, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Plan-only path must not touch a subprocess")
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    monkeypatch.setattr(launcher.subprocess, "Popen", forbidden)
    assert launcher.main(arguments()) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["execute"] is False
    assert result["authorized"] is False
    assert len(result["workers"]) == 4
    for rank, worker in enumerate(result["workers"]):
        payload = worker["payload"]
        argv = payload["argv"]
        assert argv[:3] == ["/opt/grpo/bin/python", "-m", "torch.distributed.run"]
        assert "--nnodes=4" in argv and "--nproc-per-node=1" in argv
        assert f"--node-rank={rank}" in argv
        assert argv[argv.index("--output") + 1] == "/srv/grpo/runs/batch-193/checkpoint"
        assert payload["environment"] == {
            "PYTHONPATH": "/srv/grpo/source/python", "CUDA_VISIBLE_DEVICES": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


@pytest.mark.parametrize("flags", [("--execute",), ("--execute", "--authorize-gpu"),
                                    ("--execute", "--authorize-training")])
def test_execute_requires_both_authorizations(launcher, flags):
    with pytest.raises(ValueError, match="requires both"):
        plan(launcher, flags)


def test_execute_function_cannot_start_plan_only(launcher):
    with pytest.raises(ValueError, match="requires --execute"):
        launcher.execute(plan(launcher))


@pytest.mark.parametrize("forwarded", [
    ("--output", "/tmp/escape"), ("--output=/tmp/escape",),
    ("--mode=train",), ("--authorize-gpu",), ("--node-rank=9",),
    ("--nnodes", "8"), ("--rdzv-endpoint", "other:1234"),
    ("--local-rank", "0"), ("--max-context-tokens", "262145"),
    ("--batch", "/other/batch"), ("--offload-checkpoints=true",),
    ("--learning-rate",), ("--learning-rate", "--output=escape"),
])
def test_trainer_flag_injection_and_invalid_values_rejected(launcher, forwarded):
    with pytest.raises(ValueError):
        plan(launcher, forwarded=forwarded)


@pytest.mark.parametrize("field,value", [
    ("hosts", ["one", "one", "three", "four"]),
    ("hosts", ["-oProxyCommand=bad", "two", "three", "four"]),
    ("run_id", "../inference"), ("run_id", "a;killall python"),
    ("master_addr", "host;bad"), ("master_port", 22),
    ("python", "python3"), ("source_directory", "/srv/../other"),
    ("output_root", "/srv/runs\nother"),
])
def test_invalid_controller_arguments_rejected(launcher, field, value):
    args = launcher.parser().parse_args(arguments())
    setattr(args, field, value)
    with pytest.raises(ValueError):
        launcher.build_plan(args)


@pytest.mark.parametrize("suffix", ["", "/private/runs"])
def test_output_cannot_be_inside_source_even_through_alias(launcher, remote, tmp_path, suffix):
    args = launcher.parser().parse_args(arguments())
    args.output_root = args.source_directory + suffix
    with pytest.raises(ValueError, match="outside the source directory"):
        launcher.build_plan(args)
    canonical_source = tmp_path / "checkout"
    canonical_root = canonical_source / suffix.lstrip("/")
    remote["root_directory"] = lambda payload: canonical_root
    # Model an existing source symlink resolving to the canonical checkout.
    remote["Path"] = lambda value: canonical_source
    with pytest.raises(RuntimeError, match="outside the source directory"):
        remote["preflight"]({"source": "/aliased-checkout", "run_id": "new-run"})
    assert not canonical_source.exists()


def test_shell_quoting_roundtrips_paths_and_payload(launcher):
    args = launcher.parser().parse_args(arguments())
    args.python = "/opt/a b/'quoted'/python"
    args.source_directory = "/srv/source $(touch never); 'quoted'"
    worker = launcher.build_plan(args)["workers"][0]
    command = launcher.remote_command(worker, "run")
    assert "BatchMode=yes" in command and "StrictHostKeyChecking=yes" in command
    assert command[-2] == "spark-1"
    decoded = shlex.split(command[-1])
    assert decoded[:4] == [args.python, "-c", launcher.REMOTE, "run"]
    assert json.loads(decoded[4]) == worker["payload"]


def execution_plan(launcher):
    return plan(launcher, ["--execute", "--authorize-gpu", "--authorize-training"])


def test_aliases_must_resolve_to_four_actual_nodes(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "control", lambda *_: {"machine_id": "same-node"})
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *_args, **_kwargs: pytest.fail("must not launch"))
    result = launcher.execute(execution_plan(launcher))
    assert result["passed"] is False
    assert "four distinct machines" in result["error"]
    assert result["cleanup"] == []


@pytest.mark.parametrize("codes,passed", [([0, 0, 0, 0], True), ([0, 7, 0, 0], False)])
def test_real_execution_branch_tracks_exits_and_scoped_cleanup(launcher, monkeypatch, codes, passed):
    controls, children = [], []
    def control(worker, action):
        controls.append((worker["host"], action))
        return {"machine_id": worker["host"]} if action == "preflight" else {"status": "stopped"}
    def popen(argv, **kwargs):
        assert kwargs["stdin"] is launcher.subprocess.DEVNULL
        code = codes[len(children)]
        child = SimpleNamespace(returncode=code, poll=lambda: code)
        children.append(child)
        return child
    monkeypatch.setattr(launcher, "control", control)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.time, "sleep", lambda *_: None)
    result = launcher.execute(execution_plan(launcher))
    assert result["passed"] is passed
    assert len(children) == 4
    assert len([item for item in controls if item[1] == "stop"]) == (0 if passed else 4)


@pytest.fixture
def remote(launcher):
    namespace = {"__name__": "remote_test_only"}
    exec(compile(launcher.REMOTE, "<dgx-grpo-remote>", "exec"), namespace)
    return namespace


@pytest.mark.parametrize("current,expected_send", [("original-start", True), ("reused-pid", False), (None, False)])
def test_pidfd_cleanup_rechecks_identity_before_signalling(remote, current, expected_send):
    calls = []
    remote["os"] = SimpleNamespace(pidfd_open=lambda pid: calls.append(("open", pid)) or 123,
                                   close=lambda fd: calls.append(("close", fd)))
    remote["signal"] = SimpleNamespace(pidfd_send_signal=lambda fd, sig: calls.append(("signal", fd, sig)))
    remote["process_identity"] = lambda pid, token: current
    assert remote["signal_owned"](321, "original-start", "our-token", 15) is expected_send
    assert ("signal", 123, 15) in calls if expected_send else not any(item[0] == "signal" for item in calls)
    assert calls[-1] == ("close", 123)


def test_different_owner_is_never_signalled(remote):
    def wrong_owner(_payload):
        raise RuntimeError("Refusing control of a different run owner")
    remote["owned_directory"] = wrong_owner
    remote["stop_owned"] = lambda *_: pytest.fail("Foreign owner must never be stopped")
    with pytest.raises(RuntimeError, match="different run owner"):
        remote["control"]("stop", {"token": "ours"})


def test_absent_owner_cleanup_reports_lease_not_proven_stop(remote):
    def absent(_payload):
        raise FileNotFoundError
    remote["owned_directory"] = absent
    remote["stop_owned"] = lambda *_: pytest.fail("Absent owner cannot be signalled")
    assert remote["control"]("stop", {"lease_seconds": 180}) == {
        "status": "absent", "lease_seconds": 180}


def test_process_identity_requires_uid_token_and_start_time(remote):
    files = {"environ": b"QWEN_EXO_DGX_GRPO_OWNER=ours\0OTHER=x\0",
             "stat": "321 (python (worker)) S " + " ".join(["0"] * 18 + ["999"])}
    class FakePath:
        def __init__(self, name):
            self.name = name
        def __truediv__(self, name):
            return FakePath(name)
        def stat(self):
            return SimpleNamespace(st_uid=1000)
        def read_bytes(self):
            return files[self.name]
        def read_text(self):
            return files[self.name]
    remote["Path"] = FakePath
    remote["os"] = SimpleNamespace(getuid=lambda: 1000)
    assert remote["process_identity"](321, "ours") == "999"
    assert remote["process_identity"](321, "foreign") is None
    remote["os"] = SimpleNamespace(getuid=lambda: 1001)
    assert remote["process_identity"](321, "ours") is None


@pytest.mark.parametrize("changed", ["token", "run_id", "rank"])
def test_owner_manifest_binds_token_run_and_rank(remote, changed):
    owner = {"token": "ours", "run_id": "batch", "rank": 0}
    class Marker:
        def __truediv__(self, name):
            return self
        def lstat(self):
            return SimpleNamespace(st_mode=0o100600, st_uid=1000)
        def read_text(self):
            return json.dumps(owner)
    remote["root_directory"] = lambda payload: Marker()
    remote["private_directory"] = lambda path: None
    remote["os"] = SimpleNamespace(getuid=lambda: 1000)
    payload = dict(owner)
    assert isinstance(remote["owned_directory"](payload), Marker)
    payload[changed] = "different" if changed != "rank" else 1
    with pytest.raises(RuntimeError, match="different run owner"):
        remote["owned_directory"](payload)


@pytest.mark.parametrize("reason", ["lease", "cancel"])
def test_remote_watchdog_stops_only_run_token(remote, tmp_path, reason):
    payload = {"token": "run-token", "run_id": "batch", "rank": 0,
               "source": str(tmp_path), "environment": {}, "argv": ["unused"],
               "lease_seconds": 180}
    stopped = []
    clock = iter([0.0, 0.0, 181.0])
    child = SimpleNamespace(pid=123, returncode=None, poll=lambda: None, wait=lambda **kw: 0)
    def spawn(argv, **kwargs):
        assert kwargs["env"]["QWEN_EXO_DGX_GRPO_OWNER"] == "run-token"
        assert kwargs["stdin"] == -3
        if reason == "cancel":
            (tmp_path / "batch/rank-00/cancel").touch()
        return child
    remote["preflight"] = lambda payload: None
    remote["root_directory"] = lambda payload: tmp_path
    remote["stop_owned"] = lambda token: stopped.append(token)
    remote["process_identity"] = lambda pid, token: "start"
    remote["os"] = SimpleNamespace(environ={}, umask=lambda mask: None, fsync=lambda fd: None)
    remote["time"] = SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda seconds: None)
    remote["signal"] = SimpleNamespace(SIGTERM=15, SIGINT=2, SIGHUP=1, SIG_IGN=1,
                                       signal=lambda signum, handler: None)
    remote["subprocess"] = SimpleNamespace(Popen=spawn, DEVNULL=-3, STDOUT=-2)
    assert remote["supervise"](payload) == 1
    assert stopped == ["run-token"]
    result = json.loads((tmp_path / "batch/rank-00/supervisor-result.json").read_text())
    assert ("lease expired" if reason == "lease" else "cancelled") in result["error"]
