"""Guarded production cutover is pending evidence, never strict numerical PASS."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def controller(monkeypatch):
    if sys.platform == "win32":
        pytest.skip("The server-owned replay controller requires POSIX")
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("guarded_transition", directory / "transition_spark_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def guarded(tmp_path):
    checkpoint = {"directory": str(tmp_path / "step-007404"), "complete_sha256": "a" * 64,
                  "optimizer_step": 7404, "cursor": 33}
    witness = {"schema": "native-pipeline-first-update-witness-v1",
               "parent_complete_sha256": "a" * 64, "start_optimizer_step": 7404,
               "start_sample_index": 33, "baseline_complete_sha256": "b" * 64,
               "sample_order_sha256": "c" * 64}
    bound = artifact(tmp_path / "witness.json", witness)
    rejected = artifact(tmp_path / "rejected.json", {"strict_passed": False})
    flags = ["--training-qsa-cache-mib", "192", "--training-qsa-reuse-kv",
             "--training-first-update-witness", "/training/witness.json",
             "--training-first-update-witness-sha256", bound["sha256"]]
    change = {"trainer_arguments": flags, "rejected_admission": rejected["path"],
              "rejected_admission_sha256": rejected["sha256"]}
    receipt = {"schema": "spark-replay-guarded-backward-admission-v1", "status": "guard_pending",
               "decision": "guarded_backward", "rejected_admission": rejected,
               "witness": {"path": flags[4], "sha256": flags[6],
                           **{k: v for k, v in witness.items() if k not in ("schema", "sample_order_sha256")}},
               "components": {name: artifact(tmp_path / (name + ".json"), {"exact": True})
                              for name in ("reference_forward", "compressed_replay",
                                           "repeated_kv_backward", "paired_ordered_backward")}}
    original = {"selection": {"sample_order_sha256": "c" * 64},
                "options": {"hosts": ["host0", "host1", "host2", "host3"]}}
    module = SimpleNamespace(remote_json=lambda *_: bound["sha256"])
    return SimpleNamespace(root=tmp_path), original, checkpoint, change, receipt, module


def test_pending_guard_admits_only_its_bound_witness(controller, guarded):
    assert controller.guarded_admission(*guarded) is None


@pytest.mark.parametrize("mutation", ["extra_flag", "cache_size", "pass_claim", "parent", "component", "remote"])
def test_guard_rejects_unbound_or_strict_claims(controller, guarded, mutation):
    cli, original, checkpoint, change, receipt, module = guarded
    if mutation == "extra_flag":
        change["trainer_arguments"].extend(["--training-qsa-topk", "optimized"])
    elif mutation == "cache_size":
        change["trainer_arguments"][1] = "256"
    elif mutation == "pass_claim":
        receipt["strict_passed"] = True
    elif mutation == "parent":
        checkpoint["complete_sha256"] = "d" * 64
    elif mutation == "component":
        receipt["components"].pop("reference_forward")
    else:
        module.remote_json = lambda *_: "d" * 64
    with pytest.raises(ValueError):
        controller.guarded_admission(*guarded)


@pytest.fixture
def fallback(tmp_path, monkeypatch, controller):
    checkpoint = {"directory": str(tmp_path / "step-007404"), "complete_sha256": "a" * 64,
                  "optimizer_step": 7404, "cursor": 33}
    cli = SimpleNamespace(root=tmp_path, predecessor=tmp_path / "guarded", output=tmp_path / "original")
    previous = {"checkpoint": checkpoint, "run_id": "guarded-run", "base_step": 7371,
                "selection": {}, "options": {"hosts": ["h0", "h1", "h2", "h3"]},
                "transition": {"decision": "guarded_backward", "trainer_arguments": ["f" * 64]}}
    state = {"status": "failed", "parent_checkpoint": checkpoint, "phase_cursor": 33,
             "optimizer_step": 7404, "error_type": "RuntimeError", "error": "startup failure",
             "attempts": [{"run_id": "guarded-run", "reconciled": True,
                           "consumed": 0, "checkpoint": None}]}
    phase = artifact(cli.predecessor / "phase.json", state)
    rejection = artifact(tmp_path / "first-update-guard.json", {
        "schema": "native-pipeline-first-update-guard-v1", "status": "rejected",
        "failure_code": "FIRST_UPDATE_WITNESS_REJECTED", "parent_complete_sha256": "a" * 64,
        "witness_sha256": "f" * 64})
    receipt = {"schema": "spark-replay-guarded-fallback-v1", "authorized": True,
               "predecessor_plan_sha256": "e" * 64, "phase_sha256": phase["sha256"],
               "checkpoint": checkpoint, "run_id": "guarded-run",
               "failure_code": "FIRST_UPDATE_WITNESS_REJECTED", "evidence": [rejection]}
    auth = artifact(tmp_path / "authorization.json", receipt)
    change = {"predecessor_plan_sha256": "e" * 64, "fallback_authorization": auth["path"],
              "fallback_authorization_sha256": auth["sha256"]}
    module = SimpleNamespace(require_stopped=lambda _: [{"confirmed": True, "status": "stopped"}] * 4,
                             collect_latest=lambda *_: (None, {}), remote_json=lambda *_: [],
                             atomic=lambda path, value: artifact(path, value))
    monkeypatch.setattr(controller, "verify_owners", lambda *_: None)
    return cli, previous, checkpoint, change, module, state, receipt


def test_rejected_first_update_can_restore_original(controller, fallback):
    controller.guarded_fallback(*fallback[:5])
    result = json.loads((fallback[0].output / "guarded-backward-fallback.json").read_text())
    assert result["committed_updates"] == 0
    assert result["automatic_retry"] is True


@pytest.mark.parametrize("failure", ["committed", "remote_complete", "not_stopped", "unreconciled", "wrong_reason"])
def test_fallback_never_rolls_back_published_or_unsafe_state(controller, fallback, failure):
    cli, previous, checkpoint, change, module, state, receipt = fallback
    if failure == "committed":
        module.collect_latest = lambda *_: ({**checkpoint, "optimizer_step": 7405}, {})
    elif failure == "remote_complete":
        module.remote_json = lambda *_: ["step-007405/COMPLETE.json"]
    elif failure == "not_stopped":
        module.require_stopped = lambda _: [{"status": "stopped", "confirmed": True}] * 3
    elif failure == "unreconciled":
        state["attempts"][0]["reconciled"] = False
        phase = artifact(cli.predecessor / "phase.json", state)
        receipt["phase_sha256"] = phase["sha256"]
    else:
        receipt["failure_code"] = "ARBITRARY_RUNTIME_FAILURE"
    auth = artifact(Path(change["fallback_authorization"]), receipt)
    change["fallback_authorization_sha256"] = auth["sha256"]
    with pytest.raises(ValueError):
        controller.guarded_fallback(*fallback[:5])


def test_safe_startup_requires_exact_parent_authorization(controller, fallback):
    cli, previous, checkpoint, change, module, state, receipt = fallback
    state["attempts"] = []
    receipt.update(failure_code="SAFE_STARTUP_ERROR", error_type=state["error_type"], error=state["error"])
    receipt["phase_sha256"] = artifact(cli.predecessor / "phase.json", state)["sha256"]
    change["fallback_authorization_sha256"] = artifact(Path(change["fallback_authorization"]), receipt)["sha256"]
    controller.guarded_fallback(*fallback[:5])
    receipt["error"] = "a different failure"
    change["fallback_authorization_sha256"] = artifact(Path(change["fallback_authorization"]), receipt)["sha256"]
    with pytest.raises(ValueError, match="explicitly authorized"):
        controller.guarded_fallback(*fallback[:5])


def test_pending_field_does_not_bypass_strict_candidate(controller, tmp_path, monkeypatch):
    source = tmp_path / "candidate-source"
    source.mkdir()
    manifest = artifact(tmp_path / "manifest.json", {"files": {
        name: "a" * 64 for name in ("scripts/qwen_exo/run_spark_source_entry.py",
                                   "scripts/qwen_exo/launch_spark_pipeline.py",
                                   "scripts/qwen_exo/run_native_pipeline.py")}})
    original = {"selection": {}, "options": {"hosts": ["h0", "h1", "h2", "h3"]}}
    checkpoint = {"complete_sha256": "b" * 64}
    flags = ["--training-qsa-cache-mib", "192"]
    receipt = artifact(tmp_path / "receipt.json", {
        "schema": "spark-replay-source-admission-v1", "passed": True, "strict_passed": True,
        "status": "guard_pending", "checkpoint": checkpoint, "original_plan_sha256": "c" * 64,
        "source_manifest_sha256": manifest["sha256"], "selection": {}, "trainer_arguments": flags})
    change = {"decision": "candidate", "source_directory": str(source),
              "original_directory": str(tmp_path / "baseline"), "source_manifest": manifest["path"],
              "source_manifest_sha256": manifest["sha256"], "trainer_arguments": flags,
              "admission": receipt["path"], "admission_sha256": receipt["sha256"]}
    cli = SimpleNamespace(root=tmp_path, output=tmp_path / "output", predecessor=tmp_path / "previous",
                          original_plan_sha256="c" * 64)
    module = SimpleNamespace(REQUIRED_SOURCE=(), remote_json=lambda *args: json.loads(args[-1]))
    monkeypatch.setattr(controller, "read_transition", lambda _: change)
    with pytest.raises(ValueError, match="strict real numerical"):
        controller.admit(cli, original, checkpoint, module)
