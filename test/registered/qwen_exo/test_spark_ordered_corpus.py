"""CPU-only synthetic queue contracts; never load actual corpus or call SSH/GPU."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Queue uses POSIX ownership")


@pytest.fixture
def queue(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("ordered_corpus_queue_test", directory / "run_spark_ordered_corpus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def receipt_fixture(queue, root):
    data = root / "prepared.jsonl"
    cache = root / "think-cache.jsonl"
    data.write_bytes(b"synthetic prepared bytes\n")
    cache.write_bytes(b"synthetic supplied cache bytes\n")
    order = save(root / "order.json", {"schema": "native-pipeline-sample-order-v1",
        "prepared_sha256": queue.sha(data), "indices": [0, 1, 2], "sample_hashes": [c * 64 for c in "abc"]})
    selection = {"target_count": 3, "context_limit": 262144, "actual_token_lengths": [12, 24, 36],
                 "min_actual_tokens": 12, "max_actual_tokens": 36}
    for name, path in (("data", data), ("precomputed_think", cache), ("sample_order", order)):
        selection[name] = str(path)
        selection[name + "_sha256"] = queue.sha(path)
    return {"schema": "native-ordered-supplied-corpus-v1", "supervision": "think_and_answer",
        "context_limit": 262144, "selection": selection,
        "profile_binding": {k: "a" * 64 for k in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")},
        "trajectories": [{"trajectory_index": 0, "source_file": "a/pass_openai.jsonl", "source_line": 1,
            "start_index": 0, "end_index": 2, "assistant_targets": 2, "accepted_targets": 2},
            {"trajectory_index": 1, "source_file": "b/pass_openai.jsonl", "source_line": 1,
            "start_index": 2, "end_index": 3, "assistant_targets": 1, "accepted_targets": 1}]}


def test_receipt_counts_every_target_and_contiguous_trajectory(queue, tmp_path):
    receipt = receipt_fixture(queue, tmp_path)
    assert queue.validate_receipt(receipt, tmp_path) == receipt["selection"]
    assert [item["committed_targets"] for item in queue.trajectory_progress(receipt, 1)] == [1, 0]
    assert [item["committed_targets"] for item in queue.trajectory_progress(receipt, 3)] == [2, 1]


@pytest.mark.parametrize("fault", ["overlength", "gap", "dropped", "reverse", "shuffle", "duplicate", "bytes"])
def test_receipt_fails_closed(queue, tmp_path, fault):
    receipt = receipt_fixture(queue, tmp_path)
    if fault == "overlength":
        receipt["selection"]["actual_token_lengths"][2] = 262145
    elif fault == "gap":
        receipt["trajectories"][1]["start_index"] = 1
    elif fault == "dropped":
        receipt["trajectories"][0]["accepted_targets"] = 1
    elif fault == "reverse":
        receipt["trajectories"][1]["source_file"] = "0/pass_openai.jsonl"
    elif fault in ("shuffle", "duplicate"):
        path = Path(receipt["selection"]["sample_order"])
        order = queue.load(path)
        if fault == "shuffle":
            order["indices"] = [1, 0, 2]
        else:
            order["sample_hashes"][1] = order["sample_hashes"][0]
        save(path, order)
        receipt["selection"]["sample_order_sha256"] = queue.sha(path)
    else:
        Path(receipt["selection"]["data"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        queue.validate_receipt(receipt, tmp_path)


def test_command_transfers_once_preserves_resume_and_has_no_old_guard(queue, tmp_path):
    base = ["python3", "old-launcher.py", "--root", str(tmp_path), "--", "--transfer-dataset",
            "--steps", "3", "--resume-directory", "/training/parent/step-007460"]
    module = SimpleNamespace(trainer_command=lambda *args: list(base))
    plan = {"selection": {"target_count": 3}, "target_count": 3, "source_directory": str(tmp_path / "snapshot")}
    queue.configure_command(module, plan)
    argv = module.trainer_command(None, tmp_path, {"selection": plan["selection"]}, {"optimizer_step": 7460})
    assert argv.count("--transfer-dataset") == 1
    assert argv[argv.index("--steps") + 1] == "3"
    assert argv[argv.index("--resume-directory") + 1] == "/training/parent/step-007460"
    assert argv[argv.index("--source-directory") + 1] == plan["source_directory"]
    assert argv[-3:] == queue.FLAGS
    assert not any("witness" in flag or "trim" in flag or "topk" in flag for flag in argv)


def test_retention_keeps_first_recent_milestones_final(queue):
    steps = list(range(7461, 7720))
    kept = queue.protected_steps(steps, 7460, 10, 100, 7720)
    assert set(steps[-10:]).issubset(kept)
    assert {7461, 7560, 7660, 7720}.issubset(kept)
    assert 7462 not in kept
    assert 7500 not in kept  # Milestones count new-corpus updates, not absolute step.


def retention_fixture(queue, tmp_path):
    run = tmp_path / "runs" / "new-ordered-run"
    old_dir, new_dir = run / "step-007462", run / "step-007480"
    old_dir.mkdir(parents=True)
    new_dir.mkdir()
    old = old_dir / "rank-00000.pt"
    new = new_dir / "rank-00000.pt"
    old.write_bytes(b"old synthetic owner")
    new.write_bytes(b"new synthetic owner")
    old_shard = {"file": old.name, "bytes": old.stat().st_size, "sha256": queue.sha(old)}
    new_shard = {"file": new.name, "bytes": new.stat().st_size, "sha256": queue.sha(new)}
    old_complete = save(old_dir / "COMPLETE.json", {"progress": {"optimizer_step": 7462}, "shards": [old_shard]})
    new_complete = save(new_dir / "COMPLETE.json", {"progress": {"optimizer_step": 7480}, "shards": [new_shard]})
    expected = {"complete_sha256": queue.sha(old_complete), "shards": [old_shard]}
    newer = {"directory": new_dir.name, "complete_sha256": queue.sha(new_complete), "step": 7480, "owner": new_shard}
    return run, old, new, expected, newer


def test_scoped_pruner_only_deletes_manifest_named_old_payload(queue, tmp_path, monkeypatch, capsys):
    run, old, new, expected, newer = retention_fixture(queue, tmp_path)
    witness = old.parent / "private-first-update-witness.pt"
    witness.write_bytes(b"must survive")
    unpublished = run / "step-009999"
    unpublished.mkdir()
    (unpublished / "rank-00000.pt.partial").write_bytes(b"must survive")
    monkeypatch.setattr(sys, "argv", ["retention", str(run), old.parent.name, json.dumps(expected), json.dumps(newer)])
    exec(queue.RETENTION_CODE, {})
    result = json.loads(capsys.readouterr().out)
    assert result == {"removed": [old.name], "complete_preserved": True}
    assert not old.exists() and new.exists() and witness.exists()
    assert (old.parent / "COMPLETE.json").exists()
    assert (unpublished / "rank-00000.pt.partial").exists()


@pytest.mark.parametrize("fault", ["new_owner", "old_hash", "escape", "same_step"])
def test_pruner_preserves_payload_when_metadata_proof_fails(queue, tmp_path, monkeypatch, fault):
    run, old, new, expected, newer = retention_fixture(queue, tmp_path)
    name = old.parent.name
    if fault == "new_owner":
        new.write_bytes(b"corrupt")
    elif fault == "old_hash":
        expected["complete_sha256"] = "0" * 64
    elif fault == "escape":
        name = "../old-parent"
    else:
        newer["step"] = 7462
    monkeypatch.setattr(sys, "argv", ["retention", str(run), name, json.dumps(expected), json.dumps(newer)])
    with pytest.raises((ValueError, FileNotFoundError)):
        exec(queue.RETENTION_CODE, {})
    assert old.exists()


def test_transfer_probe_requires_exact_parent_adam_and_zero_cursor(queue, tmp_path):
    transfer = {"old_sha256": "a" * 64, "new_sha256": "b" * 64, "new_cursor": 0,
                "optimizer_step": 7460, "optimizer_session_step": 4327}
    rows = [{"event": "dataset_transferred", **transfer},
            {"event": "ready", "cursor": 0, "optimizer_step": 7460, "mode": "train"}]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert queue.evidence.scan_events(path, 0, 3, 7460, transfer)["dataset_transfer"] == transfer
    with pytest.raises(ValueError):
        queue.evidence.scan_events(path, 0, 3, 7460)  # Existing same-data monitor stays strict.
    for field in transfer:
        bad = dict(transfer, **{field: "wrong"})
        with pytest.raises(ValueError):
            queue.evidence.scan_events(path, 0, 3, 7460, bad)
    path.write_text(json.dumps(rows[1]) + "\n")
    with pytest.raises(ValueError):
        queue.evidence.scan_events(path, 0, 3, 7460, transfer)


def test_stop_markers_include_parent_root_and_new_output(queue, tmp_path):
    plan = {key: str(tmp_path / key) for key in ("root", "parent", "output")}
    for path in plan.values():
        Path(path).mkdir()
    queue.check_markers(plan)
    for key in plan:
        marker = Path(plan[key]) / "NO_REPLAY"
        marker.touch()
        with pytest.raises(ValueError):
            queue.check_markers(plan)
        marker.unlink()


def test_waiting_monitor_never_probes_training_or_prunes(queue, tmp_path, monkeypatch):
    output = tmp_path / "queue"
    output.mkdir()
    receipt = receipt_fixture(queue, tmp_path)
    receipt_path = save(tmp_path / "receipt.json", receipt)
    plan = {"dataset_receipt": str(receipt_path), "dataset_receipt_sha256": queue.sha(receipt_path)}
    plan_path = save(output / "plan.json", plan)
    digest = queue.sha(plan_path)
    save(output / "phase.json", {"status": "waiting_parent", "plan_sha256": digest, "attempts": [], "owner": None})
    monkeypatch.setattr(queue, "read_plan", lambda cli: plan)
    monkeypatch.setattr(queue.evidence, "rank_probe", lambda *args: pytest.fail("waiting monitor invoked owner probe"))
    monkeypatch.setattr(queue.Retention, "tick", lambda *args: pytest.fail("waiting monitor pruned data"))
    class StopObservation(Exception):
        pass
    def stop(_seconds):
        status = queue.load(output / "monitor/status.json")
        assert status["state"] == "waiting_parent"
        raise StopObservation()
    monkeypatch.setattr(queue.time, "sleep", stop)
    with pytest.raises(StopObservation):
        queue.monitor(argparse.Namespace(output=output, plan_sha256=digest, interval=1, probe_timeout=1))
    assert queue.load(output / "phase.json")["status"] == "waiting_parent"


def test_claimed_output_never_launches_again(queue, tmp_path, monkeypatch):
    output = tmp_path / "queue"
    output.mkdir()
    plan = {"root": str(tmp_path), "options": {}}
    save(output / "phase.json", {"plan_sha256": "a" * 64, "status": "waiting_parent",
                                "attempts": [{"run_id": "already-claimed"}], "owner": None})
    monkeypatch.setattr(queue, "read_plan", lambda cli: plan)
    monkeypatch.setattr(queue, "validate_sources", lambda *args: ({}, {}))
    module = SimpleNamespace(alive=lambda owner: False)
    monkeypatch.setattr(queue, "helper", lambda plan: module)
    with pytest.raises(ValueError, match="Already launched"):
        queue.run(argparse.Namespace(output=output, plan_sha256="a" * 64, interval=1))
    assert queue.load(output / "phase.json")["attempts"] == [{"run_id": "already-claimed"}]


def test_authorized_wait_does_not_touch_running_parent(queue, tmp_path, monkeypatch):
    output, parent = tmp_path / "queue", tmp_path / "parent"
    output.mkdir()
    parent.mkdir()
    parent_plan = save(parent / "plan.json", {"run_id": "parent-running"})
    parent_phase = save(parent / "phase.json", {"status": "running", "optimizer_step": 7440,
                                             "plan_sha256": queue.sha(parent_plan)})
    original_bytes = parent_phase.read_bytes()
    plan = {"root": str(tmp_path), "output": str(output), "parent": str(parent),
            "parent_plan_sha256": queue.sha(parent_plan), "options": {}}
    save(output / "phase.json", {"plan_sha256": "a" * 64, "status": "prepared",
                                "attempts": [], "owner": None, "controller": None})
    module = SimpleNamespace(alive=lambda owner: False, identity=lambda pid: {"pid": pid},
                             atomic=save, terminate=lambda controller: None)
    monkeypatch.setattr(queue, "read_plan", lambda cli: plan)
    monkeypatch.setattr(queue, "validate_sources", lambda *args: ({}, {}))
    monkeypatch.setattr(queue, "helper", lambda plan: module)
    monkeypatch.setattr(queue.signal, "signal", lambda *args: None)
    class EndSyntheticWait(Exception):
        pass
    def sleep(_seconds):
        assert queue.load(output / "phase.json")["status"] == "waiting_parent"
        assert not (tmp_path / "ordered-corpus-claims").exists()
        assert not (tmp_path / "runs").exists()
        raise EndSyntheticWait()
    monkeypatch.setattr(queue.time, "sleep", sleep)
    with pytest.raises(EndSyntheticWait):
        queue.run(argparse.Namespace(output=output, plan_sha256="a" * 64, interval=1))
    assert parent_phase.read_bytes() == original_bytes


def test_parent_completion_waits_for_independent_final(queue, tmp_path):
    plan = {"parent": str(tmp_path), "parent_plan_sha256": "a" * 64}
    parent = {"run_id": "approved-parent"}
    assert queue.parent_monitor_ready(plan, parent) is False
    final = {"state": "verified_completed", "all_new_updates_verified": True,
             "plan_sha256": "a" * 64, "run_id": "approved-parent", "latest_committed_step": 7460,
             "logical_cursor": 89, "owners": [{"rank": rank, "metadata_verified": True} for rank in range(4)]}
    save(tmp_path / "monitor/final.json", final)
    assert queue.parent_monitor_ready(plan, parent) is True
    final["owners"][3]["metadata_verified"] = False
    save(tmp_path / "monitor/final.json", final)
    with pytest.raises(ValueError):
        queue.parent_monitor_ready(plan, parent)
    save(tmp_path / "monitor/failure.json", {"state": "failed"})
    with pytest.raises(ValueError, match="monitor failed"):
        queue.parent_monitor_ready(plan, parent)


def test_retention_same_step_performs_no_filesystem_or_remote_io(queue, monkeypatch):
    retention = queue.Retention.__new__(queue.Retention)
    retention.last_step = 7465
    # Deliberately leave module/plan unset: the no-progress return must precede
    # every source, manifest, owner, or deletion operation.
    retention.tick(7465)
    retention.tick(7464)
