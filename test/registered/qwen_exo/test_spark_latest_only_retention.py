"""Deterministic local filesystems only; no SSH, training, tensor loads or GPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Retention requires POSIX directory fsync")


@pytest.fixture
def queue(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("latest_only_queue_test", directory / "run_spark_ordered_corpus.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class Hosts:
    """Run production deletion code on four independent tiny filesystem trees."""
    def __init__(self, root, monkeypatch):
        self.root = root
        self.monkeypatch = monkeypatch
        self.calls = []
        self.fail_before = None
        self.fail_after = None

    def mapped(self, host, path):
        path = Path(path)
        return path if host == "host0" else self.root.parent / host / path.relative_to(self.root)

    def push_named(self, host, path):
        assert Path(path).is_file(), "attempted push from deleted source"
        destination = self.mapped(host, path)
        if destination != Path(path):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)

    def remote_json(self, host, code, *arguments):
        pruning = "complete_removed" in code
        if pruning and host == self.fail_before:
            self.fail_before = None
            raise RuntimeError("synthetic host interruption")
        argv = ["probe"] + [str(self.mapped(host, arg)) if isinstance(arg, Path) else str(arg) for arg in arguments]
        with self.monkeypatch.context() as patch, contextlib.redirect_stdout(io.StringIO()) as output:
            patch.setattr(sys, "argv", argv)
            exec(code, {})
        if pruning:
            self.calls.append(host)
            if host == self.fail_after:
                self.fail_after = None
                raise RuntimeError("synthetic lost response")
        return json.loads(output.getvalue())


def fixture(queue, tmp_path, monkeypatch, end=16, interval=1):
    root = tmp_path / "host0"
    run = root / "runs" / "new-rank-only"
    parent = save(root / "parent" / "COMPLETE.json", {"progress": {"optimizer_step": 10}})
    checkpoint = {"directory": str(parent.parent), "complete_sha256": queue.sha(parent), "optimizer_step": 10, "cursor": 10}
    plan = {"root": str(root), "run_id": run.name, "output": str(root / "phase"), "base_step": 0,
            "checkpoint": checkpoint, "target_step": max(20, end), "options": {"hosts": [f"host{i}" for i in range(4)]},
            "name": "fix", "start_cursor": 10, "target_count": max(20, end),
            "retention": {"mode": "latest_only", "latest": 2}}
    module = Hosts(root, monkeypatch)
    if interval > 1:
        plan['performance_flags'] = {'checkpoint_interval': interval, 'async_checkpoint': True}
    manifests, commits, rows = {}, [], []
    for step in range(11, end + 1):
        if (step - 11) % interval and step != plan['target_step']:
            rows.append({'event': 'step_verified', 'sample_index': step - 1, 'loss': 1.0 / step,
                         'gradient_norm_before_clip': 0.5, 'seconds': 1.,
                         'full_backward': True, 'optimizer_update_performed': True})
            continue
        directory = run / f"step-{step:06d}"
        shards = []
        for rank in range(4):
            payload = directory / f"rank-{rank:05d}.pt"
            payload.parent.mkdir(parents=True, exist_ok=True)
            payload.write_bytes(f"owner-{rank}-step-{step}".encode())
            shards.append({"rank": rank, "file": payload.name, "bytes": payload.stat().st_size, "sha256": queue.sha(payload)})
            module.push_named(f"host{rank}", payload)
        manifest = {"progress": {"optimizer_step": step, "next_sample_index": step,
                                 "optimizer_session_step": step}, "shards": shards}
        path = save(directory / "COMPLETE.json", manifest)
        manifests[step] = manifest
        commits.append({"step": step, "sha256": queue.sha(path)})
        rows += [{"event": "step_verified", "sample_index": step - 1, "loss": 1.0 / step,
                  "gradient_norm_before_clip": 0.5, "seconds": 1.0,
                  "full_backward": True, "optimizer_update_performed": True},
                 {"event": "checkpoint_committed", "optimizer_step": step, "complete_sha256": queue.sha(path)}]
    events = run / "rank-00" / "events.jsonl"
    events.parent.mkdir()
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    plan_path = save(Path(plan["output"]) / "plan.json", plan)
    first = manifests[11]
    binding = {"plan_sha256": queue.sha(plan_path), "complete_sha256": commits[0]["sha256"]}
    save(plan_path.parent / "monitor" / "fix-first-update.json", dict(binding,
         schema="spark-expanded-first-update-v1", run_id=run.name,
         owners=[dict(shard, metadata_verified=True) for shard in first["shards"]]))
    save(plan_path.parent / "monitor" / "first-finite.json", dict(binding, discarded_updates=0,
         owners=[{"sha256": shard["sha256"], "finite": True} for shard in first["shards"]]))
    validate = lambda path, *_: queue.evidence.load(path)
    retention = queue.Retention(module, plan, checkpoint, validate=validate)
    return SimpleNamespace(root=root, run=run, parent=parent, plan=plan, checkpoint=checkpoint,
                           module=module, retention=retention, validate=validate, commits=commits, events=events)


def assert_latest_two(data, end=16):
    for host in data.plan["options"]["hosts"]:
        run = data.module.mapped(host, data.run)
        assert [p.parent.name for p in sorted(run.glob("step-*/COMPLETE.json"))] == [f"step-{end-1:06d}", f"step-{end:06d}"]
        for step in range(11, end - 1):
            assert not list((run / f"step-{step:06d}").glob("rank-*.pt"))
        rank = int(host[-1])
        for step in (end - 1, end):
            assert (run / f"step-{step:06d}" / f"rank-{rank:05d}.pt").is_file()


def test_sparse_latest_two_including_partial_final_interval(queue, tmp_path, monkeypatch):
    d = fixture(queue, tmp_path, monkeypatch, end=24, interval=5)
    d.retention.tick(21)
    d.retention.tick(24)
    history, _ = queue.evidence.retention_records(d.run, d.plan, 10, queue.evidence.load, final=True)
    assert [v['step'] for v in history] == [11, 16, 21, 24]
    ev = queue.evidence.scan_events(d.events, 10, 24, 0, checkpoint_interval=5)
    assert ev['verified'] == list(range(10, 24)) and ev['committed'] == history
    for host in d.plan['options']['hosts']:
        folders = d.module.mapped(host, d.run)
        assert sorted(p.parent.name for p in folders.glob('step-*/COMPLETE.json')) == ['step-000021', 'step-000024']
    (d.run / 'retention-prunes/step-000016.done.json').unlink()
    (d.run / 'retention-prunes/step-000016.json').unlink()
    with pytest.raises(ValueError, match='gaps'):
        queue.evidence.retention_records(d.run, d.plan, 10, queue.evidence.load)


def test_keeps_only_two_with_compact_loss_ledger_and_cold_monitor(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch)
    events = data.events.read_bytes()
    data.retention.tick(16)
    assert_latest_two(data)
    assert data.parent.is_file() and data.events.read_bytes() == events
    records, latest = queue.evidence.retention_records(data.run, data.plan, 10, queue.evidence.load)
    assert records == data.commits and latest["progress"]["optimizer_step"] == 16
    assert queue.evidence.retention_commit(data.run, data.plan, 11) == data.commits[0]
    journals = sorted((data.run / "retention-prunes").glob("step-*.json"))
    assert len(journals) == 8
    assert all(path.stat().st_size < 4096 for path in journals)
    assert queue.evidence.load(journals[1])["update"]["loss"] == 1.0 / 11
    assert data.module.calls == ["host1", "host2", "host3", "host0"] * 4
    # A fresh controller reconstructs progress from receipts; never re-pushes old COMPLETE.
    queue.Retention(data.module, data.plan, data.checkpoint, validate=data.validate).tick(16)
    assert_latest_two(data)


@pytest.mark.parametrize("failure", ["remote", "coordinator"])
def test_restart_after_partial_host_delete_or_lost_final_response(queue, tmp_path, monkeypatch, failure):
    data = fixture(queue, tmp_path, monkeypatch)
    if failure == "remote":
        data.module.fail_before = "host2"
    else:
        data.module.fail_after = "host0"
    with pytest.raises(RuntimeError):
        data.retention.tick(16)
    assert (data.run / "retention-prunes" / "step-000011.json").is_file()
    assert not (data.run / "retention-prunes" / "step-000011.done.json").exists()
    if failure == "remote":
        assert (data.run / "step-000011" / "COMPLETE.json").exists()
    records, _ = queue.evidence.retention_records(data.run, data.plan, 10, queue.evidence.load)
    assert records == data.commits
    queue.Retention(data.module, data.plan, data.checkpoint, validate=data.validate).tick(16)
    assert_latest_two(data)


@pytest.mark.parametrize("fault", ["missing_owner", "corrupt_owner", "missing_latest", "corrupt_latest", "old_symlink"])
def test_refuses_unverified_or_unsafe_deletion(queue, tmp_path, monkeypatch, fault):
    data = fixture(queue, tmp_path, monkeypatch)
    newest = data.run / "step-000016" / "COMPLETE.json"
    if fault in ("missing_owner", "corrupt_owner"):
        owner = data.module.mapped("host3", data.run / "step-000016" / "rank-00003.pt")
        if fault == "missing_owner":
            owner.unlink()
        else:
            owner.write_bytes(b"corrupt")
    elif fault == "missing_latest":
        newest.unlink()
    elif fault == "corrupt_latest":
        newest.write_bytes(b"not-json")
    else:
        old = data.run / "step-000011" / "rank-00000.pt"
        old.unlink()
        old.symlink_to(data.parent)
    with pytest.raises((ValueError, FileNotFoundError)):
        data.retention.tick(16)
    assert (data.run / "step-000011" / "COMPLETE.json").is_file()
    assert data.parent.is_file()


def test_first_payload_waits_for_both_real_proofs(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch)
    finite = Path(data.plan["output"]) / "monitor" / "first-finite.json"
    first = finite.with_name("fix-first-update.json")
    first_bytes = first.read_bytes()
    first_shards = queue.evidence.load(data.run / "step-000011" / "COMPLETE.json")["shards"]
    saved = finite.read_bytes()
    finite.unlink()
    data.retention.tick(16)
    assert not data.module.calls
    finite.write_bytes(saved)
    data.retention.tick(16)
    assert_latest_two(data)
    assert first.read_bytes() == first_bytes and finite.read_bytes() == saved
    assert queue.first_proof_ready(data.plan, data.commits[0]["sha256"], first_shards)
    journal = queue.evidence.load(data.run / "retention-prunes" / "step-000011.json")
    assert journal["complete_sha256"] == data.commits[0]["sha256"]
    assert journal["shards"] == first_shards


@pytest.mark.parametrize("fault", ["missing_latest", "missing_second", "unlogged_hole", "newer_intent", "wrong_done", "loss"])
def test_cold_monitor_never_relabels_missing_or_corrupt_metadata_as_pruned(queue, tmp_path, monkeypatch, fault):
    data = fixture(queue, tmp_path, monkeypatch)
    data.retention.tick(16)
    journal = data.run / "retention-prunes" / "step-000011.json"
    if fault in ("missing_latest", "missing_second"):
        (data.run / f"step-{16 if fault == 'missing_latest' else 15:06d}" / "COMPLETE.json").unlink()
    elif fault == "unlogged_hole":
        journal.unlink()
    elif fault == "wrong_done":
        save(journal.with_suffix(".done.json"), {"completed": True})
    else:
        intent = queue.evidence.load(journal)
        if fault == "newer_intent":
            intent["protected"][0]["step"] = 11
        else:
            intent["update"]["loss"] = float("nan")
        save(journal, intent)
    with pytest.raises(ValueError):
        queue.evidence.retention_records(data.run, data.plan, 10, queue.evidence.load)


@pytest.mark.parametrize("warm_cache", [False, True])
def test_monitor_recovers_successive_authorized_unlinks(queue, tmp_path, monkeypatch, warm_cache):
    data = fixture(queue, tmp_path, monkeypatch)
    cache = {}
    if warm_cache:
        queue.evidence.retention_records(data.run, data.plan, 10, queue.evidence.load, cache)
    raced = []

    def validate(path):
        step = int(path.parent.name[5:])
        if step in (11, 12):
            # Real pruning publishes/fsyncs authority and unlinks after the
            # monitor's directory snapshot, once on each of two successive passes.
            data.retention.tick(step + 2)
            raced.append(step)
        return queue.evidence.load(path)

    records, latest = queue.evidence.retention_records(
        data.run, data.plan, 10, validate, cache, final=warm_cache)
    assert raced == [11, 12]
    assert records == data.commits
    assert latest["progress"]["optimizer_step"] == 16
    for step in raced:
        assert not (data.run / f"step-{step:06d}" / "COMPLETE.json").exists()
        assert (data.run / "retention-prunes" / f"step-{step:06d}.done.json").is_file()


@pytest.mark.parametrize("proven", [False, True])
def test_monitor_refuses_unproven_or_repeated_missing_identity(queue, tmp_path, monkeypatch, proven):
    data = fixture(queue, tmp_path, monkeypatch)
    missing = data.run / "step-000011" / "COMPLETE.json"
    validated = []

    def validate(path):
        validated.append(int(path.parent.name[5:]))
        if len(validated) == 1:
            if proven:
                data.retention.tick(13)
            else:
                missing.unlink()
        # A second read of the same vanished identity is not another unlink race.
        return queue.evidence.load(missing)

    if proven:
        with pytest.raises(ValueError, match="Repeated checkpoint disappearance"):
            queue.evidence.retention_records(data.run, data.plan, 10, validate)
        assert validated == [11, 12]
    else:
        with pytest.raises(FileNotFoundError) as error:
            queue.evidence.retention_records(data.run, data.plan, 10, validate)
        assert Path(error.value.filename) == data.run / "retention-prunes" / "step-000011.json"
        assert validated == [11]


@pytest.mark.parametrize("filename", ["COMPLETE.json", "rank-00000.pt"])
@pytest.mark.parametrize("step", [15, 16])
def test_monitor_recovery_never_covers_missing_protected_evidence(queue, tmp_path, monkeypatch, filename, step):
    data = fixture(queue, tmp_path, monkeypatch)
    validated = []

    def validate(path):
        current = int(path.parent.name[5:])
        validated.append(current)
        if current == 11:
            data.retention.tick(13)
        if current == step:
            missing = path.with_name(filename)
            missing.unlink()
            return queue.evidence.load(missing)
        return queue.evidence.load(path)

    with pytest.raises((FileNotFoundError, ValueError)):
        queue.evidence.retention_records(data.run, data.plan, 10, validate)
    assert validated == list(range(11, step + 1))


def test_monitor_recovery_preserves_validated_prune_identity(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch)

    def validate(path):
        step = int(path.parent.name[5:])
        if step in (11, 12):
            data.retention.tick(step + 2)
            if step == 12:
                journal = data.run / "retention-prunes" / "step-000011.json"
                intent = queue.evidence.load(journal)
                intent["complete_sha256"] = "f" * 64
                save(journal, intent)
                save(journal.with_suffix(".done.json"), {"schema": queue.evidence.PRUNE_SCHEMA,
                     "intent_sha256": queue.sha(journal), "step": 11, "completed": True})
        return queue.evidence.load(path)

    with pytest.raises(ValueError, match="Recovered prune evidence disappeared or changed"):
        queue.evidence.retention_records(data.run, data.plan, 10, validate)


def test_monitor_successive_unlink_recovery_does_not_hide_corruption(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch)
    validated = []

    def validate(path):
        step = int(path.parent.name[5:])
        validated.append(step)
        if step in (11, 12):
            data.retention.tick(step + 2)
        elif step == 16:
            path.write_bytes(b"not-json")
        return queue.evidence.load(path)

    with pytest.raises(json.JSONDecodeError):
        queue.evidence.retention_records(data.run, data.plan, 10, validate)
    assert validated == list(range(11, 17))


def test_legacy_policy_selection_unchanged_and_v7_read_bound(queue):
    assert queue.protected_steps(list(range(11, 17)), 10, 2, 2, 20) == {11, 12, 14, 15, 16, 20}
    assert queue.evidence.MAX_JSON == 512 * 1024 * 1024
    assert 169389360 < queue.evidence.MAX_JSON


def test_independent_expanded_observer_finalizes_with_pruned_history(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch, end=20)
    data.retention.tick(20)
    directory = Path(queue.__file__).parent
    spec = importlib.util.spec_from_file_location("latest_only_expanded_test", directory / "run_spark_expanded_continuation.py")
    expanded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(expanded)
    monkeypatch.setattr(expanded, "validate_commit", data.validate)
    monkeypatch.setattr(expanded, "phase_probe", lambda plan, *_: plan)
    events = {"ready": {"cursor": 10}, "completed": True, "verified": list(range(10, 20)),
              "committed": data.commits, "first_update": {"loss": 1.0 / 11}}
    probed = []
    def probe(host, rank, plan, root, timeout, step):
        probed.append(step)
        return {"failure": None, "events": events, "rank": rank}
    monkeypatch.setattr(expanded.evidence, "rank_probe", probe)
    monkeypatch.setattr(expanded.evidence, "verify_owner", lambda result, manifest, rank: {"rank": rank})
    state = {"status": "awaiting_phase_proof", "parent_checkpoint": {"optimizer_step": 20, "cursor": 20,
             "complete_sha256": data.commits[-1]["sha256"]}, "attempts": [{"controller_exit_code": 0}],
             "shutdown_receipts": [{"rank": rank} for rank in range(4)]}
    output = Path(data.plan["output"])
    cache = []
    expanded.observe_phase(data.plan, data.checkpoint, state,
        SimpleNamespace(output=output, plan_sha256=queue.sha(output / "plan.json"), probe_timeout=1), cache)
    assert probed == [20] * 4  # Never reopen the pruned first-update payload.
    final = queue.evidence.load(output / "monitor" / "fix-final.json")
    assert final["commits"] == data.commits and final["all_new_updates_verified"] is True
    assert cache == data.commits


def test_legacy_retains_full_metadata_and_first_payload(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch, end=24)
    data.plan["retention"] = {"latest": 10, "every": 100}
    retention = queue.Retention(data.module, data.plan, data.checkpoint, validate=data.validate)
    retention.tick(24)
    assert len(list(data.run.glob("step-*/COMPLETE.json"))) == 14
    assert (data.run / "step-000011" / "rank-00000.pt").is_file()
    assert not (data.run / "step-000012" / "rank-00000.pt").exists()
    assert (data.run / "step-000015" / "rank-00000.pt").is_file()
    assert not (data.run / "retention-prunes").exists()


def test_latest_only_rejects_absolute_run_override(queue, tmp_path, monkeypatch):
    data = fixture(queue, tmp_path, monkeypatch)
    data.plan["run_id"] = str(data.run)
    with pytest.raises(ValueError, match="unsafe run identifier"):
        data.retention.tick(16)
    assert not data.module.calls
    assert (data.run / "step-000011" / "COMPLETE.json").is_file()


@pytest.mark.parametrize("fault", ["plan", "commit", "finite", "owner"])
def test_first_prune_rejects_unbound_first_update_proof(queue, tmp_path, monkeypatch, fault):
    data = fixture(queue, tmp_path, monkeypatch)
    path = Path(data.plan["output"]) / "monitor" / "first-finite.json"
    proof = queue.evidence.load(path)
    if fault == "plan":
        proof["plan_sha256"] = "f" * 64
    elif fault == "commit":
        proof["complete_sha256"] = "f" * 64
    elif fault == "finite":
        proof["owners"][0]["finite"] = False
    else:
        proof["owners"][0]["sha256"] = "f" * 64
    save(path, proof)
    with pytest.raises(ValueError):
        data.retention.tick(16)
    assert not data.module.calls
    assert (data.run / "step-000011" / "COMPLETE.json").is_file()
