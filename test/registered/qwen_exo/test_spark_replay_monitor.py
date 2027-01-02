"""Metadata-only replay observer contracts; no SSH, Torch, GPU or training runs."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import pickle
import sys
import zipfile

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Observer uses POSIX flock/fsync")


@pytest.fixture
def observer():
    path = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/monitor_spark_replay.py"
    spec = importlib.util.spec_from_file_location("spark_replay_observer_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def update(cursor=8):
    return {"event": "step_verified", "sample_index": cursor, "loss": 1.25,
            "gradient_norm_before_clip": 0.5, "seconds": 3600,
            "full_backward": True, "optimizer_update_performed": True}


def events_file(tmp_path, rows, suffix=""):
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + suffix)
    return path


def test_events_track_real_new_update_not_elapsed_deadline(observer, tmp_path):
    rows = [{"event": "ready", "cursor": 8, "optimizer_step": 7379, "mode": "train"}, update(),
            {"event": "checkpoint_committed", "optimizer_step": 7380, "complete_sha256": "a" * 64}]
    path = events_file(tmp_path, rows, '{"event":')
    result = observer.scan_events(path, 8, 89, 7371)
    assert result["verified"] == [8]
    assert result["committed"] == [{"step": 7380, "sha256": "a" * 64}]
    assert result["first_update"]["seconds"] == 3600
    assert result["latest_update"]["gradient_norm_before_clip"] == 0.5
    assert result["completed"] is False


@pytest.mark.parametrize("rows", [
    [update(9)],
    [update(), update()],
    [{"event": "dataset_transferred"}],
    [{"event": "checkpoint_committed", "optimizer_step": 7380, "complete_sha256": "a" * 64}],
    [{**update(), "loss": float("nan")}],
    [{**update(), "optimizer_update_performed": False}],
    [{"event": "ready", "cursor": 0, "optimizer_step": 7379, "mode": "train"}],
])
def test_events_reject_gaps_resets_and_unproven_updates(observer, tmp_path, rows):
    with pytest.raises(ValueError):
        observer.scan_events(events_file(tmp_path, rows), 8, 89, 7371)


def test_sparse_commits_preserve_all_verified_updates_and_tail(observer, tmp_path):
    from qwen_exo_booster.native_pipeline_training import _save_due

    rows = []
    for i in range(13):
        rows.append(update(8 + i))
        if _save_due(i, 13, 5):
            rows.append({"event": "checkpoint_committed", "optimizer_step": 7380 + i,
                         "complete_sha256": "a" * 64})
    result = observer.scan_events(events_file(tmp_path, rows), 8, 21, 7371, checkpoint_interval=5)
    assert result["verified"] == list(range(8, 21))
    assert [record["step"] for record in result["committed"]] == [7380, 7385, 7390, 7392]
    for bad in ([x for x in rows if x.get("optimizer_step") != 7385], rows[:2] + rows[3:],
                rows[:3] + [rows[7]], rows[:-1] + [{"event": "completed"}]):
        with pytest.raises(ValueError):
            observer.scan_events(events_file(tmp_path, bad), 8, 21, 7371, checkpoint_interval=5)


def test_restricted_pickle_never_resolves_executable_globals(observer):
    with pytest.raises(ValueError, match="unsupported pickle global"):
        observer.MetadataUnpickler(io.BytesIO(pickle.dumps(eval))).load()


def test_payload_metadata_reads_zip_metadata_only(observer, tmp_path):
    metadata = {key: {} for key in ("source", "global_optimizer_groups", "adapter_metadata", "training", "progress")}
    metadata.update(schema="native-pipeline-lora-shard-v1", rank=0, world_size=4,
                    parameter_names=["p0"], global_parameter_names=["p0", "p1", "p2", "p3"])
    path = tmp_path / "rank-00000.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(metadata))
        archive.writestr("archive/data/0", b"tensor payload must not be unpickled")
    assert observer.payload_metadata(path) == metadata


def fixture_manifest(step=7380):
    names = ["p0", "p1", "p2", "p3"]
    return {"schema": "native-pipeline-lora-complete-v1", "world_size": 4,
            "source": {"adapter_sha256": "a" * 64, "state_sha256": "b" * 64},
            "training": {"prepared_sha256": "c" * 64}, "global_parameter_names": names,
            "global_optimizer_groups": [], "adapter_metadata": {},
            "rank_parameter_names": [[name] for name in names],
            "progress": {"optimizer_step": step, "next_sample_index": step - 7371,
                         "optimizer_session_step": step - 7000},
            "shards": [{"rank": rank, "file": f"rank-{rank:05d}.pt", "bytes": 100,
                        "sha256": str(rank) * 64} for rank in range(4)]}


def test_checkpoint_requires_exact_lineage_and_cap(observer, tmp_path):
    plan = {"checkpoint": {"optimizer_step": 7379}, "target_step": 7460, "base_step": 7371}
    parent = fixture_manifest(7379)
    path = tmp_path / "step-007380" / "COMPLETE.json"
    path.parent.mkdir()
    manifest = fixture_manifest()
    path.write_text(json.dumps(manifest))
    assert observer.checkpoint(path, plan, parent) == manifest
    for change in ("data", "session", "cap", "owners"):
        broken = copy.deepcopy(manifest)
        if change == "data":
            broken["training"]["prepared_sha256"] = "d" * 64
        elif change == "session":
            broken["progress"]["optimizer_session_step"] = 1
        elif change == "cap":
            broken["progress"]["optimizer_step"] = 7461
        else:
            broken["rank_parameter_names"][1] = ["p0"]
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            observer.checkpoint(path, plan, parent)


def test_joint_coverage_must_match_pinned_schedule(observer, tmp_path):
    parent, saved = fixture_manifest(7379), fixture_manifest(7380)
    old, new = '1' * 64, '2' * 64
    for item, order in ((parent, old), (saved, new)):
        item['training'].update(sample_order_sha256=order, precomputed_think_sha256='3' * 64)
    plan = dict(base_step=7371, target_step=7381, checkpoint={'optimizer_step': 7379},
                selection=dict(data_sha256='c' * 64, precomputed_think_sha256='3' * 64,
                               target_count=10, sample_order_sha256=new,
                               joint=dict(start_cursor=8, source_order_sha256=old, source_count=14,
                                          source_ends=[*range(1, 9), 12, 14])))
    path = tmp_path / 'step-007380' / 'COMPLETE.json'
    path.parent.mkdir()
    saved['progress']['joint_source_cursor'] = 12
    path.write_text(json.dumps(saved))
    assert observer.checkpoint(path, plan, parent) == saved
    saved['progress']['joint_source_cursor'] = 11
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='coverage mismatch'):
        observer.checkpoint(path, plan, parent)
    rows = [dict(update(8), source_start=8, source_end=12, joint_turns=4, supervised_tokens=23),
            dict(update(9), source_start=11, source_end=14, joint_turns=3, supervised_tokens=17)]
    with pytest.raises(ValueError, match='Non-contiguous'):
        observer.scan_events(events_file(tmp_path, rows), 8, 10, 7371)


def test_owner_hash_and_metadata_are_both_required(observer):
    manifest = fixture_manifest(7460)
    meta = {key: copy.deepcopy(manifest[key]) for key in ("source", "global_parameter_names",
            "global_optimizer_groups", "adapter_metadata", "training", "progress")}
    meta.update(schema="native-pipeline-lora-shard-v1", rank=0, world_size=4, parameter_names=["p0"])
    result = {"host": "spark-1", "payload": {"bytes": 100, "sha256": "0" * 64, "metadata": meta}}
    assert observer.verify_owner(result, manifest, 0)["metadata_verified"]
    result["payload"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="hash/size"):
        observer.verify_owner(result, manifest, 0)
    result["payload"]["sha256"] = "0" * 64
    meta["progress"]["next_sample_index"] = 88
    with pytest.raises(ValueError, match="progress"):
        observer.verify_owner(result, manifest, 0)
