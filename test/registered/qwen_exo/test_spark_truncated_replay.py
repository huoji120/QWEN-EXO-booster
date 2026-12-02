"""Replay selection follows original truncation evidence, not current length."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def module():
    if sys.platform == "win32":
        pytest.skip("The server-owned replay controller requires POSIX")
    path = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/run_spark_truncated_replay.py"
    spec = importlib.util.spec_from_file_location("truncated_replay_controller", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def catalog_fixture(root, *, still_truncated=False):
    old = root / "old.jsonl"
    full = root / "full.jsonl"
    def row(target, removed):
        return {"provenance": {"source_line": 1, "teacher_target_original_index": target,
                               "removed_message_indices": [2] if removed else []}}
    old.write_text("".join(json.dumps(row(target, target in (4, 8))) + "\n"
                           for target in (2, 4, 6, 8)))
    full.write_text("".join(json.dumps(row(target, still_truncated and target == 8)) + "\n"
                            for target in (2, 4, 6, 8)))
    def window(path):
        return {"data": str(path), "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"windows": {"65536": window(old), "262144": window(full)},
            "ordered_target_identities": ["1:8", "1:2", "1:4", "1:6"]}


def test_only_originally_truncated_targets_keep_declared_order(tmp_path):
    controller = module()
    selected, excluded = controller.truncated_targets(catalog_fixture(tmp_path), tmp_path)
    assert selected == ["1:8", "1:4"]
    assert excluded == ["1:2", "1:6"]
    assert set(selected).isdisjoint(excluded)


def test_still_truncated_selected_target_is_rejected(tmp_path):
    controller = module()
    with pytest.raises(ValueError, match="still contains truncated"):
        controller.truncated_targets(catalog_fixture(tmp_path, still_truncated=True), tmp_path)


def test_changed_original_evidence_is_rejected(tmp_path):
    controller = module()
    catalog = catalog_fixture(tmp_path)
    with (tmp_path / "old.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="digest changed"):
        controller.truncated_targets(catalog, tmp_path)


def test_missing_full_history_target_is_rejected(tmp_path):
    controller = module()
    catalog = catalog_fixture(tmp_path)
    full = tmp_path / "full.jsonl"
    full.write_text("\n".join(full.read_text().splitlines()[:-1]) + "\n")
    catalog["windows"]["262144"]["data_sha256"] = hashlib.sha256(full.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="target sets differ"):
        controller.truncated_targets(catalog, tmp_path)
