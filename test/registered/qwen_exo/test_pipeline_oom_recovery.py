"""Synthetic CPU-only recovery contracts, not numerical or GPU acceptance."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

from qwen_exo_booster import native_pipeline_checkpoint as cp

_SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
_SPEC = importlib.util.spec_from_file_location("pipeline_oom_recovery", _SCRIPTS / "prepare_pipeline_oom_recovery.py")
migration = importlib.util.module_from_spec(_SPEC)
sys.path.insert(0, str(_SCRIPTS))
try:
    _SPEC.loader.exec_module(migration)
finally:
    sys.path.pop(0)


def _metadata(last):
    targets = [f"model.layers.{layer}.{projection}" for projection in
               ("mlp.shared_expert.down_proj", "mlp.experts.0.down_proj", "self_attn.q_proj")
               for layer in range(16, last + 1, 4)]
    shapes = {target + suffix: shape for target in targets for suffix, shape in
              ((".lora_A", [2, 3]), (".lora_B", [3, 2]))}
    return {"schema": "native-mid-lora-attention-gdn-v6-fp32-block8", "identity": {},
            "config": {"first_layer": 16, "last_layer": last}, "targets": targets, "shapes": shapes,
            "adapter_dtype": "torch.float32", "weight_reference": "synthetic"}


def _rng(rank):
    numpy = np.random.RandomState(900 + rank).get_state()
    return {"torch_cpu": torch.Generator().manual_seed(100 + rank).get_state(), "torch_cuda": [],
            "python": random.Random(200 + rank).getstate(),
            "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:])}


@pytest.fixture
def parent(tmp_path, monkeypatch):
    directory = tmp_path / "parent"
    directory.mkdir()
    metadata = _metadata(47)
    names = list(metadata["shapes"])
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1.5e-5, foreach=False, weight_decay=0.)
    group = optimizer.state_dict()["param_groups"][0]
    group["params"] = [100 + 2 * index for index in range(len(names))]
    ids = dict(zip(names, group["params"]))
    routed = {name for name in names if cp._ROUTED.fullmatch(name)}
    progress = {"arm": "self_think_sft", "optimizer_step": 7441, "optimizer_session_step": 13,
                "next_sample_index": 70, "accepted_indices": [0, 2, 3, 63, 69],
                "parameter_step_offsets": {name: int(name in routed) for name in names},
                "parameter_birth_steps": {name: 0 for name in names},
                "parameter_inactive_steps": {name: 1 for name in routed},
                "dataset_epoch": {"index": 1, "prepared_sha256": "1" * 64, "lineage": []}}
    training = {"config": metadata["config"], "learning_rate": 1.5e-5, "prepared_sha256": "1" * 64,
                "order_sha256": "2" * 64, "seed": 193, "context_query_chunk_size": 128,
                "execution_memory_policy": {"query_chunk_size": 128, "max_sequence_tokens": 250000,
                    "cropping": False, "full_sequence_backward": True, "one_optimizer_step_per_whole_example": True}}
    for rank in range(4):
        owned = [name for name in names if migration.expansion._owner(name) == rank]
        tensors = {name: torch.full(metadata["shapes"][name], (ids[name] + 1) / 1024) for name in owned}
        states = {ids[name]: {"step": torch.tensor(float(13 - int(name in routed))),
                             "exp_avg": torch.full_like(value, .002), "exp_avg_sq": torch.full_like(value, .003)}
                  for name, value in tensors.items()}
        local = deepcopy(group)
        local["params"] = [ids[name] for name in owned]
        payload = {"schema": cp.SHARD_SCHEMA, "rank": rank, "world_size": 4,
                   "source": {"adapter_sha256": "a" * 64, "state_sha256": "b" * 64,
                              "adapter_path": "/old/initial.safetensors", "state_path": "/old/initial.training.pt"},
                   "adapter_metadata": metadata, "global_parameter_names": names,
                   "global_optimizer_groups": [group], "parameter_names": owned,
                   "progress": progress, "training": training, "rng": _rng(rank),
                   "adapter": tensors, "optimizer": {"param_groups": [local], "state": states}}
        cp._durable_write(directory / f"rank-{rank:05d}.pt", lambda stream: torch.save(payload, stream))
    cp.publish_checkpoint(directory, 4)
    # Tiny tensors exercise the real shard/pair protocol without actual model weights.
    monkeypatch.setattr(migration, "_metadata", lambda _old, _profile, last: _metadata(last))
    return directory, cp._sha256(directory / "COMPLETE.json")


@pytest.mark.parametrize("last,chunk", [(47, 64), (47, 32), (43, 128), (39, 64), (35, 32), (31, 32)])
def test_exact_retention_and_no_data_reset(parent, tmp_path, last, chunk):
    before_hashes = {path.name: cp._sha256(path) for path in parent[0].iterdir()}
    output = tmp_path / "recovery"
    receipt = migration.prepare(*parent, tmp_path / "profile", output, chunk, last)
    report = migration.verify(*parent, tmp_path / "profile", output, chunk, last)
    assert report["verified"] and report["pair_verified"]
    assert receipt["training_started"] is False and receipt["numerical_parity_claimed"] is False
    assert not (output / ".building").exists()
    assert before_hashes == {path.name: cp._sha256(path) for path in parent[0].iterdir()}
    old, before = migration.expansion._read_committed(*parent)
    new, after = migration.expansion._read_committed(receipt["distributed_checkpoint"]["directory"],
                                                    receipt["distributed_checkpoint"]["complete_sha256"])
    assert new["progress"]["optimizer_step"] == 7441
    assert new["progress"]["optimizer_session_step"] == 13
    assert new["progress"]["next_sample_index"] == 70
    assert new["progress"]["accepted_indices"] == [0, 2, 3, 63, 69]
    assert new["progress"]["dataset_epoch"] == old["progress"]["dataset_epoch"]
    expected_training = deepcopy(old["training"])
    expected_training["config"]["last_layer"] = last
    expected_training["context_query_chunk_size"] = chunk
    expected_training["execution_memory_policy"]["query_chunk_size"] = chunk
    assert new["training"] == expected_training
    new_ids = dict(zip(new["global_parameter_names"], new["global_optimizer_groups"][0]["params"]))
    old_ids = dict(zip(old["global_parameter_names"], old["global_optimizer_groups"][0]["params"]))
    assert list(new_ids.values()) == list(range(len(new_ids)))
    assert any(old_ids[name] != new_ids[name] for name in new_ids)
    removed = [name for name in old_ids if name not in new_ids]
    assert receipt["removed_parameters"] == len(removed)
    assert receipt["removed_names_sha256"] == hashlib.sha256(json.dumps(removed, separators=(",", ":")).encode()).hexdigest()
    for rank in range(4):
        migration.expansion._same(after[rank]["rng"], before[rank]["rng"], "rank RNG")
        for name in after[rank]["parameter_names"]:
            migration.expansion._same(after[rank]["adapter"][name], before[rank]["adapter"][name], "retained parameter")
            migration.expansion._same(after[rank]["optimizer"]["state"][new_ids[name]],
                                      before[rank]["optimizer"]["state"][old_ids[name]], "retained Adam")
            for key in migration.AGE_MAPS:
                if name in old["progress"][key]:
                    assert new["progress"][key][name] == old["progress"][key][name]
    owned = {name: torch.nn.Parameter(torch.empty_like(value)) for name, value in after[0]["adapter"].items()}
    _, loaded = cp.load_checkpoint_shard(output / "initial.safetensors", output / "initial.training.pt", owned, 0, 4,
        {**new["source"], "adapter_metadata": new["adapter_metadata"], "training": new["training"]})
    assert loaded["progress"]["next_sample_index"] == 70


def test_rejects_increase_after_contraction(parent, tmp_path):
    receipt = migration.prepare(*parent, tmp_path / "profile", tmp_path / "first", 32, 31)
    checkpoint = receipt["distributed_checkpoint"]
    for chunk, last in ((32, 35), (64, 31), (128, 47)):
        output = tmp_path / f"invalid-{chunk}-{last}"
        with pytest.raises(ValueError, match="increase|expansion"):
            migration.prepare(checkpoint["directory"], checkpoint["complete_sha256"], tmp_path / "profile", output, chunk, last)
        assert not output.exists()


@pytest.mark.parametrize("chunk,last", [(128, 47), (16, 47), (64, 32), (True, 47)])
def test_invalid_or_noop_recovery_rejected(parent, tmp_path, chunk, last):
    with pytest.raises(ValueError):
        migration.prepare(*parent, tmp_path / "profile", tmp_path / "invalid", chunk, last)
    assert not (tmp_path / "invalid").exists()


def test_corrupt_parent_rejected_before_deserialization(parent, tmp_path, monkeypatch):
    with (parent[0] / "rank-00003.pt").open("ab") as stream:
        stream.write(b"corrupt")
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("Loaded before verifying every parent shard"))
    with pytest.raises(ValueError, match="rank hash/size"):
        migration.prepare(*parent, tmp_path / "profile", tmp_path / "invalid", 64, 47)
    assert not (tmp_path / "invalid").exists()


def test_receipt_corruption_and_republication_rejected(parent, tmp_path):
    output = tmp_path / "recovery"
    migration.prepare(*parent, tmp_path / "profile", output, 64, 43)
    with pytest.raises(ValueError, match="overwrite"):
        migration.prepare(*parent, tmp_path / "profile", output, 64, 43)
    path = output / "migration-receipt.json"
    receipt = json.loads(path.read_text())
    receipt["next_sample_index"] = 0
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="next_sample_index"):
        migration.verify(*parent, tmp_path / "profile", output, 64, 43)


def test_no_receipt_if_independent_verification_fails(parent, tmp_path, monkeypatch):
    def reject(*_args):
        raise ValueError("verification refused")
    monkeypatch.setattr(migration, "_verify_files", reject)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="verification refused"):
        migration.prepare(*parent, tmp_path / "profile", output, 64, 47)
    assert not (output / "migration-receipt.json").exists()


@pytest.mark.parametrize("last,count", [(31, 49400), (35, 61750), (39, 74100), (43, 86450), (47, 98800)])
def test_runtime_explicit_canonical_counts(last, count):
    from qwen_exo_booster.native_context_model import _context_adapter_shapes
    from qwen_exo_booster.native_mid_lora import MidLoraConfig
    config = MidLoraConfig(first_layer=16, last_layer=last, rank=32, alpha=16,
                          routed_rank=4, routed_alpha=8, attention_rank=16, attention_alpha=16,
                          target_modules=("gate_proj", "up_proj", "down_proj"))
    text = {"num_hidden_layers": 48, "hidden_size": 2560, "hc_count": 4, "num_experts": 512,
            "shared_expert_intermediate_size": 640, "moe_intermediate_size": 640,
            "layer_types": ["linear_attention" if layer % 4 != 3 else "full_attention" for layer in range(48)],
            "num_attention_heads": 20, "num_key_value_heads": 4, "head_dim": 128,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128}
    shapes = _context_adapter_shapes(config, text)
    assert len(shapes) == count
