"""CPU synthetic rank migration contracts; never substitutes for full-model gates."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from qwen_exo_booster import native_pipeline_checkpoint as cp
from qwen_exo_booster.native_routed_lora_geometry import ROUTED_BLOCK_SCHEMA, expand_routed_targets, split_routed_target

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/prepare_pipeline_routed_rank.py"
_SPEC = importlib.util.spec_from_file_location("pipeline_routed_rank_migration", _SCRIPT)
migration = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(migration)


def _metadata(rank=4):
    bases = [f"model.layers.{layer}.{projection}" for layer in (16, 20, 24, 28) for projection in
             ("mlp.shared_expert.down_proj", "mlp.experts.0.down_proj", "self_attn.q_proj")]
    targets = [target for base in bases for target in
               (expand_routed_targets(base, rank) if split_routed_target(base) else (base,))]
    shapes = {target + suffix: shape for target in targets for suffix, shape in
              ((".lora_A", [4, 3]), (".lora_B", [3, 4]))}
    return {"schema": ROUTED_BLOCK_SCHEMA if rank != 4 else "native-mid-lora-attention-gdn-v6-fp32-block8",
            "identity": {}, "config": {"first_layer": 16, "last_layer": 47, "routed_rank": rank, "routed_alpha": rank * 2},
            "targets": targets, "shapes": shapes, "adapter_dtype": "torch.float32", "weight_reference": "fixture"}


def _rng(rank):
    numpy = np.random.RandomState(900 + rank).get_state()
    return {"torch_cpu": torch.Generator().manual_seed(100 + rank).get_state(), "torch_cuda": [],
            "python": random.Random(200 + rank).getstate(),
            "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:])}


@pytest.fixture
def parent(tmp_path):
    directory = tmp_path / "parent"
    directory.mkdir()
    metadata = _metadata()
    names = list(metadata["shapes"])
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1.5e-5, foreach=False, weight_decay=0.)
    group = optimizer.state_dict()["param_groups"][0]
    group["params"] = [100 + 2 * index for index in range(len(names))]
    ids = dict(zip(names, group["params"]))
    routed = {name for name in names if cp._ROUTED.fullmatch(name)}
    progress = {"arm": "self_think_sft", "optimizer_step": 8069, "optimizer_session_step": 7,
                "next_sample_index": 64, "accepted_indices": [0, 2, 3, 63],
                "parameter_step_offsets": {name: int(name in routed) for name in names},
                "parameter_birth_steps": {name: 0 for name in names},
                "parameter_inactive_steps": {name: 1 for name in routed}}
    training = {"config": metadata["config"], "learning_rate": 1.5e-5,
                "prepared_sha256": "1" * 64, "order_sha256": "2" * 64, "seed": 193}
    for rank in range(4):
        owned = [name for name in names if migration._owner(name) == rank]
        tensors = {name: torch.full(metadata["shapes"][name], (ids[name] + 1) / 1024) for name in owned}
        states = {ids[name]: {"step": torch.tensor(float(7 - int(name in routed))),
                             "exp_avg": torch.full_like(value, .002), "exp_avg_sq": torch.full_like(value, .003)}
                  for name, value in tensors.items()}
        local = deepcopy(group)
        local["params"] = [ids[name] for name in owned]
        payload = {"schema": cp.SHARD_SCHEMA, "rank": rank, "world_size": 4,
                   "source": {"adapter_sha256": "a" * 64, "state_sha256": "b" * 64,
                              "adapter_path": "/old/initial.safetensors", "state_path": "/old/initial.training.pt"},
                   "adapter_metadata": metadata, "global_parameter_names": names,
                   "global_optimizer_groups": [group], "parameter_names": owned,
                   "progress": progress, "training": training, "rng": _rng(rank), "adapter": tensors,
                   "optimizer": {"param_groups": [local], "state": states}}
        cp._durable_write(directory / f"rank-{rank:05d}.pt", lambda stream: torch.save(payload, stream))
    cp.publish_checkpoint(directory, 4)
    return directory, cp._sha256(directory / "COMPLETE.json")


def _migrate(parent, tmp_path, monkeypatch, rank):
    monkeypatch.setattr(migration, "_expanded_metadata", lambda _m, _p, r: deepcopy(_metadata(r)))
    output = tmp_path / f"rank{rank}"
    return output, migration.prepare(*parent, tmp_path / "profile", output, rank)


@pytest.mark.parametrize("rank", [8, 16])
def test_full_roundtrip_preserves_bits_ages_rng_and_binding(parent, tmp_path, monkeypatch, rank):
    output, receipt = _migrate(parent, tmp_path, monkeypatch, rank)
    report = migration.verify(*parent, tmp_path / "profile", output, rank)
    assert all(report[key] for key in ("verified", "pair_verified", "old_tensors_bitwise", "old_adam_bitwise",
                                       "old_ages_identical", "rank_rng_bitwise", "progress_preserved"))
    assert report["retained_parameters"] == 24
    assert report["new_parameters"] == 8 * (rank // 4 - 1)
    assert receipt["routed_rank"] == rank and receipt["routed_alpha"] == rank * 2
    assert not receipt["training_started"] and not receipt["gpu_validated"]
    assert not (output / ".building").exists()
    with (output / "initial.safetensors").open("rb") as stream:
        assert int.from_bytes(stream.read(8), "little") <= receipt["safetensors_header_bytes_upper_bound"]
    manifest, payloads = migration._read_committed(receipt["distributed_checkpoint"]["directory"],
                                                  receipt["distributed_checkpoint"]["complete_sha256"])
    assert manifest["progress"]["next_sample_index"] == 64
    assert manifest["training"]["order_sha256"] == "2" * 64
    assert manifest["global_optimizer_groups"][0]["params"] == list(range(report["total_parameters"]))
    for index, payload in enumerate(payloads):
        migration._same(payload["rng"], _rng(index), "rank RNG")
    owned = {name: torch.nn.Parameter(torch.empty_like(value)) for name, value in payloads[0]["adapter"].items()}
    optimizer, state = cp.load_checkpoint_shard(output / "initial.safetensors", output / "initial.training.pt",
        owned, 0, 4, {**manifest["source"], "adapter_metadata": manifest["adapter_metadata"], "training": manifest["training"]})
    assert len(optimizer.param_groups[0]["params"]) == len(owned)
    assert state["progress"]["next_sample_index"] == 64


def _adam_step(value, state, gradient):
    parameter = torch.nn.Parameter(value.clone())
    optimizer = torch.optim.AdamW([parameter], lr=1.5e-5, foreach=False, weight_decay=0.)
    optimizer.state[parameter] = deepcopy(state)
    parameter.grad = gradient.clone()
    optimizer.step()
    return parameter.detach(), optimizer.state[parameter]


def test_identical_old_gradient_next_update_and_new_step_one(parent, tmp_path, monkeypatch):
    # This tests state preservation ONLY. Full-joint gradients/global clipping may
    # legitimately differ once the new parameters contribute to the clipping norm.
    _, receipt = _migrate(parent, tmp_path, monkeypatch, 16)
    old, before = migration._read_committed(*parent)
    new, after = migration._read_committed(receipt["distributed_checkpoint"]["directory"],
                                         receipt["distributed_checkpoint"]["complete_sha256"])
    old_ids = dict(zip(old["global_parameter_names"], old["global_optimizer_groups"][0]["params"]))
    new_ids = dict(zip(new["global_parameter_names"], new["global_optimizer_groups"][0]["params"]))
    for rank in range(4):
        for name, value in after[rank]["adapter"].items():
            gradient = torch.full_like(value, .125)
            current = after[rank]["optimizer"]["state"][new_ids[name]]
            updated, adam = _adam_step(value, current, gradient)
            if name in old_ids:
                reference, expected = _adam_step(before[rank]["adapter"][name],
                    before[rank]["optimizer"]["state"][old_ids[name]], gradient)
                migration._same(updated, reference, "identical gradient old next update")
                migration._same(adam, expected, "identical gradient old next Adam")
            else:
                assert current["step"].item() == 0 and adam["step"].item() == 1
                assert new["progress"]["parameter_step_offsets"][name] == 7
                assert new["progress"]["parameter_birth_steps"][name] == 7
                assert new["progress"]["parameter_inactive_steps"][name] == 0
                if name.endswith(".lora_B"):
                    assert not value.any() and updated.any()


def test_zero_new_B_preserves_forward_and_receives_gradient():
    target = "model.layers.16.mlp.experts.0.down_proj"
    x = torch.arange(15, dtype=torch.float32).reshape(5, 3) / 7
    original = (x @ torch.ones(4, 3).T) @ torch.ones(3, 4).T
    expanded = original.clone()
    new_b = []
    for block in expand_routed_targets(target, 16)[1:]:
        a = migration._new_tensor(block + ".lora_A", [4, 3])
        b = migration._new_tensor(block + ".lora_B", [3, 4]).requires_grad_()
        expanded = expanded + (x @ a.T) @ b.T
        new_b.append(b)
    migration._same(expanded, original, "zero B forward")
    expanded.sum().backward()
    assert all(torch.isfinite(b.grad).all() and b.grad.any() for b in new_b)


def test_seed_is_domain_separated_per_name_without_global_rng():
    before = torch.get_rng_state().clone()
    name = "model.layers.16.mlp.experts.0.down_proj.rank_blocks.1.lora_A"
    a = migration._new_tensor(name, [4, 32])
    assert torch.equal(a, migration._new_tensor(name, [4, 32]))
    assert not torch.equal(a, migration._new_tensor(name.replace("blocks.1", "blocks.2"), [4, 32]))
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("damage", ["rank", "alpha", "missing_block", "shape", "schema", "bad_name", "order"])
def test_v7_metadata_rejects_malformed_geometry(damage):
    metadata = _metadata(16)
    if damage == "rank":
        metadata["config"]["routed_rank"] = 12
    elif damage == "alpha":
        metadata["config"]["routed_alpha"] = 16
    elif damage == "missing_block":
        metadata["targets"].remove(next(t for t in metadata["targets"] if ".rank_blocks.2" in t))
        metadata["shapes"] = {k: v for k, v in metadata["shapes"].items() if ".rank_blocks.2" not in k}
    elif damage == "shape":
        metadata["shapes"][next(k for k in metadata["shapes"] if ".rank_blocks.1.lora_A" in k)] = [8, 3]
    elif damage == "schema":
        metadata["schema"] = "native-mid-lora-attention-gdn-v6-fp32-block8"
    elif damage == "bad_name":
        metadata["targets"] = [t.replace("rank_blocks.1", "rank_blocks.9") for t in metadata["targets"]]
        metadata["shapes"] = {k.replace("rank_blocks.1", "rank_blocks.9"): v for k, v in metadata["shapes"].items()}
    else:
        metadata["targets"].reverse()
    names = [target + suffix for target in metadata["targets"] for suffix in (".lora_A", ".lora_B")]
    with pytest.raises(ValueError):
        cp._validate_metadata(metadata, names)


def test_new_block_age_maps_are_required(parent):
    old, _ = migration._read_committed(*parent)
    names, progress, training, _ = migration._expanded_contract(old, _metadata(8))
    new_name = next(name for name in names if ".rank_blocks." in name)
    del progress["parameter_inactive_steps"][new_name]
    with pytest.raises(ValueError, match="age maps"):
        cp._validate_progress(progress, names, training)


def test_extra_block_cannot_move_away_from_base_owner(parent):
    old, parents = migration._read_committed(*parent)
    metadata = _metadata(8)
    expanded = migration._expand_owner(parents[0], old, metadata, migration._expanded_contract(old, metadata))
    base = next(name for name in expanded["parameter_names"] if ".mlp.experts." in name and ".rank_blocks." not in name)
    expanded["parameter_names"].remove(base)
    del expanded["adapter"][base]
    with pytest.raises(ValueError, match="base owner"):
        cp._validate_shard(expanded)


def test_training_config_cannot_disagree_with_v7_metadata(parent):
    old, parents = migration._read_committed(*parent)
    metadata = _metadata(8)
    expanded = migration._expand_owner(parents[0], old, metadata, migration._expanded_contract(old, metadata))
    expanded["training"]["config"]["routed_rank"] = 4
    with pytest.raises(ValueError, match="training/adapter config"):
        cp._validate_shard(expanded)


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_all_shards_checked_before_deserialization_no_older_fallback(parent, monkeypatch, damage):
    directory, sha = parent
    last = directory / "rank-00003.pt"
    if damage == "missing":
        last.unlink()
    else:
        with last.open("ab") as stream:
            stream.write(b"invalid")
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("Deserialized before validating every physical shard"))
    with pytest.raises((ValueError, FileNotFoundError)):
        migration._read_committed(directory, sha)


def test_owner_overlap_rejected(parent):
    directory, _ = parent
    complete = directory / "COMPLETE.json"
    manifest = json.loads(complete.read_text())
    manifest["rank_parameter_names"][1] = manifest["rank_parameter_names"][0]
    complete.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="ownership"):
        migration._read_committed(directory, cp._sha256(complete))


def test_failure_never_publishes_receipt_or_overwrites_output(parent, tmp_path, monkeypatch):
    monkeypatch.setattr(migration, "_expanded_metadata", lambda _m, _p, r: _metadata(r))
    def fail(*_args):
        raise RuntimeError("injected write failure")
    monkeypatch.setattr(migration, "_expand_owner", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="injected"):
        migration.prepare(*parent, tmp_path / "profile", output, 8)
    assert not (output / "migration-receipt.json").exists()
    with pytest.raises(ValueError, match="overwrite"):
        migration.prepare(*parent, tmp_path / "profile", output, 8)


def test_oversized_safetensors_header_fails_before_output(parent, tmp_path, monkeypatch):
    monkeypatch.setattr(migration, "_expanded_metadata", lambda _m, _p, r: _metadata(r))
    monkeypatch.setattr(migration, "_safetensors_header_bytes", lambda _: 100_000_000)
    output = tmp_path / "too-large"
    with pytest.raises(ValueError, match="header limit"):
        migration.prepare(*parent, tmp_path / "profile", output, 16)
    assert not output.exists()


def test_verifier_rejects_modified_receipt_and_pair(parent, tmp_path, monkeypatch):
    output, receipt = _migrate(parent, tmp_path, monkeypatch, 8)
    path = output / "migration-receipt.json"
    receipt["optimizer_session_step"] += 1
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt/optimizer_session_step"):
        migration.verify(*parent, tmp_path / "profile", output, 8)
    receipt["optimizer_session_step"] -= 1
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with (output / "initial.training.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="pair digest mismatch"):
        migration.verify(*parent, tmp_path / "profile", output, 8)
