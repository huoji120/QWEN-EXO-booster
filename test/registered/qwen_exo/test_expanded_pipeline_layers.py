"""CPU-only synthetic migration contracts; these are not expanded GPU acceptance."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from qwen_exo_booster import native_pipeline_checkpoint as cp

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/prepare_expanded_pipeline_layers.py"
_SPEC = importlib.util.spec_from_file_location("expanded_pipeline_layers", _SCRIPT)
migration = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(migration)


def _metadata(layers):
    # Interleaving categories forces old positional IDs to move after expansion.
    targets = [f"model.layers.{layer}.{projection}" for projection in
               ("mlp.shared_expert.down_proj", "mlp.experts.0.down_proj", "self_attn.q_proj") for layer in layers]
    shapes = {target + suffix: shape for target in targets for suffix, shape in
              ((".lora_A", [2, 3]), (".lora_B", [3, 2]))}
    return {"schema": "native-mid-lora-attention-gdn-v6-fp32-block8", "identity": {},
            "config": {"first_layer": 16, "last_layer": 31 if max(layers) < 32 else 47},
            "targets": targets, "shapes": shapes, "adapter_dtype": "torch.float32", "weight_reference": "fixture"}


def _rng(rank):
    numpy = np.random.RandomState(900 + rank).get_state()
    return {"torch_cpu": torch.Generator().manual_seed(100 + rank).get_state(),
            "torch_cuda": [], "python": random.Random(200 + rank).getstate(),
            "numpy": (numpy[0], numpy[1].tolist(), *numpy[2:])}


@pytest.fixture
def parent(tmp_path):
    directory = tmp_path / "parent"
    directory.mkdir()
    metadata = _metadata([16, 20, 24, 28])
    names = list(metadata["shapes"])
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1.5e-5, foreach=False, weight_decay=0.)
    group = optimizer.state_dict()["param_groups"][0]
    group["params"] = [100 + index * 2 for index in range(len(names))]
    ids = dict(zip(names, group["params"]))
    routed = {name for name in names if cp._ROUTED.fullmatch(name)}
    progress = {"arm": "self_think_sft", "optimizer_step": 7435, "optimizer_session_step": 7,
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
                   "progress": progress, "training": training, "rng": _rng(rank),
                   "adapter": tensors, "optimizer": {"param_groups": [local], "state": states}}
        cp._durable_write(directory / f"rank-{rank:05d}.pt", lambda stream: torch.save(payload, stream))
    cp.publish_checkpoint(directory, 4)
    return directory, cp._sha256(directory / "COMPLETE.json")


def _migrate(parent, tmp_path, monkeypatch):
    metadata = _metadata([16, 20, 24, 28, 32, 36, 40, 44])
    monkeypatch.setattr(migration, "_expanded_metadata", lambda *_: deepcopy(metadata))
    output = tmp_path / "expanded"
    receipt = migration.prepare(*parent, tmp_path / "profile", output)
    return output, receipt


def test_full_publication_preserves_old_values_rng_cursor_and_remaps_ids(parent, tmp_path, monkeypatch):
    output, receipt = _migrate(parent, tmp_path, monkeypatch)
    report = migration.verify(*parent, tmp_path / "profile", output)
    assert report["verified"] and report["pair_verified"]
    assert report["retained_parameters"] == 24 and report["new_parameters"] == 24
    assert receipt["training_started"] is False and receipt["gpu_validated"] is False
    assert not (output / ".building").exists()
    old, _ = migration._read_committed(*parent)
    new, payloads = migration._read_committed(receipt["distributed_checkpoint"]["directory"],
                                            receipt["distributed_checkpoint"]["complete_sha256"])
    assert new["progress"]["next_sample_index"] == 64
    assert new["progress"]["accepted_indices"] == [0, 2, 3, 63]
    assert new["training"]["order_sha256"] == old["training"]["order_sha256"]
    assert new["global_optimizer_groups"][0]["params"] == list(range(48))
    for rank, payload in enumerate(payloads):
        migration._same(payload["rng"], _rng(rank), "actual rank RNG")
    # The strict native original-pair loader must accept the monolithic binding.
    owned = {name: torch.nn.Parameter(torch.empty_like(value)) for name, value in payloads[0]["adapter"].items()}
    optimizer, state = cp.load_checkpoint_shard(output / "initial.safetensors", output / "initial.training.pt",
        owned, 0, 4, {**new["source"], "adapter_metadata": new["adapter_metadata"], "training": new["training"]})
    assert len(optimizer.param_groups[0]["params"]) == len(owned)
    assert state["progress"]["next_sample_index"] == 64


def _adam_step(value, state, gradient):
    parameter = torch.nn.Parameter(value.clone())
    optimizer = torch.optim.AdamW([parameter], lr=1.5e-5, foreach=False, weight_decay=0.)
    optimizer.state[parameter] = deepcopy(state)
    parameter.grad = gradient.clone()
    optimizer.step()
    return parameter.detach(), optimizer.state[parameter]


def test_old_next_adam_exact_and_new_first_update_age_one(parent, tmp_path, monkeypatch):
    _, receipt = _migrate(parent, tmp_path, monkeypatch)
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
                migration._same(updated, reference, "old next update")
                migration._same(adam, expected, "old next Adam")
            else:
                assert current["step"].item() == 0 and adam["step"].item() == 1
                assert new["progress"]["parameter_step_offsets"][name] == 7
                assert new["progress"]["parameter_birth_steps"][name] == 7
                if cp._ROUTED.fullmatch(name):
                    assert new["progress"]["parameter_inactive_steps"][name] == 0
                if name.endswith(".lora_B"):
                    assert not value.any() and updated.any()


def test_all_physical_shards_hashed_before_any_deserialization(parent, monkeypatch):
    directory, sha = parent
    last = directory / "rank-00003.pt"
    with last.open("ab") as stream:
        stream.write(b"invalid")
    monkeypatch.setattr(torch, "load", lambda *_a, **_k: pytest.fail("Deserialized before checking every shard"))
    with pytest.raises(ValueError, match="rank hash/size"):
        migration._read_committed(directory, sha)


@pytest.mark.parametrize("damage", ["digest", "schema", "ownership"])
def test_invalid_parent_rejected(parent, damage):
    directory, sha = parent
    if damage == "digest":
        sha = "0" * 64
    else:
        path = directory / "COMPLETE.json"
        value = json.loads(path.read_text())
        if damage == "schema":
            value["schema"] = "unsupported"
        else:
            value["rank_parameter_names"][1] = value["rank_parameter_names"][0]
        path.write_text(json.dumps(value), encoding="utf-8")
        sha = cp._sha256(path)
    with pytest.raises(ValueError):
        migration._read_committed(directory, sha)


def test_verifier_rejects_tampered_binding_schema(parent, tmp_path, monkeypatch):
    output, _ = _migrate(parent, tmp_path, monkeypatch)
    state_path = output / "initial.training.pt"
    state = torch.load(state_path, weights_only=True)
    state["schema"] = "unsupported"
    torch.save(state, state_path)
    with pytest.raises(ValueError, match="pair digest mismatch"):
        migration.verify(*parent, tmp_path / "profile", output)


def test_deterministic_initialization_does_not_change_global_rng():
    before = torch.get_rng_state().clone()
    name = "model.layers.32.mlp.experts.0.down_proj.lora_A"
    a = migration._new_tensor(name, [4, 32])
    b = migration._new_tensor(name, [4, 32])
    assert torch.equal(a, b) and torch.equal(before, torch.get_rng_state())
    assert not migration._new_tensor(name.replace("lora_A", "lora_B"), [32, 4]).any()
    assert not torch.equal(a, migration._new_tensor(name.replace("layers.32", "layers.33"), [4, 32]))
