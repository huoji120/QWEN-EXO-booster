"""CPU checkpoint migration preserves old Adam trajectories and births new leaves."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from qwen_exo_booster import native_mid_lora_experiment as exp
from qwen_exo_booster.native_mid_lora import MidLoraConfig, build_persistent_mid_lora
from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture

_SPEC = importlib.util.spec_from_file_location(
    "prepare_attention_mid_lora", Path(__file__).resolve().parents[3]
    / "scripts" / "qwen_exo" / "prepare_attention_mid_lora.py")
migration = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(migration)


@pytest.mark.parametrize("script", ["prepare_attention_mid_lora", "prepare_expanded_mid_lora",
                                  "prepare_routed_mid_lora"])
@pytest.mark.parametrize("destination", ["root", "child", "relative"])
def test_migration_rejects_source_tree_output_before_parent_access(tmp_path, monkeypatch,
                                                                 script, destination):
    repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(script, repo / "scripts" / "qwen_exo" / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.chdir(repo)
    output = {"root": repo, "child": repo / "data" / tmp_path.name,
              "relative": Path("data") / tmp_path.name}[destination]
    # Missing external sources prevent writes even if a migration loses its guard.
    with pytest.raises(ValueError, match="Private migration output.*outside the source tree"):
        if script == "prepare_routed_mid_lora":
            module.prepare(tmp_path / "missing-receipt.json", output)
        elif script == "prepare_expanded_mid_lora":
            module.prepare(tmp_path / "missing.safetensors", tmp_path / "missing.training.pt", output,
                           adapter_sha256="a" * 64, state_sha256="b" * 64)
        else:
            module.prepare(tmp_path / "missing.safetensors", tmp_path / "missing.training.pt", output)


def _optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=1.5e-5, betas=(.9, .999), eps=1e-8,
                             weight_decay=0., foreach=False)


def _update(parameters, optimizer, skip=None):
    optimizer.zero_grad(set_to_none=True)
    loss = sum((value.square().sum() + value.sum() / 31)
               for name, value in parameters.items() if name != skip)
    loss.backward()
    optimizer.step()


@pytest.fixture
def parent(tmp_path):
    with _tiny_native_ple_fixture() as (profile, model, _, _, _):
        model.requires_grad_(False)
        config = MidLoraConfig(first_layer=1, last_layer=2, rank=32, alpha=16.,
            target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4, routed_alpha=8.)
        suffix = build_persistent_mid_lora(model, config)
        try:
            parameters = suffix._adapter_tensors()
            optimizer = _optimizer(list(parameters.values()))
            exp._initialize_optimizer_states(optimizer)
            skipped = sorted(suffix.optional_parameter_names())[0]
            _update(parameters, optimizer)
            _update(parameters, optimizer, skip=skipped)
            offsets = dict.fromkeys(parameters, 0)
            offsets[skipped] = 1
            inactive = dict.fromkeys(suffix.optional_parameter_names(), 0)
            inactive[skipped] = 1
            adapter, companion = tmp_path / "parent.safetensors", tmp_path / "parent.training.pt"
            suffix.save_adapter(adapter)
            progress = {"arm": "self_think_sft", "optimizer_step": 6458,
                "optimizer_session_step": 2, "next_sample_index": 132,
                "accepted_example_indices": [440, 3, 440], "parameter_step_offsets": offsets,
                "parameter_birth_steps": dict.fromkeys(parameters, 0),
                "parameter_inactive_steps": inactive,
                "dataset_epoch": {"index": 3, "prepared_sha256": "a" * 64, "lineage": []}}
            training = {"profile": str(profile), "config": config.to_dict(),
                "learning_rate": 1.5e-5, "prepared_sha256": "a" * 64,
                "precomputed_think_manifest_sha256": "b" * 64, "seed": 8}
            exp._save_training_state(companion, optimizer=optimizer, adapter_path=adapter,
                parameter_names=list(parameters), progress=progress, training=training)
            state = torch.load(companion, map_location="cpu", weights_only=True)
            # Real CUDA RNG bytes cannot be interpreted on CPU. Preserve opaque
            # bytes and do not consult or restore the local machine's GPUs.
            state["rng"]["torch_cuda"] = [torch.arange(128, dtype=torch.uint8)]
            state["expansion_provenance"] = {"parent_step": 4829, "historical": True}
            # IDs need not be consecutive: no migration renumbering is allowed.
            ids = state["optimizer"]["param_groups"][0]["params"]
            remap = {old: 3 * old + 7 for old in ids}
            state["optimizer"]["state"] = {remap[k]: v for k, v in state["optimizer"]["state"].items()}
            state["optimizer"]["param_groups"][0]["params"] = [remap[k] for k in ids]
            torch.save(state, companion)
            yield adapter, companion, state
        finally:
            suffix.close()


def test_migration_exact_preservation_and_next_update(parent, tmp_path):
    adapter, companion, before = parent
    parent_hashes = migration.sha256(adapter), migration.sha256(companion)
    _, old_metadata, old_tensors = migration._read_adapter(adapter)
    cpu_rng, python_rng, numpy_rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
    receipt = migration.prepare(adapter, companion, tmp_path / "expanded")
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert random.getstate() == python_rng
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == numpy_rng[0] and np.array_equal(actual_numpy[1], numpy_rng[1])
    assert actual_numpy[2:] == numpy_rng[2:]
    assert not torch.cuda.is_initialized()
    assert parent_hashes == (migration.sha256(adapter), migration.sha256(companion))
    migrated = torch.load(receipt["training_state"], map_location="cpu", weights_only=True)
    _, metadata, tensors = migration._read_adapter(receipt["adapter"])
    old_names = before["parameter_names"]
    new_names = migrated["parameter_names"][len(old_names):]
    assert migrated["parameter_names"][:len(old_names)] == old_names
    assert metadata["targets"][:len(old_metadata["targets"])] == old_metadata["targets"]
    assert metadata["schema"] == migration.OUTPUT_SCHEMA
    assert len(new_names) == 2 * (5 + 4)  # One GDN layer and one sparse-attention layer.
    assert receipt["exact_roundtrip"] and not receipt["epoch_restart"]
    assert receipt["adapter_sha256"] == migration.sha256(receipt["adapter"])
    assert receipt["training_state_sha256"] == migration.sha256(receipt["training_state"])
    assert json.loads((tmp_path / "expanded" / "receipt.json").read_text()) == receipt
    assert migration._exact(before["rng"], migrated["rng"])
    assert migration._exact(before["expansion_provenance"], migrated["expansion_provenance"])
    for key, value in before["training"].items():
        if key != "config":
            assert migration._exact(value, migrated["training"][key])
    for key, value in before["progress"].items():
        if key in ("parameter_step_offsets", "parameter_birth_steps"):
            assert all(migrated["progress"][key][name] == age for name, age in value.items())
        else:
            assert migration._exact(value, migrated["progress"][key])
    old_ids = before["optimizer"]["param_groups"][0]["params"]
    new_ids = migrated["optimizer"]["param_groups"][0]["params"]
    assert new_ids[:len(old_ids)] == old_ids
    for name, identifier in zip(old_names, old_ids):
        assert migration._exact(old_tensors[name], tensors[name])
        assert migration._exact(before["optimizer"]["state"][identifier], migrated["optimizer"]["state"][identifier])
    for name, identifier in zip(new_names, new_ids[len(old_ids):]):
        item = migrated["optimizer"]["state"][identifier]
        assert item["step"].item() == 0
        assert not item["exp_avg"].any() and not item["exp_avg_sq"].any()
        assert migrated["progress"]["parameter_step_offsets"][name] == 2
        assert migrated["progress"]["parameter_birth_steps"][name] == 2
        assert name not in migrated["progress"]["parameter_inactive_steps"]
        if name.endswith(".lora_B"):
            assert not tensors[name].any()
        else:
            assert tensors[name].abs().sum() > 0
    # Load through real AdamW and take the same differentiable next update:
    # adding leaves must not alter any old tensor, moment, or parameter age.
    old_parameters = {name: torch.nn.Parameter(old_tensors[name].clone()) for name in old_names}
    new_parameters = {name: torch.nn.Parameter(tensors[name].clone()) for name in migrated["parameter_names"]}
    old_optimizer, new_optimizer = _optimizer(list(old_parameters.values())), _optimizer(list(new_parameters.values()))
    old_optimizer.load_state_dict(deepcopy(before["optimizer"]))
    new_optimizer.load_state_dict(deepcopy(migrated["optimizer"]))
    _update(old_parameters, old_optimizer)
    _update(new_parameters, new_optimizer)
    for name in old_names:
        assert torch.equal(old_parameters[name], new_parameters[name])
        assert migration._exact(old_optimizer.state[old_parameters[name]], new_optimizer.state[new_parameters[name]])
    for name in new_names:
        assert new_optimizer.state[new_parameters[name]]["step"].item() == 1
        assert new_optimizer.state[new_parameters[name]]["exp_avg"].abs().sum() > 0
    with pytest.raises(FileExistsError):
        migration.prepare(adapter, companion, tmp_path / "expanded")


def test_migration_deterministic_new_parameters(parent, tmp_path):
    adapter, companion, _ = parent
    first = migration.prepare(adapter, companion, tmp_path / "one")
    torch.manual_seed(819)
    second = migration.prepare(adapter, companion, tmp_path / "two")
    assert first["adapter_sha256"] == second["adapter_sha256"]
    assert migration._exact(migration._read_adapter(first["adapter"])[2],
                            migration._read_adapter(second["adapter"])[2])


@pytest.mark.parametrize("defect", ["sha", "schema", "order", "shape", "nonfinite",
    "moment", "variance", "age", "birth", "inactive", "rng", "profile", "cursor", "data_sha", "lr"])
def test_migration_rejects_invalid_parent_without_output(parent, tmp_path, defect):
    adapter, companion, state = parent
    envelope, metadata, tensors = migration._read_adapter(adapter)
    first = state["parameter_names"][0]
    identifier = state["optimizer"]["param_groups"][0]["params"][0]
    adapter_changed = False
    if defect == "sha":
        state["adapter_sha256"] = "0" * 64
    elif defect == "schema":
        metadata["schema"] = migration.OUTPUT_SCHEMA
        adapter_changed = True
    elif defect == "order":
        state["parameter_names"] = list(reversed(state["parameter_names"]))
    elif defect == "shape":
        tensors[first] = tensors[first][:-1].clone()
        adapter_changed = True
    elif defect == "nonfinite":
        tensors[first][0, 0] = float("nan")
        adapter_changed = True
    elif defect == "moment":
        state["optimizer"]["state"][identifier]["exp_avg"][0, 0] = float("inf")
    elif defect == "variance":
        state["optimizer"]["state"][identifier]["exp_avg_sq"][0, 0] = -1
    elif defect == "age":
        state["optimizer"]["state"][identifier]["step"] += 1
    elif defect == "birth":
        state["progress"]["parameter_birth_steps"][first] += 1
    elif defect == "inactive":
        skipped = next(iter(state["progress"]["parameter_inactive_steps"]))
        state["progress"]["parameter_inactive_steps"][skipped] += 1
    elif defect == "rng":
        state["rng"]["torch_cpu"] = torch.zeros(1, dtype=torch.uint8)
    elif defect == "profile":
        metadata["identity"]["model_config_sha256"] = "0" * 64
        adapter_changed = True
    elif defect == "cursor":
        state["progress"]["next_sample_index"] = 0
    elif defect == "data_sha":
        state["training"]["prepared_sha256"] = "not-a-sha"
    elif defect == "lr":
        state["training"]["learning_rate"] = 2e-5
    if adapter_changed:
        envelope["native_mid_lora"] = json.dumps(metadata, sort_keys=True)
        save_file(tensors, str(adapter), metadata=envelope)
        state["adapter_sha256"] = migration.sha256(adapter)
    torch.save(state, companion)
    with pytest.raises((ValueError, RuntimeError)):
        migration.prepare(adapter, companion, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()
