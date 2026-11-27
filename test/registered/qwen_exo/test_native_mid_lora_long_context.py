"""CPU-only safety and identity gates for opt-in full-context SFT execution."""
from contextlib import nullcontext
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_exo_booster import native_mid_lora as native
from qwen_exo_booster import native_mid_lora_experiment as experiment
from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture


def full_config():
    return native.MidLoraConfig(first_layer=16, last_layer=31, rank=32, alpha=16.,
        target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4, routed_alpha=8.)


def test_canonical_full_v5_config_loaded_without_execution_rewrite(tmp_path):
    config = full_config()
    path = tmp_path / "config-only-fixture.safetensors"
    # This fixture tests metadata parsing only; real loading separately validates
    # every target, base identity, tensor name, shape, dtype and value.
    metadata = {"schema": "native-mid-lora-shared-routed-v5-fp32-block8", "config": config.to_dict()}
    save_file({"fixture": torch.zeros(1)}, path, metadata={"native_mid_lora": json.dumps(metadata)})
    loaded = experiment._long_context_adapter_config(path)
    assert loaded == config
    assert loaded.checkpoint_group_size == 1
    assert not loaded.offload_checkpoints
    metadata["schema"] = "wrong-schema"
    wrong = tmp_path / "wrong.safetensors"
    save_file({"fixture": torch.zeros(1)}, wrong, metadata={"native_mid_lora": json.dumps(metadata)})
    with pytest.raises(ValueError):
        experiment._long_context_adapter_config(wrong)


@pytest.mark.parametrize("override", [
    {"device": "cpu"}, {"mode": "capacity"}, {"precomputed_think": None},
    {"precomputed_think_source": None}, {"initial_adapter": None},
    {"resume_training_state": None}, {"heldout_limit": 1},
    {"fixed_loss_diagnostic_limit": 1}, {"fixed_loss_interval_seconds": 60},
    {"arms": ("ordinary_sft",)},
    {"query_chunk_size": 0}, {"execution_checkpoint_group_size": 17},
])
def test_long_context_invalid_modes_fail_before_assets_or_cuda(monkeypatch, override):
    def forbidden(_path):
        raise AssertionError("must reject invalid mode before opening assets")

    monkeypatch.setattr(experiment, "_long_context_adapter_config", forbidden)
    kwargs = dict(profile="unused", output="unused", mode="experiment", long_context=True,
        device="cuda:0", authorize_gpu=True, authorize_training=True,
        precomputed_think="unused-cache", precomputed_think_source="unused-data",
        initial_adapter="unused-adapter", resume_training_state="unused-state",
        arms=("self_think_sft",), heldout_limit=0)
    kwargs.update(override)
    with pytest.raises(ValueError):
        experiment.run_experiment(**kwargs)


@pytest.mark.parametrize("override", [
    {"query_chunk_size": 64}, {"execution_checkpoint_group_size": 4},
    {"offload_checkpoints_runtime": True},
])
def test_runtime_controls_require_explicit_long_context(override):
    with pytest.raises(ValueError):
        experiment.run_experiment(profile="unused", output="unused", mode="experiment", **override)


def test_assembled_full_sequence_limit_never_crops():
    ids = [3] * 131072
    labels = [-100] * 131071 + [3]
    assembled = {"input_ids": ids, "labels": labels}
    assert experiment._validate_assembled_context(assembled, 131072) == 131072
    with pytest.raises(ValueError):
        experiment._validate_assembled_context(assembled, 32768)
    assert len(ids) == len(labels) == 131072
    with pytest.raises(ValueError):
        experiment._validate_assembled_context({"input_ids": ids, "labels": labels[:-1]}, 131072)


def test_real_tiny_runtime_policy_preserves_config_and_saved_identity(tmp_path):
    with _tiny_native_ple_fixture() as (_, model, _, _, _):
        model.requires_grad_(False)
        config = native.MidLoraConfig(first_layer=1, last_layer=1, rank=32, alpha=16.,
            target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4, routed_alpha=8.)
        suffix = native.build_persistent_mid_lora(model, config)
        try:
            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            state = native.collect_prefix(model, ids, first_layer=1)
            before = tmp_path / "before.safetensors"
            suffix.save_adapter(before)
            canonical_metadata = suffix._adapter_metadata()
            suffix._execution_checkpoint_group_size = 2
            suffix._execution_offload_checkpoints = True
            loss = suffix.loss(state, torch.tensor([[-100, -100, 3, 4]], dtype=torch.long))
            loss.backward()
            assert suffix.config is config
            assert suffix._adapter_metadata() == canonical_metadata
            after = tmp_path / "after.safetensors"
            suffix.save_adapter(after)
            with safe_open(before, framework="pt") as first, safe_open(after, framework="pt") as second:
                assert first.metadata() == second.metadata()
                assert set(first.keys()) == set(second.keys())
                assert all(torch.equal(first.get_tensor(name), second.get_tensor(name)) for name in first.keys())
            suffix.load_adapter(before)
            assert suffix.config is config
            assert suffix._adapter_metadata() == canonical_metadata
            parameters = list(suffix.adapter_parameters())
            optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0., foreach=False)
            experiment._initialize_optimizer_states(optimizer)
            names = list(suffix._adapter_tensors())
            offsets = dict.fromkeys(names, 0)
            inactive = dict.fromkeys(suffix.optional_parameter_names(), 0)
            optimizer.step()
            experiment._advance_inactive_offsets(suffix, offsets, inactive)
            stepped = tmp_path / "stepped.safetensors"
            suffix.save_adapter(stepped)
            companion = tmp_path / "stepped.training.pt"
            experiment._save_training_state(companion, optimizer=optimizer,
                adapter_path=stepped, parameter_names=names,
                progress={"arm": "self_think_sft", "optimizer_step": 1,
                          "optimizer_session_step": 1, "next_sample_index": 1,
                          "parameter_step_offsets": offsets,
                          "parameter_birth_steps": dict.fromkeys(names, 0),
                          "parameter_inactive_steps": inactive},
                training={"config": config.to_dict(), "learning_rate": 1e-5})
            saved = experiment._load_training_state(companion, adapter_path=stepped,
                expected_training={"config": config.to_dict(), "learning_rate": 1e-5},
                optimizer_step=1, next_sample_index=1)
            restored = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=0., foreach=False)
            assert experiment._restore_training_state(saved, restored, names) == 1
            assert saved["training"]["config"] == canonical_metadata["config"]
            assert saved["training"]["config"]["checkpoint_group_size"] == 1
            assert saved["training"]["config"]["offload_checkpoints"] is False
            suffix._execution_checkpoint_group_size = 0
            with pytest.raises(ValueError):
                suffix.forward_hidden(state)
        finally:
            suffix.close()
