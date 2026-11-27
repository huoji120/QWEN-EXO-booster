"""Behavioral contracts for v6 native Attention/GDN adapters; CPU only."""
from __future__ import annotations

from dataclasses import replace
import json
import math

import pytest
import torch
from torch.nn import functional as F

from qwen_exo_booster.native_attention_lora_geometry import (
    ATTENTION_LORA_SCHEMA, attention_projection_seed,
    attention_projection_shapes, attention_projection_targets,
)
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, SharedProjectionLoRA, _targets, build_persistent_mid_lora,
    collect_prefix, verify_tiny_mid_lora_backward,
)


def expanded_config(**changes):
    return replace(MidLoraConfig(rank=32, target_modules=("gate_proj", "up_proj", "down_proj"),
                                 routed_rank=4, attention_rank=16), **changes)


def test_attention_geometry_and_append_only_order():
    config = expanded_config(first_layer=0, last_layer=1)
    text = dict(layer_types=["linear_attention", "qwen_sparse_attention"], hidden_size=16,
                head_dim=8, num_attention_heads=2, num_key_value_heads=1,
                linear_num_key_heads=1, linear_key_head_dim=8,
                linear_num_value_heads=2, linear_value_head_dim=8)
    shapes = attention_projection_shapes(config, text)
    targets = attention_projection_targets(config.to_dict(), text["layer_types"])
    assert list(shapes) == targets
    assert list(shapes.values()) == [(32, 16), (16, 16), (2, 16), (2, 16), (16, 16),
                                     (32, 16), (8, 16), (8, 16), (16, 16)]
    legacy = replace(config, attention_rank=0)
    old_targets = _targets(legacy, 3)
    assert _targets(config, 3, text["layer_types"]) == old_targets + targets
    assert "attention_rank" not in legacy.to_dict()
    assert "attention_alpha" not in legacy.to_dict()
    assert attention_projection_shapes(legacy, {}) == {}
    with pytest.raises(ValueError, match="layer_type"):
        attention_projection_targets(config, ["linear_attention", "unknown_attention"])
    with pytest.raises(ValueError, match="geometry"):
        attention_projection_shapes(config, {**text, "head_dim": 0})


@pytest.mark.parametrize("changes", [dict(attention_rank=8), dict(attention_rank=True),
                                      dict(attention_alpha=8.), dict(attention_alpha=float("nan")),
                                      dict(routed_rank=0), dict(alpha=8.)])
def test_expansion_rejects_noncanonical_configuration(changes):
    with pytest.raises(ValueError, match="attention"):
        expanded_config(**changes).validate(48)


def test_rank16_projection_zero_delta_determinism_and_native_weight_compatibility():
    config = expanded_config()
    base = torch.nn.Linear(11, 7, bias=True, dtype=torch.bfloat16).requires_grad_(False)
    name = "model.layers.16.linear_attn.in_proj_z"
    state = torch.get_rng_state().clone()
    adapter = SharedProjectionLoRA(base, config, target_name=name)
    assert torch.equal(torch.get_rng_state(), state)
    second = SharedProjectionLoRA(base, config, target_name=name)
    assert torch.equal(adapter.lora_A, second.lora_A)
    generator = torch.Generator(device="cpu").manual_seed(attention_projection_seed(name))
    expected_a = torch.empty_like(adapter.lora_A)
    torch.nn.init.kaiming_uniform_(expected_a, a=math.sqrt(5), generator=generator)
    assert torch.equal(adapter.lora_A, expected_a)
    assert adapter.weight is base.weight and adapter.bias is base.bias
    assert (adapter.in_features, adapter.out_features) == (11, 7)
    inputs = torch.randn(2, 3, 11, dtype=torch.bfloat16, requires_grad=True)
    assert torch.equal(adapter(inputs), base(inputs))
    adapter(inputs).float().square().sum().backward()
    assert torch.count_nonzero(adapter.lora_A.grad) == 0
    assert torch.count_nonzero(adapter.lora_B.grad) > 0
    assert torch.isfinite(inputs.grad).all() and inputs.grad.any()
    assert base.weight.grad is None and base.bias.grad is None
    with torch.no_grad():
        adapter.lora_B.normal_()
        delta = F.linear(F.linear(inputs.float(), adapter.lora_A[:8]), adapter.lora_B[:, :8].contiguous())
        delta = delta + F.linear(F.linear(inputs.float(), adapter.lora_A[8:]), adapter.lora_B[:, 8:].contiguous())
        assert torch.equal(adapter(inputs), base(inputs) + delta.to(inputs.dtype) * adapter.scale)


def test_native_attention_gdn_backward_and_v6_roundtrip():
    result = verify_tiny_mid_lora_backward(rank=32, alpha=16.,
        target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4, attention_rank=16)
    assert result["adapter_schema"] == ATTENTION_LORA_SCHEMA
    assert result["adapter_roundtrip_exact"]
    assert result["original_weights_unchanged"] and result["original_artifact_bytes_unchanged"]
    assert result["route_evidence_gradients_verified"]
    assert result["optimizer_steps"] == 0
    assert len([name for name in result["targets"] if ".self_attn." in name]) == 4
    assert len([name for name in result["targets"] if ".linear_attn." in name]) == 5


def test_bounded_qsa_and_fp32_base_keep_all_attention_gradients():
    from qwen_exo_booster.native_long_context_qsa import bounded_qsa
    from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation
    from qwen_exo_booster.native_mid_lora_experiment import _adapter_gradient_parameters
    from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture

    with _tiny_native_ple_fixture() as (_, reference, ids, history, _):
        reference.requires_grad_(False)
        reference.config._attn_implementation = "sdpa"
        install_frozen_fp32_accumulation(reference)
        config = expanded_config(first_layer=1, last_layer=2)
        with bounded_qsa(reference, query_chunk_size=2):
            collect_prefix(reference, ids, first_layer=1, ple_history=history)
            suffix = build_persistent_mid_lora(reference, config)
            try:
                state = collect_prefix(reference, ids, first_layer=1, ple_history=history)
                suffix.loss(state, ids, chunk_size=3).backward()
                active, _ = _adapter_gradient_parameters(suffix)
                assert active
                tensors = suffix._adapter_tensors()
                for target in attention_projection_targets(config, reference.config.layer_types):
                    assert target + ".lora_A" not in suffix.optional_parameter_names()
                    assert target + ".lora_B" in suffix.active_parameter_names()
                    assert tensors[target + ".lora_B"].grad.isfinite().all()
                    assert tensors[target + ".lora_B"].grad.any()
                assert all(parameter.grad is None for parameter in reference.parameters()
                           if not parameter.requires_grad)
            finally:
                suffix.close()


@pytest.mark.parametrize("attention_rank", [0, 16])
def test_long_context_loader_accepts_matching_v5_and_v6_metadata(tmp_path, attention_rank):
    from safetensors.torch import save_file
    from qwen_exo_booster.native_mid_lora_experiment import _long_context_adapter_config

    config = expanded_config(attention_rank=attention_rank)
    metadata = {"schema": ATTENTION_LORA_SCHEMA if attention_rank else "native-mid-lora-shared-routed-v5-fp32-block8",
                "config": config.to_dict()}
    path = tmp_path / "metadata.safetensors"
    save_file({"metadata_fixture": torch.zeros(1)}, str(path),
              metadata={"native_mid_lora": json.dumps(metadata)})
    assert _long_context_adapter_config(path) == config
    metadata["schema"] = "native-mid-lora-shared-routed-v5-fp32-block8" if attention_rank else ATTENTION_LORA_SCHEMA
    save_file({"metadata_fixture": torch.zeros(1)}, str(path),
              metadata={"native_mid_lora": json.dumps(metadata)})
    with pytest.raises(ValueError, match="schema"):
        _long_context_adapter_config(path)
