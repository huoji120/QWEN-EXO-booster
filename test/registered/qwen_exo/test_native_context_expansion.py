"""CPU-only canonical coverage and real native suffix range regressions."""
from collections import Counter, OrderedDict
from dataclasses import replace
import inspect
import json
from unittest.mock import patch

import pytest
import torch

from qwen_exo_booster import native_context_model as context
from qwen_exo_booster.native_attention_lora_geometry import ATTENTION_LORA_SCHEMA
from qwen_exo_booster.native_context_collectives import ContextLayout
from qwen_exo_booster.native_context_optimizer import _owner
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, SharedProjectionLoRA, _targets, build_persistent_mid_lora, collect_prefix,
)
from qwen_exo_booster.native_ple_training_backend import _hf_native, _tiny_native_ple_fixture


def _config(last=31):
    return MidLoraConfig(last_layer=last, rank=32, alpha=16.,
        target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=4,
        routed_alpha=8., attention_rank=16, attention_alpha=16.)


def _text():
    return dict(num_hidden_layers=48, hidden_size=2560, hc_count=4, num_experts=512,
        shared_expert_intermediate_size=640, moe_intermediate_size=640,
        num_attention_heads=20, num_key_value_heads=4, head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128,
        layer_types=["qwen_sparse_attention" if i % 4 == 3 else "linear_attention"
                     for i in range(48)])


def test_expanded_canonical_coverage_preserves_old_shapes_order_and_owners():
    text = _text()
    old = context._context_adapter_shapes(_config(), text)
    expanded = context._context_adapter_shapes(_config(47), text)
    assert len(old) == 49400
    assert len(expanded) == 98800
    assert OrderedDict((name, shape) for name, shape in expanded.items() if name in old) == old
    assert list(expanded) == [target + suffix for target in _targets(_config(47), 512, text["layer_types"])
                             for suffix in (".lora_A", ".lora_B")]
    assert Counter(_owner(name) for name in expanded) == dict.fromkeys(range(4), 24700)
    assert {_owner(name) for name in old} == set(range(4))
    for name in old:
        layer = int(name.split(".")[2])
        assert _owner(name) == (layer - 16) // 4
        new_name = name.replace(f"model.layers.{layer}.", f"model.layers.{layer + 16}.", 1)
        assert expanded[new_name] == old[name]
        assert _owner(new_name) == _owner(name)
    assert expanded["model.layers.47.self_attn.q_proj.lora_B"] == (5120, 16)
    assert expanded["model.layers.46.linear_attn.in_proj_qkv.lora_B"] == (8192, 16)
    assert expanded["model.layers.47.mlp.experts.511.down_proj.lora_A"] == (4, 640)


@pytest.mark.parametrize("first,last", [(15, 31), (16, 30), (16, 32), (16, 46), (16, 48)])
def test_context_rejects_partial_or_outside_ranges(first, last):
    with pytest.raises(ValueError):
        context._context_adapter_shapes(replace(_config(), first_layer=first, last_layer=last), _text())


@pytest.mark.parametrize("layer", [15, 48, 64])
def test_owner_rejects_outside_supported_layers(layer):
    with pytest.raises(ValueError, match="invalid_canonical_name"):
        _owner(f"model.layers.{layer}.mlp.shared_expert.down_proj.lora_A")


@pytest.mark.parametrize("last", [31, 47])
@pytest.mark.parametrize("corruption", [None, "name", "metadata_shape", "header_shape", "dtype", "order"])
def test_adapter_admission_checks_canonical_names_and_shapes_before_model_load(tmp_path, last, corruption):
    config, text = _config(last), _text()
    shapes = context._context_adapter_shapes(config, text)
    keys = list(shapes)
    metadata = dict(schema=ATTENTION_LORA_SCHEMA, config=config.to_dict(),
        targets=_targets(config, 512, text["layer_types"]),
        shapes={name: list(shape) for name, shape in shapes.items()}, adapter_dtype="torch.float32")
    first = keys[0]
    if corruption == "name":
        # Preserve the total count; identity, not count, must reject this.
        keys[0] = "model.layers.15.mlp.shared_expert.gate_proj.lora_A"
    elif corruption == "metadata_shape":
        metadata["shapes"][first] = [32, 1]
    elif corruption == "order":
        metadata["targets"] = metadata["targets"][::-1]

    class Header:
        def __init__(self, name):
            self.name = name

        def get_shape(self):
            return [32, 1] if self.name == first and corruption == "header_shape" else shapes[self.name]

        def get_dtype(self):
            return "BF16" if self.name == first and corruption == "dtype" else "F32"

    class Source:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def metadata(self):
            return {"native_mid_lora": json.dumps(metadata)}

        def keys(self):
            return keys

        def get_slice(self, name):
            return Header(name)

    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}), encoding="utf-8")
    with patch("safetensors.safe_open", return_value=Source()), patch.object(
            context, "load_mid_lora_reference", side_effect=RuntimeError("admission_passed")) as load:
        if corruption is None:
            with pytest.raises(RuntimeError, match="admission_passed"):
                context.load_context_model(tmp_path, "synthetic.safetensors", ContextLayout((9,), 0), device="cpu")
            load.assert_called_once()
        else:
            with pytest.raises(ValueError, match="context_adapter_"):
                context.load_context_model(tmp_path, "synthetic.safetensors", ContextLayout((9,), 0), device="cpu")
            load.assert_not_called()


@pytest.mark.parametrize("last", [1, 2])
def test_native_suffix_installs_all_selected_families_through_last_layer_and_backpropagates(last):
    """Tiny real packed model tests unchanged range-generic wrapper installation."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        native, _ = _hf_native()
        # Installed FLA can dispatch the decorated HF function to Triton even
        # with CPU tensors and GPUs hidden. Run the actual HF PyTorch reference,
        # as native_ple_gdn_training does for its CPU branch, only in this fixture.
        with patch.object(native, "torch_chunk_gated_delta_rule",
                          inspect.unwrap(native.torch_chunk_gated_delta_rule)), \
                _tiny_native_ple_fixture() as (_, model, ids, history, _):
            config = replace(_config(), first_layer=1, last_layer=last)
            suffix = build_persistent_mid_lora(model, config)
            try:
                for index, layer in enumerate(model.model.layers):
                    selected = 1 <= index <= last
                    for projection in config.target_modules:
                        assert isinstance(getattr(layer.mlp.shared_expert, projection), SharedProjectionLoRA) == selected
                    assert bool(layer.mlp.experts.lora_experts) == selected
                    owner = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
                    projections = (("q_proj", "k_proj", "v_proj", "o_proj") if hasattr(layer, "self_attn") else
                                   ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"))
                    for projection in projections:
                        assert isinstance(getattr(owner, projection), SharedProjectionLoRA) == selected
                prefix = collect_prefix(model, ids, first_layer=1, ple_history=history)
                assert not prefix.hidden_states.requires_grad
                assert all(not parameter.requires_grad for parameter in model.model.layers[0].parameters())
                loss = suffix.loss(prefix, ids.clone(), chunk_size=3)
                loss.backward()
                active = suffix.active_parameter_names()
                tensors = suffix._adapter_tensors()
                assert set(tensors) == {name + ending for name in _targets(config, 3, model.config.layer_types)
                                       for ending in (".lora_A", ".lora_B")}
                assert {id(value) for value in model.parameters() if value.requires_grad} == {
                    id(value) for value in tensors.values()}
                assert all(value.grad is None for value in model.parameters() if not value.requires_grad)
                assert {int(name.split(".")[2]) for name in active} == set(range(1, last + 1))
                for name in active:
                    gradient = tensors[name].grad
                    assert gradient is not None and torch.isfinite(gradient).all(), name
                assert all(parameter.grad is None for parameter in model.model.layers[0].parameters())
                # The upper layer executes backward in the old range too, but only
                # expansion gives its shared/routed/QSA projections adapter leaves.
                assert any(name.startswith("model.layers.2.") for name in tensors) == (last == 2)
            finally:
                suffix.close()
    finally:
        torch.set_num_threads(previous_threads)
