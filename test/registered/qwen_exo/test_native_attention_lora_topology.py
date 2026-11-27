"""Regression: GDN tensor-parallel ownership resides on linear_attn, not decoder."""
import importlib.util
from pathlib import Path

import pytest
import torch

from qwen_exo_booster.native_attention_lora_serving import install_attention_lora
from qwen_exo_booster.native_attention_lora_geometry import attention_projection_shapes


def fixture_module():
    path = Path(__file__).with_name('test_native_attention_lora_serving.py')
    spec = importlib.util.spec_from_file_location('attention_topology_fixture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_real_gdn_owner_without_decoder_tp_field_applies_nonzero_input_residual():
    helpers = fixture_module()
    layers, text, manifest = helpers.fixture()
    for layer in layers:
        if hasattr(layer, 'linear_attn'):
            del layer.attn_tp_size
    undo = install_attention_lora(layers, text, manifest)
    try:
        shapes = attention_projection_shapes({'first_layer': 16, 'last_layer': 31, 'attention_rank': 16}, text)
        for index, layer in enumerate(layers):
            if not hasattr(layer, 'linear_attn') or index < 16 or index > 31:
                continue
            prefix = f'model.layers.{index}.linear_attn.'
            gdn = layer.linear_attn
            hidden = torch.randn(3, shapes[prefix + 'in_proj_qkv'][1], dtype=torch.bfloat16)
            groups = [('in_proj_qkv', 'in_proj_z'), ('in_proj_b', 'in_proj_a')]
            bases = [torch.zeros(3, sum(shapes[prefix + name][0] for name in group), dtype=torch.bfloat16) for group in groups]
            actual = gdn._qwen_exo_native_attention_input(hidden, *bases)
            for group, base, output in zip(groups, bases, actual):
                chunks = base.split([shapes[prefix + name][0] for name in group], dim=-1)
                expected = torch.cat([helpers.reference(hidden, part, manifest._tensors, prefix + name) for name, part in zip(group, chunks)], dim=-1)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
    finally:
        undo()


def test_gdn_actual_sharding_is_rejected_even_with_unsharded_decoder_marker():
    helpers = fixture_module()
    layers, text, manifest = helpers.fixture()
    layer = next(layer for layer in layers[16:32] if hasattr(layer, 'linear_attn'))
    layer.attn_tp_size = 1
    layer.linear_attn.attn_tp_size = 2
    with pytest.raises(ValueError, match='sharded_or_draft_layer'):
        install_attention_lora(layers, text, manifest)
