"""CPU contracts for v7 routed capacity with independent rank-four Adam leaves."""
from collections import OrderedDict
import copy
from dataclasses import replace
import hashlib
import json
import math

import pytest
import torch
from torch.nn import functional as F

from qwen_exo_booster.native_attention_lora_geometry import ATTENTION_LORA_SCHEMA
from qwen_exo_booster.native_context_model import _context_adapter_shapes
from qwen_exo_booster.native_context_optimizer import _owner, _ROUTED
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, _targets, build_persistent_mid_lora, verify_tiny_mid_lora_backward,
)
from qwen_exo_booster.native_mid_lora_experiment import (
    _long_context_adapter_config, _parameter_age_metadata,
)
from qwen_exo_booster.native_ple_checkpoint import RoutedProjectionLoRA
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, ROUTED_PARAMETER, expand_routed_targets,
    routed_block_count, routed_projection_seed, split_routed_target,
)


_TARGET = "model.layers.16.mlp.experts.7.down_proj"


def _config(effective_rank, **changes):
    return replace(MidLoraConfig(last_layer=47, rank=32, alpha=16.,
        target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=effective_rank,
        routed_alpha=2. * effective_rank, attention_rank=16, attention_alpha=16.), **changes)


def _text():
    return dict(num_hidden_layers=48, hidden_size=2560, hc_count=4, num_experts=512,
        shared_expert_intermediate_size=640, moe_intermediate_size=640,
        num_attention_heads=20, num_key_value_heads=4, head_dim=128,
        linear_num_key_heads=16, linear_num_value_heads=32,
        linear_key_head_dim=128, linear_value_head_dim=128,
        layer_types=["qwen_sparse_attention" if i % 4 == 3 else "linear_attention"
                     for i in range(48)])


@pytest.mark.parametrize("rank,count", [(4, 98800), (8, 197104), (16, 393712)])
def test_canonical_shapes_preserve_old_leaves_and_expand_in_block_order(rank, count):
    config, text = _config(rank), _text()
    shapes = _context_adapter_shapes(config, text)
    old = _context_adapter_shapes(_config(4), text)
    assert len(shapes) == count
    extra_scalars = (
        (rank - 4) * 32 * text["num_experts"] * 3
        * (text["hidden_size"] + text["moe_intermediate_size"])
    )
    assert sum(math.prod(shape) for shape in shapes.values()) == (
        sum(math.prod(shape) for shape in old.values()) + extra_scalars
    )
    assert OrderedDict((name, shape) for name, shape in shapes.items() if name in old) == old
    assert list(shapes) == [target + suffix for target in _targets(config, 512, text["layer_types"])
                           for suffix in (".lora_A", ".lora_B")]
    targets = expand_routed_targets(_TARGET, rank)
    assert targets == (_TARGET, *(f"{_TARGET}.rank_blocks.{i}" for i in range(1, rank // 4)))
    for index, target in enumerate(targets):
        assert split_routed_target(target) == (_TARGET, index)
        assert shapes[target + ".lora_A"] == (4, 640)
        assert shapes[target + ".lora_B"] == (2560, 4)
        assert _owner(target + ".lora_A") == _owner(_TARGET + ".lora_A")
        assert _ROUTED.fullmatch(target + ".lora_A")
        match = ROUTED_PARAMETER.fullmatch(target + ".lora_B")
        assert match["matrix"] == "B" and int(match["block"] or 0) == index


@pytest.mark.parametrize("rank", [0, 1, 2, 12, 32, True, 8.0, "8"])
def test_unsupported_rank_rejected(rank):
    with pytest.raises(ValueError):
        routed_block_count(rank)
    with pytest.raises(ValueError):
        _config(4, routed_rank=rank, routed_alpha=8.).validate(48)


@pytest.mark.parametrize("changes", [
    dict(routed_alpha=8.), dict(routed_alpha=32.), dict(routed_alpha=float("nan")),
    dict(routed_alpha=True), dict(attention_rank=0), dict(rank=16),
    dict(target_modules=("down_proj",)), dict(alpha=8.),
])
def test_rank8_requires_complete_unchanged_other_adapter_geometry(changes):
    with pytest.raises(ValueError):
        _config(8, **changes).validate(48)


@pytest.mark.parametrize("suffix", [".rank_blocks.0", ".rank_blocks.4", ".rank_blocks.01", ".lora_A"])
def test_invalid_virtual_target_names_rejected(suffix):
    assert split_routed_target(_TARGET + suffix) is None
    assert ROUTED_PARAMETER.fullmatch(_TARGET + suffix + ".lora_A") is None
    with pytest.raises(ValueError):
        expand_routed_targets(_TARGET + suffix, 8)


@pytest.mark.parametrize("rank", [8, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_new_blocks_preserve_trained_function_old_gradients_and_rng(rank, dtype):
    torch.manual_seed(1903)
    before = torch.get_rng_state().clone()
    old = RoutedProjectionLoRA(11, 7, 4, 8., device="cpu")
    after_old = torch.get_rng_state().clone()
    torch.set_rng_state(before)
    expanded = RoutedProjectionLoRA(11, 7, rank, 2. * rank, device="cpu", target_name=_TARGET)
    assert torch.equal(torch.get_rng_state(), after_old)
    assert torch.equal(expanded.lora_A, old.lora_A)
    with torch.no_grad():
        old.lora_B.normal_(std=.125)
        expanded.lora_B.copy_(old.lora_B)
    assert list(expanded.rank_blocks) == [str(i) for i in range(1, rank // 4)]
    for index, block in expanded.rank_blocks.items():
        target = f"{_TARGET}.rank_blocks.{index}"
        seed = int.from_bytes(hashlib.sha256(
            b"native-pipeline-routed-rank-expansion-v1\0" + target.encode()).digest()[:8], "little") % (2 ** 63)
        assert routed_projection_seed(target) == seed
        generator = torch.Generator(device="cpu").manual_seed(seed)
        expected = torch.empty_like(block.lora_A)
        torch.nn.init.kaiming_uniform_(expected, a=math.sqrt(5), generator=generator)
        assert torch.equal(block.lora_A, expected)
        assert not block.lora_B.any()
    inputs = torch.randn(2, 3, 11, dtype=dtype)
    base = torch.randn(2, 3, 7, dtype=dtype)
    upstream = torch.randn_like(base)
    old_x, new_x = inputs.clone().requires_grad_(), inputs.clone().requires_grad_()
    old_y, new_y = old(old_x, base), expanded(new_x, base)
    assert torch.equal(old_y.view(torch.uint8), new_y.view(torch.uint8))
    old_y.backward(upstream)
    new_y.backward(upstream)
    for actual, expected in [(new_x.grad, old_x.grad),
                             (expanded.lora_A.grad, old.lora_A.grad),
                             (expanded.lora_B.grad, old.lora_B.grad)]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    parameters = list(expanded.parameters())
    assert len({id(parameter) for parameter in parameters}) == 2 * (rank // 4)
    for block in expanded.rank_blocks.values():
        assert block.lora_A.is_leaf and block.lora_B.is_leaf
        assert block.lora_A.grad is not None and not block.lora_A.grad.any()
        assert block.lora_B.grad.isfinite().all() and block.lora_B.grad.any()


@pytest.mark.parametrize("rank", [8, 16])
def test_fp32_block_sum_precedes_single_bfloat16_rounding_and_scaling(rank):
    adapter = RoutedProjectionLoRA(1, 1, rank, 2. * rank, device="cpu", target_name=_TARGET)
    with torch.no_grad():
        for parameter in adapter.parameters():
            parameter.zero_()
        adapter.lora_A[0, 0] = 1
        adapter.lora_B[0, 0] = 1 + 1 / 256
        adapter.rank_blocks["1"].lora_A[0, 0] = 1
        adapter.rank_blocks["1"].lora_B[0, 0] = 1 / 256
    inputs = torch.ones(1, 1, dtype=torch.bfloat16)
    base = torch.zeros_like(inputs)
    result = adapter(inputs, base)
    assert result.item() == 2.015625
    independently_rounded = ((torch.tensor(1 + 1 / 256).to(torch.bfloat16) * 2)
                             + torch.tensor(1 / 256).to(torch.bfloat16) * 2)
    assert result.item() != independently_rounded.item()
    # Includes cancellation and signed-zero input without skipping zero-B leaves.
    with torch.no_grad():
        adapter.rank_blocks["1"].lora_B[0, 0] = -(1 + 1 / 256)
    inputs = torch.tensor([[-0.], [0.], [1.], [-1.]], dtype=torch.bfloat16)
    delta = F.linear(F.linear(inputs.float(), adapter.lora_A), adapter.lora_B)
    for block in adapter.rank_blocks.values():
        delta = delta + F.linear(F.linear(inputs.float(), block.lora_A), block.lora_B)
    expected = torch.zeros_like(inputs) + delta.to(inputs.dtype) * 2.
    assert torch.equal(adapter(inputs, torch.zeros_like(inputs)).view(torch.uint8), expected.view(torch.uint8))


def test_old_and_new_leaves_have_independent_adam_ages():
    adapter = RoutedProjectionLoRA(3, 2, 8, 16., device="cpu", target_name=_TARGET)
    old = [adapter.lora_A, adapter.lora_B]
    new = list(adapter.rank_blocks.parameters())
    optimizer = torch.optim.Adam(old, lr=1e-3)
    inputs = torch.tensor([[1., 2., 3.]])
    base = torch.zeros(1, 2)
    adapter(inputs, base).sum().backward()
    optimizer.step()
    adapter.zero_grad(set_to_none=True)
    optimizer.add_param_group({"params": new})
    assert all(parameter not in optimizer.state for parameter in new)
    adapter(inputs, base).sum().backward()
    optimizer.step()
    assert all(optimizer.state[parameter]["step"].item() == 2 for parameter in old)
    assert all(optimizer.state[parameter]["step"].item() == 1 for parameter in new)
    names = [target + suffix for target in expand_routed_targets(_TARGET, 8)
             for suffix in (".lora_A", ".lora_B")]
    births = {name: int(".rank_blocks." in name) for name in names}
    progress = {"optimizer_session_step": 2, "parameter_step_offsets": births,
                "parameter_birth_steps": births, "parameter_inactive_steps": dict.fromkeys(names, 0)}
    assert _parameter_age_metadata(progress, names) == (births, dict.fromkeys(names, 0))


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_experiment_schema_matches_rank_and_canonical_config(tmp_path, rank):
    from safetensors.torch import save_file

    config = _config(rank)
    schema = ATTENTION_LORA_SCHEMA if rank == 4 else ROUTED_BLOCK_SCHEMA
    metadata = dict(schema=schema, config=config.to_dict())
    path = tmp_path / "header.safetensors"
    save_file({"fixture": torch.zeros(1)}, path, metadata={"native_mid_lora": json.dumps(metadata)})
    assert _long_context_adapter_config(path) == config
    metadata["schema"] = ROUTED_BLOCK_SCHEMA if rank == 4 else ATTENTION_LORA_SCHEMA
    save_file({"fixture": torch.zeros(1)}, path, metadata={"native_mid_lora": json.dumps(metadata)})
    with pytest.raises(ValueError, match="schema"):
        _long_context_adapter_config(path)


@pytest.mark.parametrize("rank", [8, 16])
def test_real_native_backward_all_block_activity_and_roundtrip(rank):
    result = verify_tiny_mid_lora_backward(rank=32, alpha=16.,
        target_modules=("gate_proj", "up_proj", "down_proj"), routed_rank=rank,
        routed_alpha=2. * rank, attention_rank=16)
    assert result["adapter_schema"] == ROUTED_BLOCK_SCHEMA
    assert result["adapter_roundtrip_exact"] and result["route_evidence_gradients_verified"]
    assert result["original_weights_unchanged"] and result["original_artifact_bytes_unchanged"]
    assert any(".rank_blocks.1" in target for target in result["targets"])
    assert any(".rank_blocks.3" in target for target in result["targets"]) == (rank == 16)


@pytest.mark.parametrize("rank", [8, 16])
def test_real_adapter_rejects_schema_missing_extra_shape_dtype_and_nonfinite_without_mutation(tmp_path, rank):
    from safetensors.torch import save_file
    from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture

    with _tiny_native_ple_fixture() as (_, reference, _, _, _):
        suffix = build_persistent_mid_lora(reference, _config(rank, first_layer=1, last_layer=2))
        try:
            tensors = suffix._adapter_tensors()
            payload = {name: parameter.detach().clone() for name, parameter in tensors.items()}
            extra = next(name for name in payload if ".rank_blocks.1.lora_A" in name)
            metadata = suffix._adapter_metadata()
            assert len(tensors) == len(list(suffix.adapter_parameters()))
            assert set(tensors) == {target + end for target in suffix.target_names
                                    for end in (".lora_A", ".lora_B")}
            for corruption in ("schema", "missing", "shape", "dtype", "nonfinite"):
                bad_payload = dict(payload)
                bad_metadata = json.loads(json.dumps(metadata))
                if corruption == "schema":
                    bad_metadata["schema"] = ATTENTION_LORA_SCHEMA
                elif corruption == "missing":
                    del bad_payload[extra]
                elif corruption == "shape":
                    bad_payload[extra] = bad_payload[extra][:3].contiguous()
                elif corruption == "dtype":
                    bad_payload[extra] = bad_payload[extra].to(torch.bfloat16)
                else:
                    bad_payload[extra] = torch.full_like(bad_payload[extra], float("nan"))
                path = tmp_path / f"{corruption}.safetensors"
                save_file(bad_payload, path, metadata={"native_mid_lora": json.dumps(bad_metadata)})
                with pytest.raises(ValueError):
                    suffix.load_adapter(path)
                assert all(torch.equal(parameter, payload[name]) for name, parameter in tensors.items())
        finally:
            suffix.close()

def test_identical_old_gradients_preserve_next_adam_update_without_clip_assumption():
    old = RoutedProjectionLoRA(3, 2, 4, 8., device="cpu")
    old_parameters = [old.lora_A, old.lora_B]
    baseline = torch.optim.Adam(old_parameters, lr=1e-3)
    for parameter in old_parameters:
        parameter.grad = torch.ones_like(parameter)
    baseline.step()
    baseline.zero_grad(set_to_none=True)
    expanded = RoutedProjectionLoRA(3, 2, 8, 16., device="cpu", target_name=_TARGET)
    retained = [expanded.lora_A, expanded.lora_B]
    with torch.no_grad():
        for target, source in zip(retained, old_parameters):
            target.copy_(source)
    candidate = torch.optim.Adam(retained, lr=1e-3)
    # CPU optimizer load may alias state tensors: separate the reference history.
    candidate.load_state_dict(copy.deepcopy(baseline.state_dict()))
    added = list(expanded.rank_blocks.parameters())
    candidate.add_param_group({"params": added})
    for source, target in zip(old_parameters, retained):
        gradient = torch.arange(source.numel(), dtype=torch.float32).reshape_as(source) / 100
        source.grad, target.grad = gradient.clone(), gradient.clone()
    for parameter in added:
        parameter.grad = torch.ones_like(parameter)
    baseline.step()
    candidate.step()
    for source, target in zip(old_parameters, retained):
        assert torch.equal(source, target)
        assert baseline.state[source].keys() == candidate.state[target].keys()
        for key in baseline.state[source]:
            assert torch.equal(baseline.state[source][key], candidate.state[target][key])
    assert all(candidate.state[parameter]["step"].item() == 1 for parameter in added)
    assert all(candidate.state[parameter]["step"].item() == 2 for parameter in retained)
