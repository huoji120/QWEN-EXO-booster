"""Rank-block serving contracts; CUDA cases are optional component acceptance gates."""
from copy import deepcopy
import hashlib
import json
import struct
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from qwen_exo_booster import native_mid_lora_serving as serving
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, expand_routed_targets, split_routed_target,
)
from qwen_exo_booster.native_routed_lora_serving import (
    RoutedLoRA, _kernels, _pack_adapters, _projection_kernels,
)

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def _metadata(rank, *, reduced=False):
    text = dict(hidden_size=2560, shared_expert_intermediate_size=640,
                num_hidden_layers=48, num_experts=512, moe_intermediate_size=640,
                layer_types=["linear_attention" if i % 4 else "full_attention" for i in range(48)],
                num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                attn_output_gate=True, linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=2, linear_value_head_dim=2)
    config = dict(first_layer=16, last_layer=47, rank=32, alpha=16.,
                  gradient_checkpointing=True, checkpoint_group_size=1, offload_checkpoints=False,
                  target_modules=list(serving._PROJECTIONS), routed_rank=rank,
                  routed_alpha=2. * rank, attention_rank=16, attention_alpha=16.)
    schema = serving._SCHEMA_ATTENTION if rank == 4 else ROUTED_BLOCK_SCHEMA
    targets = serving._adapter_targets(schema, config, text)
    if reduced:
        targets = tuple(name for name in targets if ".layers.47." in name and
                        (".experts.511." in name or ".shared_expert." in name or ".mlp." not in name))
    attention = serving.attention_projection_shapes(config, text)
    shapes = {}
    for target in targets:
        routed = split_routed_target(target)
        base = routed[0] if routed else target
        r = 4 if routed else 32
        inputs, outputs = (640, 2560) if base.endswith("down_proj") else (2560, 640)
        if target in attention:
            outputs, inputs = attention[target]
            r = 16
        shapes[target + ".lora_A"] = [r, inputs]
        shapes[target + ".lora_B"] = [outputs, r]
    metadata = dict(schema=schema, identity={"fixture": "rank-serving"}, config=config,
                    targets=list(targets), shapes=shapes, adapter_dtype="torch.float32",
                    weight_reference=serving._REFERENCE)
    header, size = {}, 0
    for name, shape in shapes.items():
        stop = size + 4 * shape[0] * shape[1]
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[size, stop])
        size = stop
    _bind_metadata(header, metadata)
    return metadata, header, size, text


def _bind_metadata(header, metadata):
    header["__metadata__"] = {"native_mid_lora": json.dumps(metadata, sort_keys=True)}


@pytest.mark.parametrize("rank,count", [(4, 98800), (8, 197104), (16, 393712)])
def test_canonical_target_counts_and_virtual_down_geometry(rank, count):
    metadata, header, size, text = _metadata(rank)
    parsed, shapes, ranges = serving._adapter_header(header, metadata["identity"], text, size)
    assert len(shapes) == count and len(ranges) == count
    assert parsed["config"]["routed_alpha"] == 2 * rank
    last = expand_routed_targets("model.layers.47.mlp.experts.511.down_proj", rank)[-1]
    assert shapes[last + ".lora_A"] == [4, 640]
    assert shapes[last + ".lora_B"] == [2560, 4]
    encoded_size = len(json.dumps(header, separators=(",", ":")).encode())
    assert encoded_size + 7 <= serving._MAX_HEADER_BYTES == 100_000_000
    assert size + encoded_size + 15 < serving._MAX_ADAPTER_BYTES
    del header[last + ".lora_B"]
    with pytest.raises(ValueError, match="tensor_set_mismatch"):
        serving._adapter_header(header, metadata["identity"], text, size)


@pytest.mark.parametrize("mutation", ["missing_block", "extra_block", "wrong_block_shape", "wrong_alpha",
                                      "v6_expanded", "v7_rank4", "wrong_order", "offset_overlap"])
def test_strict_header_rejects_noncanonical_rank_inventory(mutation):
    metadata, header, size, text = _metadata(8, reduced=True)
    targets = tuple(metadata["targets"])
    target = "model.layers.47.mlp.experts.511.down_proj.rank_blocks.1"
    if mutation == "missing_block":
        del header[target + ".lora_A"]
    elif mutation == "extra_block":
        header[target.replace(".1", ".2") + ".lora_A"] = deepcopy(header[target + ".lora_A"])
    elif mutation == "wrong_block_shape":
        header[target + ".lora_A"]["shape"] = [8, 640]
    elif mutation == "wrong_alpha":
        metadata["config"]["routed_alpha"] = 8.
    elif mutation == "v6_expanded":
        metadata["schema"] = serving._SCHEMA_ATTENTION
    elif mutation == "v7_rank4":
        metadata["config"].update(routed_rank=4, routed_alpha=8.)
    elif mutation == "wrong_order":
        metadata["targets"].reverse()
    elif mutation == "offset_overlap":
        entry = header[target + ".lora_A"]
        length = entry["data_offsets"][1] - entry["data_offsets"][0]
        entry["data_offsets"] = [0, length]
    _bind_metadata(header, metadata)
    with patch.object(serving, "_adapter_targets", return_value=targets):
        with pytest.raises(ValueError):
            serving._adapter_header(header, metadata["identity"], text, size)


@pytest.mark.parametrize("rank", [8, 16])
def test_adapter_owned_snapshot_roundtrip(tmp_path, rank):
    metadata, header, size, text = _metadata(rank, reduced=True)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    payload = struct.pack("<Q", len(encoded)) + encoded + bytes(size)
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(payload)
    with patch.object(serving, "_adapter_targets", return_value=tuple(metadata["targets"])):
        tensors, parsed = serving._adapter(path, hashlib.sha256(payload).hexdigest(), metadata["identity"], text)
    assert parsed == metadata
    assert set(tensors) == set(metadata["shapes"])
    path.write_bytes(b"changed after snapshot")
    assert all(t.dtype == torch.float32 and not bool(t.any()) for t in tensors.values())


def _leaves(rank, e=2, h=16, i=32, zero_extra=False):
    generator = torch.Generator().manual_seed(147)
    shapes = {"gate_a": (4, h), "gate_b": (i, 4), "up_a": (4, h), "up_b": (i, 4),
              "down_a": (4, i), "down_b": (h, 4)}
    tensors = {}
    for expert in range(e):
        tensors[expert] = {}
        for name, shape in shapes.items():
            leaves = tuple(torch.zeros(shape) if zero_extra and block and name.endswith("_b")
                           else torch.randn(shape, generator=generator) * .125
                           for block in range(rank // 4))
            tensors[expert][name] = leaves[0] if rank == 4 else leaves
    return tensors


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_packed_adapter_exact_leaf_order_and_independent_storage(rank):
    leaves = _leaves(rank)
    packed = _pack_adapters(leaves, rank, 2, 16, 32, "cpu")
    for expert in range(2):
        for name, value in packed.items():
            source = (leaves[expert][name],) if rank == 4 else leaves[expert][name]
            axis = 0 if name.endswith("_a") else 1
            assert value.is_contiguous()
            for block, leaf in enumerate(source):
                assert torch.equal(value[expert].narrow(axis, 4 * block, 4), leaf)
                assert value.data_ptr() != leaf.data_ptr()


@pytest.mark.parametrize("bad", ["missing_expert", "missing_projection", "missing_block", "flat_tensor",
                                 "wrong_shape", "nonfinite", "wrong_dtype"])
def test_packing_rejects_missing_or_malformed_blocks(bad):
    leaves = _leaves(8)
    if bad == "missing_expert":
        del leaves[1]
    elif bad == "missing_projection":
        del leaves[1]["down_b"]
    elif bad == "missing_block":
        leaves[1]["down_b"] = leaves[1]["down_b"][:1]
    elif bad == "flat_tensor":
        leaves[1]["down_b"] = torch.cat(leaves[1]["down_b"], dim=1)
    else:
        base, extra = leaves[1]["down_b"]
        if bad == "wrong_shape":
            extra = extra[:, :3]
        elif bad == "nonfinite":
            extra[0, 0] = float("nan")
        else:
            extra = extra.half()
        leaves[1]["down_b"] = (base, extra)
    with pytest.raises(ValueError):
        _pack_adapters(leaves, 8, 2, 16, 32, "cpu")


def test_packed_cpu_arithmetic_keeps_fp32_order_before_single_cast():
    leaves = _leaves(16, e=1)
    for projection in ("gate", "up", "down"):
        for tensor in leaves[0][projection + "_a"]:
            tensor.zero_()
            tensor[0, 0] = 1.
        for tensor, value in zip(leaves[0][projection + "_b"], (256., 1., -256., .5)):
            tensor.zero_()
            tensor[:, 0] = value
    packed = _pack_adapters(leaves, 16, 1, 16, 32, "cpu")
    for projection, width in (("gate", 16), ("up", 16), ("down", 32)):
        x = torch.ones((1, width), dtype=torch.float32)
        a, b = packed[projection + "_a"][0], packed[projection + "_b"][0]
        terms = [torch.nn.functional.linear(torch.nn.functional.linear(x, a[j:j+4]), b[:, j:j+4])
                 for j in range(0, 16, 4)]
        combined = terms[0]
        rounded = terms[0].bfloat16()
        for term in terms[1:]:
            combined = combined + term
            rounded = rounded + term.bfloat16()
        assert torch.equal(combined.bfloat16() * 2, torch.full_like(rounded, 3.))
        assert not torch.equal(rounded * 2, combined.bfloat16() * 2)


@pytest.mark.parametrize("rank,alpha", [(8, 8), (16, 16), (12, 24), (True, 2)])
def test_constructor_rejects_invalid_rank_scale_before_layer_access(rank, alpha):
    with pytest.raises(ValueError):
        RoutedLoRA(None, {}, rank=rank, alpha=alpha, layer_id=16)


@CUDA
@pytest.mark.parametrize("rank", [8, 16])
@pytest.mark.parametrize("tokens,variant", [(1, "baseline"), (4, "split_k"), (65, "tiled")])
def test_zero_new_blocks_preserve_generic_and_grouped_outputs(rank, tokens, variant):
    from test_native_routed_lora_serving import _case
    from qwen_exo_booster.native_routed_prefill import forward as grouped
    layer, old, leaves, x, ids, weights = _case(tokens=tokens)
    expanded = {expert: {name: (tensor,) + tuple(
        torch.zeros_like(tensor) if name.endswith("_b") else torch.ones_like(tensor) * .03
        for _ in range(rank // 4 - 1)) for name, tensor in values.items()}
        for expert, values in leaves.items()}
    candidate = RoutedLoRA(layer, expanded, rank=rank, alpha=2. * rank, layer_id=16,
                           projection_variant=variant, projection_bn=4 if variant == "baseline" else 8)
    candidate.finalize()
    with torch.inference_mode():
        expected = old.forward_gpu(x, ids, weights)
        actual = candidate.forward_gpu(x, ids, weights)
        assert torch.equal(actual, expected)
        if tokens >= 9:
            assert torch.equal(grouped(candidate, x, ids, weights), expected)


@CUDA
@pytest.mark.parametrize("rank", [4, 8, 16])
def test_projection_epilogues_sum_blocks_before_one_bf16_cast(rank):
    from qwen_exo_booster.native_routed_decode_fast import _gate_up_kernels
    n, k, count = 16, 16, 1
    ids = torch.zeros(count, dtype=torch.int32, device="cuda")
    packed = torch.zeros((1, n, k // 2), dtype=torch.uint8, device="cuda")
    bs = torch.ones((1, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    gs = torch.ones(1, device="cuda")
    x = torch.ones((count, k), dtype=torch.bfloat16, device="cuda")
    z = torch.ones((count, rank), dtype=torch.float32, device="cuda")
    b = torch.zeros((1, n, rank), dtype=torch.float32, device="cuda")
    values = (1.00390625, .00390625, -1., .125)
    for block in range(rank // 4):
        b[:, :, block * 4] = values[block]
    total = torch.tensor(values[0], dtype=torch.float32)
    for value in values[1:rank // 4]:
        total = total + value
    expected = (total.bfloat16() * 2).expand(count, n).cuda()
    out = torch.empty((count, n), dtype=torch.bfloat16, device="cuda")
    partial = torch.zeros(count * n, device="cuda")
    with torch.inference_mode():
        _kernels()[1][((n + 3) // 4, count)](
            packed, bs, gs, x, ids, b, z, out, n, k, rank, 1, 1, True,
            n, 0, 1, 0, 2., 4, 256, num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(out, expected)
        _projection_kernels()[1][((n + 7) // 8, count)](
            partial, ids, b, z, out, n, k, rank, 2., 8,
            num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(out, expected)
        pair = torch.empty((2, count, n), dtype=torch.bfloat16, device="cuda")
        pair_z = torch.cat((z, z), dim=0)
        pair_partial = torch.zeros(2 * count * n, device="cuda")
        _gate_up_kernels()[2][(2 * ((n + 7) // 8), count)](
            pair_partial, ids, b, b, pair_z, pair, n, k, rank, count, 2., 8,
            num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(pair[0], expected) and torch.equal(pair[1], expected)
        from qwen_exo_booster.native_routed_decode_fast import (
            _activation_kernel, _finish_split_activation_kernel,
        )
        activated = torch.empty_like(out)
        fused = torch.empty_like(out)
        _activation_kernel()[((count * n + 255) // 256,)](
            pair, activated, count * n, 256, num_warps=4, enable_fp_fusion=False)
        _finish_split_activation_kernel()[((n + 7) // 8, count)](
            pair_partial, ids, b, b, pair_z, fused, n, k, rank, count, 2., 8,
            num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(fused, activated)


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_layer_extraction_requires_every_block_without_fallback(rank):
    tensors = {}
    for expert in range(512):
        for projection in serving._PROJECTIONS:
            base = f"model.layers.47.mlp.experts.{expert}.{projection}"
            for block, target in enumerate(expand_routed_targets(base, rank)):
                for matrix in ("A", "B"):
                    tensors[target + ".lora_" + matrix] = torch.tensor(float(block))
    manifest = SimpleNamespace(routed_rank=rank, _tensors=tensors)
    extracted = serving._routed_layer_tensors(manifest, 47)
    value = extracted[511]["down_b"]
    blocks = (value,) if rank == 4 else value
    assert [float(t) for t in blocks] == list(range(rank // 4))
    missing = expand_routed_targets("model.layers.47.mlp.experts.511.down_proj", rank)[-1] + ".lora_B"
    del tensors[missing]
    with pytest.raises(KeyError):
        serving._routed_layer_tensors(manifest, 47)


def test_existing_inference_multiplier_copies_every_block_b(tmp_path, monkeypatch):
    targets = expand_routed_targets("model.layers.47.mlp.experts.511.down_proj", 16)
    tensors = {target + ".lora_" + matrix: torch.full((4, 4), float(block + 1))
               for block, target in enumerate(targets) for matrix in ("A", "B")}
    manifest = serving.NativeMidLoraManifest(
        name="rank-block-fixture", adapter_path=tmp_path, adapter_sha256="a" * 64,
        profile=tmp_path, profile_config_sha256="b" * 64, base_profile=tmp_path,
        base_config_sha256="c" * 64, base_index_sha256="d" * 64,
        base_identity_fingerprint="e" * 64, targets=targets, rank=32, alpha=16.,
        schema=ROUTED_BLOCK_SCHEMA, routed_rank=16, routed_alpha=32.,
        _base_config_json="{}", _tensors=tensors, attention_rank=16, last_layer=47)
    monkeypatch.setenv("QWEN_EXO_NATIVE_LORA_MULTIPLIER", "1.5")
    effective = serving._inference_manifest(manifest)
    for name, original in tensors.items():
        actual = effective._tensors[name]
        if name.endswith(".lora_A"):
            assert actual is original
        else:
            assert torch.equal(actual, original * 1.5)
            assert actual.data_ptr() != original.data_ptr()
    assert manifest.inference_multiplier == 1. and effective.inference_multiplier == 1.5


@CUDA
@pytest.mark.parametrize("rank", [8, 16])
@pytest.mark.parametrize("reuse", [False, True])
def test_nonzero_blocks_grouped_and_generic_graph_parity(rank, reuse, monkeypatch):
    from test_native_routed_lora_serving import _case
    from qwen_exo_booster import native_routed_prefill as prefill
    layer, _, base, x, ids, weights = _case(tokens=65)
    generator = torch.Generator().manual_seed(9001)
    leaves = {expert: {name: (tensor,) + tuple(
        torch.randn(tensor.shape, generator=generator) * .03 for _ in range(rank // 4 - 1))
        for name, tensor in values.items()} for expert, values in base.items()}
    state = RoutedLoRA(layer, leaves, rank=rank, alpha=2. * rank, layer_id=16,
                       projection_variant="tiled", projection_bn=8)
    state.finalize()
    monkeypatch.setattr(prefill, "native_routed_input_reuse_enabled", lambda: reuse)
    with torch.inference_mode():
        expected = state.forward_gpu(x, ids, weights)
        assert torch.equal(prefill.forward(state, x, ids, weights), expected)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            prefill.forward(state, x, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = prefill.forward(state, x, ids, weights)
        x.mul_(.5)
        ids.copy_((ids + 1) % state.experts)
        weights.mul_(.75)
        graph.replay()
        assert torch.equal(actual, state.forward_gpu(x, ids, weights))


@pytest.mark.parametrize("rank", [4, 8, 16, 32])
def test_decode_and_prefill_metadata_admit_only_supported_ranks(rank):
    from qwen_exo_booster.native_routed_decode_fast import eligible as decode_eligible
    from qwen_exo_booster.native_routed_prefill import eligible as prefill_eligible
    device = torch.device("cuda:0")
    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, device=device,
                               is_contiguous=lambda: True)
    adapter = SimpleNamespace(ready=True, experts=512, hidden=2560, intermediate=640,
                              top_k=10, rank=rank, scale=2., projection_warps=4,
                              w13=SimpleNamespace(device=device))
    with torch.inference_mode():
        hidden, ids, weights = tensor((16, 2560), torch.bfloat16), tensor((16, 10), torch.int32), tensor((16, 10), torch.float32)
        assert decode_eligible(adapter, hidden, ids, weights) == (rank in (4, 8, 16))
        assert prefill_eligible(adapter, hidden, ids, weights) == (rank in (4, 8, 16))


@CUDA
@pytest.mark.parametrize("rank", [8, 16])
def test_a_projection_trees_match_independent_rank4_leaves(rank):
    from qwen_exo_booster.native_routed_decode_fast import _gate_up_kernels
    from qwen_exo_booster.native_routed_input_reuse import _reuse_kernels
    from qwen_exo_booster.native_routed_prefill import _grouped_kernels
    k, count, e = 272, 3, 2
    generator = torch.Generator().manual_seed(42)
    x = torch.randn((count, k), generator=generator).bfloat16().cuda()
    ids = torch.tensor([1, 0, 1], dtype=torch.int32, device="cuda")
    weights = torch.ones(count, device="cuda")
    a = torch.randn((e, rank, k), generator=generator).cuda()
    expected = torch.empty((count, rank), device="cuda")
    output = torch.empty_like(expected)
    pair = torch.empty((2, count, rank), device="cuda")
    padding = torch.empty((2, count, 16), dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        for block in range(rank // 4):
            block_a = a[:, 4 * block:4 * block + 4].contiguous()
            block_z = torch.empty((count, 4), device="cuda")
            _kernels()[0][(count,)](x, ids, block_a, block_z, k, 4, 1, e, True, 256,
                                  num_warps=4, enable_fp_fusion=False, debug=True)
            expected[:, 4 * block:4 * block + 4].copy_(block_z)
        _kernels()[0][(count,)](x, ids, a, output, k, rank, 1, e, True, 256,
                              num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(output, expected)
        _gate_up_kernels()[0][(count, 2)](x, ids, weights, a, a, pair, k, rank, 1, e, count, 256,
                                        num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(pair[0], expected) and torch.equal(pair[1], expected)
        _reuse_kernels()[0][(count,)](x, ids, weights, a, a, pair, padding, k, rank, 1, e,
                                     count, 16, False, 16,
                                     num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(pair[0], expected) and torch.equal(pair[1], expected)
        _grouped_kernels()[4][(count,)](x, ids, a, output, padding, k, rank, 1, e, True, 16, 16,
                                       num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(output, expected)
        ids[-1] = -1
        weights[-1] = 0
        expected[-1].zero_()
        padding.fill_(1)
        _reuse_kernels()[0][(count,)](x, ids, weights, a, a, pair, padding, k, rank, 1, e,
                                     count, 16, True, 16,
                                     num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(pair[0], expected) and torch.equal(pair[1], expected)
        assert not bool(padding[:, -1].any())
        padding.fill_(1)
        _grouped_kernels()[4][(count,)](x, ids, a, output, padding[0], k, rank, 1, e, True, 16, 16,
                                       num_warps=4, enable_fp_fusion=False, debug=True)
        assert torch.equal(output, expected)
        assert not bool(padding[0, -1].any())


@pytest.fixture
def acceptance_loader():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/verify_routed_projection_fast.py"
    spec = importlib.util.spec_from_file_location("rank_serving_acceptance_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("zero_first_b", [False, True])
@pytest.mark.parametrize("rank", [4, 8, 16])
def test_acceptance_loader_reads_every_leaf_and_allows_zero_b(acceptance_loader, monkeypatch, rank, zero_first_b):
    gate = acceptance_loader
    monkeypatch.setattr(gate, "EXPERTS", 2)
    monkeypatch.setattr(gate, "HIDDEN", 16)
    monkeypatch.setattr(gate, "INTERMEDIATE", 32)
    leaves = _leaves(rank, zero_extra=True)
    if zero_first_b:
        for projections in leaves.values():
            for name in ("gate_b", "up_b", "down_b"):
                tensor = projections[name] if rank == 4 else projections[name][0]
                tensor.zero_()
    stored = {}
    for expert, projections in leaves.items():
        for projection in ("gate", "up", "down"):
            targets = expand_routed_targets(f"model.layers.47.mlp.experts.{expert}.{projection}_proj", rank)
            for matrix in ("A", "B"):
                values = projections[projection + "_" + matrix.lower()]
                values = (values,) if rank == 4 else values
                for target, tensor in zip(targets, values):
                    stored[target + ".lora_" + matrix] = tensor
    reads = []
    def get_tensor(name):
        reads.append(name)
        return stored[name]
    loaded = gate.load_adapter_leaves(SimpleNamespace(get_tensor=get_tensor), 47, rank)
    assert set(reads) == set(stored) and len(reads) == len(stored)
    packed = _pack_adapters(loaded, rank, 2, 16, 32, "cpu")
    for expert in range(2):
        for name, value in packed.items():
            axis = 0 if name.endswith("_a") else 1
            source = leaves[expert][name]
            source = (source,) if rank == 4 else source
            for block, tensor in enumerate(source):
                assert torch.equal(value[expert].narrow(axis, block * 4, 4), tensor)
    late = expand_routed_targets("model.layers.47.mlp.experts.1.down_proj", rank)[-1] + ".lora_B"
    del stored[late]
    with pytest.raises(KeyError):
        gate.load_adapter_leaves(SimpleNamespace(get_tensor=get_tensor), 47, rank)


@pytest.mark.parametrize("mutation", [None, "missing_block", "wrong_alpha", "wrong_shape"])
def test_acceptance_header_validates_canonical_inventory_before_tensor_reads(
        acceptance_loader, tmp_path, monkeypatch, mutation):
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    metadata, header, size, text = _metadata(16, reduced=True)
    targets = tuple(metadata["targets"])
    late = "model.layers.47.mlp.experts.511.down_proj.rank_blocks.3.lora_B"
    if mutation == "missing_block":
        del header[late]
    elif mutation == "wrong_alpha":
        metadata["config"]["routed_alpha"] = 8.
        _bind_metadata(header, metadata)
    elif mutation == "wrong_shape":
        header[late]["shape"] = [2560, 16]
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}), encoding="utf-8")
    monkeypatch.setattr(NativePLEIdentity, "from_profile",
                        lambda _root: SimpleNamespace(to_dict=lambda: metadata["identity"]))
    monkeypatch.setattr(serving, "_adapter_targets", lambda *_args: targets)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    adapter_path = tmp_path / "adapter.safetensors"
    with adapter_path.open("wb") as destination:
        destination.write(struct.pack("<Q", len(encoded)) + encoded)
        destination.truncate(8 + len(encoded) + size)
    if mutation is None:
        assert acceptance_loader.read_adapter_metadata(tmp_path, adapter_path) == metadata
    else:
        with pytest.raises(ValueError):
            acceptance_loader.read_adapter_metadata(tmp_path, adapter_path)


@pytest.mark.parametrize("rank", [8, 16])
def test_experimental_loader_rejects_expanded_rank_before_cuda_allocation(
        acceptance_loader, tmp_path, monkeypatch, rank):
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
    monkeypatch.setattr(acceptance_loader, "read_adapter_metadata", lambda *_args: {
        "config": {"routed_rank": rank, "routed_alpha": 2. * rank, "first_layer": 16, "last_layer": 47}})
    def forbidden(*_args, **_kwargs):
        pytest.fail("unsupported experimental rank reached tensor allocation")
    monkeypatch.setattr(torch, "empty", forbidden)
    with pytest.raises(acceptance_loader.GateFailure, match="experimental_kernel_requires_rank4"):
        acceptance_loader.load_layer(tmp_path, "unused.safetensors", 47, rank4_only=True)


@pytest.mark.parametrize("rank", [4, 8, 12, 16, 32])
@pytest.mark.parametrize("capability", [(12, 0), (12, 1), (10, 0)])
def test_grouped_gemm_accepts_only_supported_rank_blocks_and_devices(monkeypatch, rank, capability):
    from qwen_exo_booster import native_routed_grouped_gemm as grouped
    device = torch.device("cuda:0")
    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, device=device,
                               is_contiguous=lambda: True)
    adapter = SimpleNamespace(ready=True, experts=512, hidden=2560, intermediate=640,
                              top_k=10, rank=rank, scale=2., w13=SimpleNamespace(device=device))
    hidden = tensor((64, 2560), torch.bfloat16)
    ids, weights = tensor((64, 10), torch.int32), tensor((64, 10), torch.float32)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)
    supported = rank in (4, 8, 16) and capability in ((12, 0), (12, 1))
    with torch.inference_mode():
        assert grouped.eligible(adapter, hidden, ids, weights) == supported
        if supported:
            grouped.validate(adapter, hidden, ids, weights)
        else:
            with pytest.raises(ValueError, match="rank4"):
                grouped.validate(adapter, hidden, ids, weights)


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_routed_observer_logs_effective_geometry(caplog, rank):
    import logging
    with caplog.at_level(logging.INFO, logger=serving.__name__):
        serving._routed_observer("fixture", "a" * 64, 47, rank, 2. * rank)()
    assert f"layer=47 experts=512 rank={rank} alpha={2. * rank}" in caplog.text
