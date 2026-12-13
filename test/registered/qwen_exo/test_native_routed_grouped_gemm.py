"""Metadata and rank-block contracts; GPU cases require an authorized runner."""
from types import SimpleNamespace

import pytest
import torch

from qwen_exo_booster import native_routed_grouped_gemm as grouped
from qwen_exo_booster.native_routed_lora_serving import _pack_adapters


def _metadata(rows=64, rank=8):
    device = torch.device("cuda:0")

    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, ndim=len(shape), dtype=dtype, device=device,
                               is_contiguous=lambda: True)

    adapter = SimpleNamespace(ready=True, rank=rank, scale=2., experts=512, hidden=2560,
                              intermediate=640, top_k=10, w13=SimpleNamespace(device=device))
    return (adapter, tensor((rows, 2560), torch.bfloat16),
            tensor((rows, 10), torch.int32), tensor((rows, 10), torch.float32))


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
@pytest.mark.parametrize("rank", [4, 8, 16])
@pytest.mark.parametrize("rows", [64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024])
def test_metadata_supported_geometry(monkeypatch, capability, rank, rows):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    with torch.no_grad():
        assert grouped.eligible(*_metadata(rows, rank))


@pytest.mark.parametrize("field,value", [("rank", 12), ("rank", 32), ("scale", 1.),
    ("experts", 511), ("hidden", 2048), ("intermediate", 768), ("top_k", 8), ("ready", False)])
def test_metadata_rejects_unsupported_layouts(monkeypatch, field, value):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    batch = _metadata()
    setattr(batch[0], field, value)
    with torch.no_grad():
        assert not grouped.eligible(*batch)


@pytest.mark.parametrize("rows", [9, 40, 63, 1025])
def test_metadata_dispatch_boundaries(monkeypatch, rows):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with torch.no_grad():
        assert not grouped.eligible(*_metadata(rows))


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 2)])
def test_metadata_rejects_unaccepted_device(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    with torch.no_grad():
        assert not grouped.eligible(*_metadata())


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_packed_block_arithmetic_preserves_every_leaf_and_rounding(rank):
    # Small real FP32 tensors: pack the same independent four-rank leaves used
    # by v7 loading. Cancellation exposes early BF16 rounding of block sums.
    h, i, experts = 16, 32, 2
    values = (1.00390625, .00390625, -1., .125)
    leaves = {}
    for expert in range(experts):
        leaves[expert] = {}
        for part, width, output in (("gate", h, i), ("up", h, i), ("down", i, h)):
            aa, bb = [], []
            for block in range(rank // 4):
                a, b = torch.zeros(4, width), torch.zeros(output, 4)
                a[0, 0] = 1.
                b[:, 0] = values[block] * (expert + 1)
                aa.append(a)
                bb.append(b)
            leaves[expert][part + "_a"] = aa[0] if rank == 4 else tuple(aa)
            leaves[expert][part + "_b"] = bb[0] if rank == 4 else tuple(bb)
    packed = _pack_adapters(leaves, rank, experts, h, i, "cpu")
    for expert in range(experts):
        for part, width in (("gate", h), ("up", h), ("down", i)):
            x = torch.ones(3, width)
            a, b = packed[part + "_a"][expert], packed[part + "_b"][expert]
            terms = [torch.nn.functional.linear(torch.nn.functional.linear(x, a[j:j + 4]), b[:, j:j + 4])
                     for j in range(0, rank, 4)]
            result = terms[0]
            early = terms[0].bfloat16()
            for term in terms[1:]:
                result = result + term
                early = early + term.bfloat16()
            expected = torch.tensor(values[0] * (expert + 1), dtype=torch.float32)
            for value in values[1:rank // 4]:
                expected = expected + value * (expert + 1)
            assert torch.equal(result.bfloat16() * 2, (expected.bfloat16() * 2).expand_as(result))
            if rank >= 8:
                assert not torch.equal(early * 2, result.bfloat16() * 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("rank", [4, 8, 16])
@pytest.mark.parametrize("live", [8, 9, 15, 16])
def test_dense_projection_rank_blocks_match_ordered_bf16_epilogue(rank, live):
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("SM120/SM121 required")
    n, k, bm = 32, 64, 16
    device = "cuda"
    # Zero base isolates LoRA epilogue while executing the actual dense kernel.
    w = torch.zeros((1, n, k // 2), dtype=torch.uint8, device=device)
    bs = torch.ones((1, n, k // 16), device=device).to(torch.float8_e4m3fn)
    gs = torch.ones(1, device=device)
    x = torch.ones((bm, k), dtype=torch.bfloat16, device=device)
    ids = torch.zeros(bm, dtype=torch.int32, device=device)
    routes = torch.arange(bm, dtype=torch.int32, device=device)
    routes[live:] = -1
    b = torch.zeros((1, n, rank), device=device)
    z = torch.ones((bm, rank), device=device)
    values = (1.00390625, .00390625, -1., .125)
    expected = torch.tensor(values[0], dtype=torch.float32)
    for block in range(rank // 4):
        b[:, :, block * 4] = values[block]
        if block:
            expected = expected + values[block]
    out = torch.full((bm, n), -123., dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        grouped._kernels()[1][(1, 1)](
            w, bs, gs, x, ids, routes, b, z, out,
            n, k, rank, 1, True, n, 0, 1, 0, 2., bm, 8, 32, 64,
            num_warps=4, enable_fp_fusion=False, debug=True)
    assert torch.equal(out[:live], (expected.bfloat16() * 2).to(device).expand(live, n))
    assert bool((out[live:] == -123.).all())


def test_component_budget_is_fixed_and_zero_reference_fails_closed(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts" / "qwen_exo"))
    verifier = importlib.import_module("verify_routed_grouped_gemm")
    expected = torch.ones(1024, dtype=torch.float32)
    accepted = expected.clone()
    accepted[0] += .019
    assert verifier.require_budget(expected, accepted)["finite"]
    maximum_failure = expected.clone()
    maximum_failure[0] += .021
    with pytest.raises(verifier.reference.GateFailure, match="budget"):
        verifier.require_budget(expected, maximum_failure)
    with pytest.raises(verifier.reference.GateFailure, match="budget"):
        verifier.require_budget(expected, expected * 1.004)
    with pytest.raises(verifier.reference.GateFailure, match="budget"):
        verifier.require_budget(torch.zeros(1), torch.ones(1))
    with pytest.raises(verifier.reference.GateFailure):
        verifier.require_budget(expected, accepted, require_bitwise=True)
    with pytest.raises(verifier.reference.GateFailure, match="nonfinite"):
        verifier.require_budget(expected, expected * float("nan"))
    assert verifier.require_budget(torch.zeros(1), torch.zeros(1))["exact"]
