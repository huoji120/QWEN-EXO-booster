"""Exact expanded-KV reuse gates; CUDA requires an authorized opt-in window.

The CUDA gate replays the real 24-query-head repeat/split geometry, independent
per-head upstream gradients, and a six-head rank that crosses an original KV
boundary. It times complete six-head backwards, not a single gathered head.
This is a synthetic local-head gate, not a collective/optimizer admission gate.
"""
import json
import math
import os
import statistics

import pytest
import torch

from qwen_exo_booster.native_context_attention import _expanded_kv_head_origins
from qwen_exo_booster.native_context_collectives import ContextLayout
from qwen_exo_booster.native_long_context_qsa import _ChunkedSDPAAttention, _repeat_kv


def _bits_equal(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _owner_heads(original, groups, layout):
    # Repeat on each token owner, then reproduce the receive buffer's [N,B,h,D]
    # order. No distributed process or new collective implementation is used.
    local_heads = original.shape[1] * groups // layout.world_size
    pieces = []
    for part in original.split(layout.lengths, dim=2):
        expanded = _repeat_kv(part, groups)
        owned = expanded[:, layout.rank * local_heads:(layout.rank + 1) * local_heads]
        pieces.append(owned.permute(2, 0, 1, 3).contiguous())
    return torch.cat(pieces, dim=0).permute(1, 2, 0, 3).detach().requires_grad_()


def _fixture(device, dtype, length, kv_heads, groups, rank, dim):
    layout = ContextLayout.from_total(length, rank, 4)
    generator = torch.Generator(device=device).manual_seed(81673 + rank)
    q = torch.randn(length, 1, 6, dim, device=device, dtype=dtype, generator=generator)
    q = q.permute(1, 2, 0, 3).detach().requires_grad_()
    sources = []
    for _ in range(2):
        source = torch.randn(1, kv_heads, length, dim, device=device, dtype=dtype, generator=generator)
        source[..., 0, 0] = 0.
        source[..., 1, 0] = -0.
        sources.append(source)
    k, v = [_owner_heads(source, groups, layout) for source in sources]
    # The numerical contract is independent per expanded head; never tie dO.
    upstream = torch.randn(q.shape, device=device, dtype=dtype, generator=generator)
    assert not torch.equal(upstream[:, 0], upstream[:, 1])
    index_q = torch.randn(1, length, 4, 16, device=device, generator=generator)
    block_keys = torch.randn(1, length // 4, 16, device=device, generator=generator)
    origins = _expanded_kv_head_origins(kv_heads, groups, 24, layout)
    for head, origin in enumerate(origins):
        _bits_equal(k[:, head], sources[0][:, origin])
        _bits_equal(v[:, head], sources[1][:, origin])
    return (q, k, v), upstream, index_q, block_keys, origins


def _forward(inputs, index_q, block_keys, report, origins=None):
    return _ChunkedSDPAAttention.apply(
        *inputs, index_q, block_keys, 4, 512, 128, inputs[0].shape[-1] ** -.5, report, origins)


@pytest.mark.parametrize("rank,expected", [(0, (0,) * 6), (1, (0,) * 6),
                                           (2, (1,) * 6), (3, (1,) * 6)])
def test_actual_cp4_origins(rank, expected):
    assert _expanded_kv_head_origins(2, 12, 24, ContextLayout.from_total(257, rank, 4)) == expected


def test_crossing_origins_and_unknown_geometry_fallback():
    layout = ContextLayout.from_total(257, 1, 4)
    assert _expanded_kv_head_origins(3, 8, 24, layout) == (0, 0, 1, 1, 1, 1)
    assert _expanded_kv_head_origins(2, 11, 24, layout) is None
    assert _expanded_kv_head_origins(2, 12, 24, object()) is None


@pytest.mark.parametrize("kv_heads,groups,rank", [(2, 12, 0), (2, 12, 2), (3, 8, 1)])
def test_reuse_snapshot_and_all_independent_head_gradients(kv_heads, groups, rank):
    inputs, upstream, index_q, block_keys, origins = _fixture(
        "cpu", torch.float64, 17, kv_heads, groups, rank, 8)
    baseline = _forward(inputs, index_q, block_keys, {})
    expected = torch.autograd.grad(baseline, inputs, upstream)
    report = {"training_reuse_expanded_kv": True}
    candidate = _forward(inputs, index_q, block_keys, report, origins)
    assert candidate.grad_fn.kv_head_origins is origins
    assert candidate.grad_fn.reuse_expanded_kv is True
    # A later layer/context mutating the shared report must not change this
    # forward's reuse policy or provenance during checkpoint backward.
    report["training_reuse_expanded_kv"] = False
    gradients = torch.autograd.grad(candidate, inputs, upstream)
    for got, want in zip((candidate, *gradients), (baseline, *expected)):
        _bits_equal(got, want)
    assert not torch.equal(gradients[1][:, 0], gradients[1][:, 1])
    assert not torch.equal(gradients[2][:, 0], gradients[2][:, 1])


def test_untied_heads_without_provenance_do_not_reuse():
    generator = torch.Generator().manual_seed(194)
    inputs = tuple(torch.randn(1, 6, 17, 8, generator=generator, dtype=torch.float64,
                               requires_grad=True) for _ in range(3))
    upstream = torch.randn(inputs[0].shape, generator=generator, dtype=torch.float64)
    index_q, block_keys = torch.randn(1, 17, 2, 4), torch.randn(1, 4, 4)
    # Exercise the unchanged ten-argument API as well as the optional argument.
    baseline = _ChunkedSDPAAttention.apply(*inputs, index_q, block_keys, 4, 512, 128, 8 ** -.5, {})
    expected = torch.autograd.grad(baseline, inputs, upstream)
    report = {"training_reuse_expanded_kv": True}
    candidate = _forward(inputs, index_q, block_keys, report)
    assert candidate.grad_fn.kv_head_origins is None
    assert candidate.grad_fn.reuse_expanded_kv is False
    gradients = torch.autograd.grad(candidate, inputs, upstream)
    for got, want in zip((candidate, *gradients), (baseline, *expected)):
        _bits_equal(got, want)


def test_grouped_nonexpanded_geometry_uses_original_backward():
    generator = torch.Generator().manual_seed(537)
    inputs = tuple(torch.randn(1, heads, 17, 8, generator=generator, dtype=torch.float64,
                               requires_grad=True) for heads in (6, 2, 2))
    upstream = torch.randn(inputs[0].shape, generator=generator, dtype=torch.float64)
    index_q, block_keys = torch.randn(1, 17, 2, 4), torch.randn(1, 4, 4)
    baseline = _forward(inputs, index_q, block_keys, {})
    expected = torch.autograd.grad(baseline, inputs, upstream)
    candidate = _forward(inputs, index_q, block_keys, {"training_reuse_expanded_kv": True}, (0, 1))
    assert candidate.grad_fn.kv_head_origins is None
    assert candidate.grad_fn.reuse_expanded_kv is False
    gradients = torch.autograd.grad(candidate, inputs, upstream)
    for got, want in zip((candidate, *gradients), (baseline, *expected)):
        _bits_equal(got, want)


def test_disabled_forward_stays_disabled_after_report_mutation():
    inputs, upstream, index_q, block_keys, origins = _fixture("cpu", torch.float64, 17, 2, 12, 0, 8)
    report = {"training_reuse_expanded_kv": False}
    output = _forward(inputs, index_q, block_keys, report, origins)
    report["training_reuse_expanded_kv"] = True
    assert output.grad_fn.kv_head_origins is None
    assert output.grad_fn.reuse_expanded_kv is False
    torch.autograd.grad(output, inputs, upstream)


@pytest.mark.parametrize("invalid", [[0] * 6, (0,) * 5, (0, 0, 1, 0, 1, 1), (False,) * 6])
def test_reuse_rejects_unreliable_metadata(invalid):
    inputs, _, index_q, block_keys, _ = _fixture("cpu", torch.float64, 17, 2, 12, 0, 8)
    with pytest.raises(ValueError, match="immutable provenance"):
        _forward(inputs, index_q, block_keys, {"training_reuse_expanded_kv": True}, invalid)


_cuda_window = pytest.mark.skipif(
    os.environ.get("QWEN_EXO_BOUNDED_QSA_CUDA_TEST") != "1",
    reason="CUDA oracle requires an explicitly authorized GPU window",
)


@_cuda_window
@pytest.mark.parametrize("kv_heads,groups,rank", [(2, 12, 0), (2, 12, 1), (2, 12, 2),
                                                (2, 12, 3), (3, 8, 1)])
def test_cuda_cp4_reuse_combined_backward_bitwise_and_timing(kv_heads, groups, rank, record_property):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8"), (
        "Set CUBLAS_WORKSPACE_CONFIG before starting the strict CUDA gate")
    length = int(os.environ.get("QWEN_EXO_QSA_REUSE_LENGTH", "2053"))
    repeats = int(os.environ.get("QWEN_EXO_QSA_REUSE_REPEATS", "3"))
    assert length >= 8 and repeats >= 2
    inputs, upstream, index_q, block_keys, origins = _fixture(
        "cuda", torch.bfloat16, length, kv_heads, groups, rank, 256)
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        wanted = None
        timings = {"baseline": [], "combined": []}
        peaks = {"baseline": [], "combined": []}
        # Alternate order to avoid giving one mode all of the warmed replays.
        # Round zero compiles/warms both paths and is excluded from timings.
        for repeat in range(repeats + 1):
            modes = (False, True) if repeat % 2 == 0 else (True, False)
            for enabled in modes:
                report = {"deterministic_row_reduce": True, "training_reuse_expanded_kv": enabled}
                output = _forward(inputs, index_q, block_keys, report, origins)
                assert output.grad_fn.reuse_expanded_kv is enabled
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                gradients = torch.autograd.grad(output, inputs, upstream)
                stop.record()
                stop.synchronize()
                mode = "combined" if enabled else "baseline"
                if repeat:
                    timings[mode].append(start.elapsed_time(stop))
                    peaks[mode].append(torch.cuda.max_memory_allocated() - allocated)
                observed = (output, *gradients)
                if wanted is None:
                    assert not enabled
                    wanted = tuple(tensor.detach().cpu() for tensor in observed)
                for name, got, expected in zip(("output", "dQ", "dK", "dV"), observed, wanted):
                    _bits_equal(got.cpu(), expected)
                assert not torch.equal(gradients[1][:, 0], gradients[1][:, 1])
                assert not torch.equal(gradients[2][:, 0], gradients[2][:, 1])
                del output, gradients, observed
        summary = {
            "q_shape": list(inputs[0].shape), "q_stride": list(inputs[0].stride()),
            "kv_stride": list(inputs[1].stride()), "kv_heads": kv_heads, "repeat": groups,
            "rank": rank, "origins": list(origins), "bitwise_all_replays": True,
            "chunk": min(128, length // 2), "selected_slots": min(512, length // 4) * 4 + 3,
            "chunks": math.ceil(length / min(128, length // 2)),
            "backward_ms": timings, "incremental_peak_bytes": peaks,
            "median_speedup": statistics.median(timings["baseline"]) / statistics.median(timings["combined"]),
        }
        record_property("expanded_kv_combined_gate", json.dumps(summary, sort_keys=True))
        print(json.dumps(summary, sort_keys=True))
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
