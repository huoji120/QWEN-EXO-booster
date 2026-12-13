"""Opt-in same-expert multi-route BF16 MMA experiment for SM120/SM121.

Sixteen REAL route slots share a decoded NVFP4 weight tile. Groups with fewer
than eight live rows retain the existing four-row ordered FP32 projection;
empty groups perform no projection. The GPU-only invocation-owned plan scatters
back to original route slots, including duplicate experts and padding.

Only dense base-projection reduction order changes. Original rank-four A/B blocks,
E2M1 * (block_scale * global_scale) -> BF16, activation BF16 boundaries, and
stable expert/slot BF16 reduction remain. This is not a bitwise-equivalent or
performance-accepted replacement. QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM defaults
off; auto dispatch is restricted to SM120/SM121 rank4/8/16 and M64..1024. No weight cache,
CPU route inspection, shared mutable scratch, TF32, or per-route padded MMA.
"""
from functools import lru_cache

import torch
import torch.nn.functional as F

from .native_routed_prefill import _grouped_kernels, validate as validate_prefill

GROUP_M = 16
MIN_DENSE_ROWS = 8


def validate(adapter, hidden, ids, weights):
    """Host metadata only; route values are checked on the GPU by the planner."""
    validate_prefill(adapter, hidden, ids, weights)
    if (torch.cuda.get_device_capability(hidden.device) not in ((12, 0), (12, 1))
            or adapter.rank not in (4, 8, 16)
            or (adapter.experts, adapter.hidden, adapter.intermediate, adapter.top_k)
            != (512, 2560, 640, 10)
            or not 64 <= hidden.shape[0] <= 1024):
        raise ValueError("grouped GEMM requires SM120/SM121 rank4/8/16 512/2560/640/top10 M64..1024")


def eligible(adapter, hidden, ids, weights):
    try:
        validate(adapter, hidden, ids, weights)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False
    return True


@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def plan_offsets(COUNTS, OFFSETS, SORTED_STARTS, E: tl.constexpr, BE: tl.constexpr,
                     BM: tl.constexpr):
        expert = tl.arange(0, BE)
        count = tl.load(COUNTS + expert, expert < E, 0)
        tiles = tl.cdiv(count, BM)
        offsets = (tl.cumsum(tiles, 0) - tiles) * BM
        tl.store(OFFSETS + expert, offsets, expert < E)
        tl.store(SORTED_STARTS + expert, tl.cumsum(count, 0) - count, expert < E)

    @triton.jit
    def scatter_sorted(SORTED_EXPERTS, ORIGINAL_SLOTS, STARTS, OFFSETS, ROUTES,
                       COUNT: tl.constexpr, E: tl.constexpr):
        pos = tl.program_id(0) * 256 + tl.arange(0, 256)
        expert = tl.load(SORTED_EXPERTS + pos, pos < COUNT, E)
        valid = (expert >= 0) & (expert < E) & (pos < COUNT)
        safe = tl.maximum(0, tl.minimum(expert, E - 1))
        first = tl.load(STARTS + safe)
        base = tl.load(OFFSETS + safe)
        original = tl.load(ORIGINAL_SLOTS + pos, valid, 0).to(tl.int32)
        tl.store(ROUTES + base + pos - first, original, valid)

    @triton.jit
    def project_dense(W, BS, GS, X, IDS, ROUTES, B, Z, Y,
                      N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                      TOP: tl.constexpr, COMMON: tl.constexpr,
                      WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                      GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                      SCALE: tl.constexpr, BM: tl.constexpr,
                      MIN_ROWS: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        tile = tl.program_id(1)
        # Contiguous per-expert slots prove all preceding rows are live.
        dense = tl.load(ROUTES + tile * BM + MIN_ROWS - 1) >= 0
        if dense:
            m = tl.arange(0, BM)
            routes = tl.load(ROUTES + tile * BM + m)
            route0 = tl.load(ROUTES + tile * BM)
            expert = tl.load(IDS + route0)
            rows = tl.maximum(routes, 0)
            if COMMON:
                rows = rows // TOP
            n = tl.program_id(0) * BN + tl.arange(0, BN)
            kk = tl.arange(0, BK)
            wr = expert * WROWS + ROW_OFFSET + n
            global_scale = tl.load(GS + expert * GS_WIDTH + GS_OFFSET)
            acc = tl.full((BM, BN), 0, tl.float32)
            for start in range(tl.cdiv(K, BK)):
                k = start * BK + kk
                mask = (k[:, None] < K) & (n[None, :] < N)
                byte = tl.load(W + wr[None, :] * (K // 2) + k[:, None] // 2,
                               mask, 0)
                code = ((byte >> ((k[:, None] % 2) * 4)) & 15).to(tl.uint32)
                mag = code & 7
                bits = tl.where(mag < 2, tl.where(mag == 1, 0x3f000000, 0),
                                (mag << 22) + 0x3f000000)
                value = (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)
                block_scale = tl.load(
                    BS + wr[None, :] * (K // 16) + k[:, None] // 16,
                    mask, 0.0).to(tl.float32)
                weight = (value * (block_scale * global_scale)).to(tl.bfloat16)
                x = tl.load(X + rows[:, None] * K + k[None, :],
                            (routes[:, None] >= 0) & (k[None, :] < K), 0)
                acc = tl.dot(x, weight, acc, input_precision="ieee", out_dtype=tl.float32)
            rr = tl.arange(0, 4)
            b = tl.load(B + (expert * N + n[:, None]) * R + rr[None, :],
                        n[:, None] < N, 0)
            z = tl.load(Z + tl.maximum(routes, 0)[:, None] * R + rr[None, :],
                        routes[:, None] >= 0, 0)
            # Preserve each original four-wide FP32 tree, then add blocks in
            # training order BEFORE the single BF16 cast and scale boundary.
            # A single rank8/16 reduction or independently rounded blocks differ.
            delta = tl.sum(b[None, :, :] * z[:, None, :], 2)
            for block in tl.static_range(1, R // 4):
                columns = block * 4 + rr
                b = tl.load(B + (expert * N + n[:, None]) * R + columns[None, :],
                            n[:, None] < N, 0)
                z = tl.load(Z + tl.maximum(routes, 0)[:, None] * R + columns[None, :],
                            routes[:, None] >= 0, 0)
                delta = delta + tl.sum(b[None, :, :] * z[:, None, :], 2)
            delta = delta.to(tl.bfloat16).to(tl.float32)
            delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
            result = acc.to(tl.bfloat16).to(tl.float32) + delta
            tl.store(Y + tl.maximum(routes, 0)[:, None] * N + n[None, :],
                     result.to(tl.bfloat16), (routes[:, None] >= 0) & (n[None, :] < N))

    @triton.jit
    def gather_sparse(COUNTS, OFFSETS, ROUTES, SPARSE,
                      BM: tl.constexpr, MIN_ROWS: tl.constexpr):
        expert = tl.program_id(0)
        lane = tl.arange(0, MIN_ROWS)
        count = tl.load(COUNTS + expert)
        start = tl.load(OFFSETS + expert)
        tail = count % BM
        # Only the short final group belongs to the ordered sparse projector.
        # Two four-row tiles per expert bound its grid, independent of M.
        route = tl.load(ROUTES + start + count - tail + lane,
                        (tail < MIN_ROWS) & (lane < tail), -1)
        tl.store(SPARSE + expert * MIN_ROWS + lane, route)

    return plan_offsets, project_dense, gather_sparse, scatter_sorted


def plan_routes(adapter, hidden, ids, weights):
    """Return GPU (counts, offsets, routes), with -1 in every padding slot.

    Within an expert, retain original slot order: a different atomic insertion
    order could move a route between the MMA tile and the scalar tail, changing
    its rounding across replays. Capacity remains fixed from host metadata.
    """
    validate(adapter, hidden, ids, weights)
    from .native_routed_lora_serving import _kernels as serving_kernels

    count_routes = _grouped_kernels()[0]
    count = hidden.shape[0] * adapter.top_k
    tiles = (count + (GROUP_M - 1) * min(adapter.experts, count)) // GROUP_M
    counts = torch.zeros(adapter.experts, dtype=torch.int32, device=hidden.device)
    offsets = torch.empty_like(counts)
    routes = torch.full((tiles * GROUP_M,), -1, dtype=torch.int32, device=hidden.device)
    serving_kernels()[3][((count + 255) // 256,)](
        ids, weights, count, adapter.experts, num_warps=4, debug=True)
    count_routes[((count + 255) // 256,)](
        ids, counts, count, adapter.experts, num_warps=4)
    starts = torch.empty_like(counts)
    _kernels()[0][(1,)](counts, offsets, starts, adapter.experts,
                       1 << (adapter.experts - 1).bit_length(), GROUP_M, num_warps=4)
    flat = ids.reshape(-1).to(torch.int32)
    sorted_ids, original = torch.sort(torch.where(flat < 0, adapter.experts, flat), stable=True)
    _kernels()[3][((count + 255) // 256,)](
        sorted_ids, original, starts, offsets, routes, count, adapter.experts, num_warps=4)
    return counts, offsets, routes


def forward(adapter, hidden, ids, weights):
    """Full routed gate/up/SiLU/down/LoRA/reduce; includes all planning costs."""
    from .native_routed_lora_serving import _kernels as serving_kernels

    counts, offsets, routes = plan_routes(adapter, hidden, ids, weights)
    _, _, _, project_sparse, project_a = _grouped_kernels()
    _, project_dense, gather_sparse, _ = _kernels()
    sparse_routes = torch.empty((adapter.experts * MIN_DENSE_ROWS,),
                                dtype=torch.int32, device=hidden.device)
    gather_sparse[(adapter.experts,)](
        counts, offsets, routes, sparse_routes, GROUP_M, MIN_DENSE_ROWS,
        num_warps=4)
    reduce_routes = serving_kernels()[2]
    count = hidden.shape[0] * adapter.top_k
    tiles = routes.numel() // GROUP_M
    z = torch.empty((count, adapter.rank), dtype=torch.float32, device=hidden.device)
    gate = torch.empty((count, adapter.intermediate), dtype=hidden.dtype, device=hidden.device)
    up = torch.empty_like(gate)
    down = torch.empty((count, adapter.hidden), dtype=hidden.dtype, device=hidden.device)
    out = torch.empty_like(hidden)

    def project(part, x, target, w, bs, gs, n, k, common,
                wrows, row_offset, gs_width, gs_offset):
        project_a[(count,)](
            x, ids, adapter.adapters[part + "_a"], z, target,
            k, adapter.rank, adapter.top_k, adapter.experts, common,
            n, 1 << (n - 1).bit_length(),
            num_warps=4, enable_fp_fusion=False, debug=True)
        args = (w, bs, gs, x, ids, routes, adapter.adapters[part + "_b"], z, target,
                n, k, adapter.rank, adapter.top_k, common, wrows, row_offset,
                gs_width, gs_offset, adapter.scale, GROUP_M, MIN_DENSE_ROWS)
        project_dense[((n + 31) // 32, tiles)](
            *args, 32, 64, num_warps=4, enable_fp_fusion=False, debug=True)
        project_sparse[((n + 7) // 8, adapter.experts * (MIN_DENSE_ROWS // 4))](
            w, bs, gs, x, ids, sparse_routes, adapter.adapters[part + "_b"], z, target,
            n, k, adapter.rank, adapter.top_k, common, wrows, row_offset,
            gs_width, gs_offset, adapter.scale,
            num_warps=4, enable_fp_fusion=False, debug=True)

    project("gate", hidden, gate, adapter.w13, adapter.bs13, adapter.gs13,
            adapter.intermediate, adapter.hidden, True, 2 * adapter.intermediate,
            adapter.gate_half * adapter.intermediate, adapter.gs_width, adapter.gate_scale)
    project("up", hidden, up, adapter.w13, adapter.bs13, adapter.gs13,
            adapter.intermediate, adapter.hidden, True, 2 * adapter.intermediate,
            (1 - adapter.gate_half) * adapter.intermediate, adapter.gs_width,
            1 - adapter.gate_scale if adapter.gs_width == 2 else 0)
    activated = F.silu(gate) * up
    project("down", activated, down, adapter.w2, adapter.bs2, adapter.gs2,
            adapter.hidden, adapter.intermediate, False, adapter.hidden, 0, 1, 0)
    reduce_routes[((adapter.hidden + 255) // 256, hidden.shape[0])](
        down, ids, weights, out, adapter.hidden, adapter.top_k,
        1 << (adapter.top_k - 1).bit_length(), 256,
        num_warps=4, enable_fp_fusion=False)
    return out
