"""Grouped, graph-safe routed NVFP4 prefill without changing arithmetic precision.

Four routes for one expert share each decoded BN8/BK256 weight tile. Each
route keeps a separate two-dimensional FP32 reduction (four warps), the original
ordered K-block accumulation, and every original BF16 projection/LoRA boundary.
No tensor cores, weight conversion cache, route dropping, or atomic output sums.
Compiled zero-difference acceptance is required: source-level reduction equality
alone does not establish that Triton chose the same reduction layout.

The planner is invocation-owned and GPU-only. Its fixed capacity is derived from
input metadata, not route values. Atomic placement may reorder grouped routes,
but outputs scatter to original route slots before stable expert+slot reduction.
Padding routes bypass expert work and explicitly write zero projection outputs.
Use ``eligible`` for dispatch; ``forward`` never invokes an adapter fallback.
"""
from functools import lru_cache

import torch
import torch.nn.functional as F

from .sm121_candidates import native_routed_input_reuse_enabled


@lru_cache(maxsize=1)
def _grouped_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def count_routes(IDS, COUNTS, COUNT: tl.constexpr, E: tl.constexpr):
        route = tl.program_id(0) * 256 + tl.arange(0, 256)
        expert = tl.load(IDS + route, route < COUNT, 0)
        valid = (route < COUNT) & (expert >= 0) & (expert < E)
        # The separate validator asserts invalid IDs. Clamp here too so an
        # invalid request cannot index planner scratch outside its allocation.
        expert = tl.minimum(tl.maximum(expert, 0), E - 1).to(tl.int32)
        tl.atomic_add(COUNTS + expert, 1, valid, sem="relaxed")

    @triton.jit
    def plan_offsets(COUNTS, OFFSETS, E: tl.constexpr, BE: tl.constexpr):
        expert = tl.arange(0, BE)
        count = tl.load(COUNTS + expert, expert < E, 0)
        tiles = tl.cdiv(count, 4)
        offsets = (tl.cumsum(tiles, 0) - tiles) * 4
        tl.store(OFFSETS + expert, offsets, expert < E)
        tl.store(COUNTS + expert, 0, expert < E)

    @triton.jit
    def scatter_routes(IDS, COUNTS, OFFSETS, ROUTES,
                       COUNT: tl.constexpr, E: tl.constexpr):
        route = tl.program_id(0) * 256 + tl.arange(0, 256)
        expert = tl.load(IDS + route, route < COUNT, 0)
        valid = (route < COUNT) & (expert >= 0) & (expert < E)
        expert = tl.minimum(tl.maximum(expert, 0), E - 1).to(tl.int32)
        slot = tl.atomic_add(COUNTS + expert, 1, valid, sem="relaxed")
        start = tl.load(OFFSETS + expert)
        tl.store(ROUTES + start + slot, route, valid)

    @triton.jit
    def project_a_valid(X, IDS, A, Z, PAD_OUT, K: tl.constexpr, R: tl.constexpr,
                        TOP: tl.constexpr, E: tl.constexpr, COMMON: tl.constexpr,
                        N: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr = 256):
        route = tl.program_id(0)
        expert = tl.load(IDS + route)
        rr = tl.arange(0, R)
        total = tl.full((R,), 0, tl.float32)
        if (expert >= 0) & (expert < E):
            kk = tl.arange(0, BK)
            row = route // TOP if COMMON else route
            for start in range(tl.cdiv(K, BK)):
                k = start * BK + kk
                x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
                a = tl.load(A + (expert * R + rr[:, None]) * K + k[None, :],
                            k[None, :] < K, 0)
                total += tl.sum(a * x[None, :], 1)
        else:
            n = tl.arange(0, BP)
            tl.store(PAD_OUT + route * N + n, 0, n < N)
        tl.store(Z + route * R + rr, total)

    @triton.jit
    def finish(acc, B, Z, Y, expert, route, n,
               N: tl.constexpr, R: tl.constexpr, SCALE: tl.constexpr):
        rr = tl.arange(0, R)
        b = tl.load(B + (expert * N + n[:, None]) * R + rr[None, :],
                    n[:, None] < N, 0)
        z = tl.load(Z + tl.maximum(route, 0) * R + rr, route >= 0, 0)
        delta = tl.sum(b * z[None, :], 1).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = acc.to(tl.bfloat16).to(tl.float32) + delta
        tl.store(Y + tl.maximum(route, 0) * N + n, result.to(tl.bfloat16),
                 (route >= 0) & (n < N))

    @triton.jit
    def project_rows(W, BS, GS, X, B, Z, Y, expert,
                     route0, route1, route2, route3,
                     N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                     TOP: tl.constexpr, COMMON: tl.constexpr,
                     WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                     GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                     SCALE: tl.constexpr, ACTIVE_ROWS: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr):
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        wr = expert * WROWS + ROW_OFFSET + n
        global_scale = tl.load(GS + expert * GS_WIDTH + GS_OFFSET)
        row0 = route0 // TOP if COMMON else route0
        if ACTIVE_ROWS > 1:
            row1 = route1 // TOP if COMMON else route1
        if ACTIVE_ROWS > 2:
            row2 = route2 // TOP if COMMON else route2
        if ACTIVE_ROWS > 3:
            row3 = route3 // TOP if COMMON else route3
        acc0 = tl.full((BN,), 0, tl.float32)
        if ACTIVE_ROWS > 1:
            acc1 = tl.full((BN,), 0, tl.float32)
        if ACTIVE_ROWS > 2:
            acc2 = tl.full((BN,), 0, tl.float32)
        if ACTIVE_ROWS > 3:
            acc3 = tl.full((BN,), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + kk
            mask = (n[:, None] < N) & (k[None, :] < K)
            byte = tl.load(W + wr[:, None] * (K // 2) + k[None, :] // 2, mask, 0)
            code = ((byte >> ((k[None, :] % 2) * 4)) & 15).to(tl.uint32)
            mag = code & 7
            bits = tl.where(mag < 2, tl.where(mag == 1, 0x3f000000, 0),
                            (mag << 22) + 0x3f000000)
            value = (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)
            block_scale = tl.load(BS + wr[:, None] * (K // 16) + k[None, :] // 16,
                                  mask, 0.0).to(tl.float32)
            weight = (value * (block_scale * global_scale)).to(tl.bfloat16).to(tl.float32)
            # Each constexpr specialization keeps the same [BN,BK] tree;
            # missing rows have no loads, arithmetic, or epilogue. The tile's
            # scalar occupancy dispatch is outside this ordered K loop.
            x0 = tl.load(X + row0 * K + k, k < K, 0).to(tl.float32)
            acc0 += tl.sum(weight * x0[None, :], 1)
            if ACTIVE_ROWS > 1:
                x1 = tl.load(X + row1 * K + k, k < K, 0).to(tl.float32)
                acc1 += tl.sum(weight * x1[None, :], 1)
            if ACTIVE_ROWS > 2:
                x2 = tl.load(X + row2 * K + k, k < K, 0).to(tl.float32)
                acc2 += tl.sum(weight * x2[None, :], 1)
            if ACTIVE_ROWS > 3:
                x3 = tl.load(X + row3 * K + k, k < K, 0).to(tl.float32)
                acc3 += tl.sum(weight * x3[None, :], 1)
        finish(acc0, B, Z, Y, expert, route0, n, N, R, SCALE)
        if ACTIVE_ROWS > 1:
            finish(acc1, B, Z, Y, expert, route1, n, N, R, SCALE)
        if ACTIVE_ROWS > 2:
            finish(acc2, B, Z, Y, expert, route2, n, N, R, SCALE)
        if ACTIVE_ROWS > 3:
            finish(acc3, B, Z, Y, expert, route3, n, N, R, SCALE)

    @triton.jit
    def project_grouped(W, BS, GS, X, IDS, ROUTES, B, Z, Y,
                        N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                        TOP: tl.constexpr, COMMON: tl.constexpr,
                        WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                        GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                        SCALE: tl.constexpr, BN: tl.constexpr = 8,
                        BK: tl.constexpr = 256):
        tile = tl.program_id(1)
        route0 = tl.load(ROUTES + tile * 4)
        # Planner fills each expert's slots contiguously: a valid last slot
        # proves all earlier slots in this tile are valid, including duplicates.
        # These scalar branches are uniform for the whole program, once/tile.
        if route0 >= 0:
            route1 = tl.load(ROUTES + tile * 4 + 1)
            route2 = tl.load(ROUTES + tile * 4 + 2)
            route3 = tl.load(ROUTES + tile * 4 + 3)
            expert = tl.load(IDS + route0)
            if route3 >= 0:
                project_rows(W, BS, GS, X, B, Z, Y, expert,
                    route0, route1, route2, route3, N, K, R, TOP, COMMON,
                    WROWS, ROW_OFFSET, GS_WIDTH, GS_OFFSET, SCALE, 4, BN, BK)
            elif route2 >= 0:
                project_rows(W, BS, GS, X, B, Z, Y, expert,
                    route0, route1, route2, route3, N, K, R, TOP, COMMON,
                    WROWS, ROW_OFFSET, GS_WIDTH, GS_OFFSET, SCALE, 3, BN, BK)
            elif route1 >= 0:
                project_rows(W, BS, GS, X, B, Z, Y, expert,
                    route0, route1, route2, route3, N, K, R, TOP, COMMON,
                    WROWS, ROW_OFFSET, GS_WIDTH, GS_OFFSET, SCALE, 2, BN, BK)
            else:
                project_rows(W, BS, GS, X, B, Z, Y, expert,
                    route0, route1, route2, route3, N, K, R, TOP, COMMON,
                    WROWS, ROW_OFFSET, GS_WIDTH, GS_OFFSET, SCALE, 1, BN, BK)

    return count_routes, plan_offsets, scatter_routes, project_grouped, project_a_valid


def validate(adapter, hidden, ids, weights):
    """Validate host metadata only; GPU route-value assertions run in forward."""
    if not adapter.ready:
        raise RuntimeError("routed weights have not completed postload")
    if torch.is_grad_enabled():
        raise RuntimeError("routed serving requires no_grad/inference_mode")
    if (adapter.rank != 4 or adapter.scale != 2.0 or adapter.experts < 1
            or adapter.hidden % 16 or adapter.intermediate % 16):
        raise ValueError("grouped prefill requires rank4 alpha8 raw NVFP4 geometry")
    if (hidden.device.type != "cuda" or hidden.device != adapter.w13.device
            or hidden.dtype != torch.bfloat16 or hidden.ndim != 2
            or hidden.shape[1] != adapter.hidden or not hidden.is_contiguous()
            or hidden.shape[0] < 9):
        raise ValueError("grouped prefill requires contiguous CUDA BF16 [M>=9,H]")
    shape = (hidden.shape[0], adapter.top_k)
    if (tuple(ids.shape) != shape or ids.dtype not in (torch.int32, torch.int64)
            or tuple(weights.shape) != shape
            or weights.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or ids.device != hidden.device or weights.device != hidden.device
            or not ids.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("invalid standard routed topk tensors")
    # Planner positions and the reference reduction sentinel use signed int32.
    if (hidden.shape[0] * adapter.top_k + 4 * adapter.experts >= 2147483647
            or adapter.experts * adapter.top_k >= 2147483647):
        raise ValueError("grouped route capacity exceeds int32 indexing")


def eligible(adapter, hidden, ids, weights):
    """Metadata-only dispatch predicate; invalid calls never receive a fallback."""
    try:
        validate(adapter, hidden, ids, weights)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return False
    return True


def forward(adapter, hidden, ids, weights):
    """Run full grouped gate/up/SiLU/down/ordered-reduce with all LoRA terms."""
    validate(adapter, hidden, ids, weights)
    reuse_inputs = native_routed_input_reuse_enabled()
    from .native_routed_lora_serving import _kernels

    _, _, reduce_routes, validate_routes = _kernels()
    count_routes, plan_offsets, scatter_routes, project_grouped, project_a = _grouped_kernels()
    count = hidden.shape[0] * adapter.top_k
    # For V valid routes, G=sum(ceil(count[e]/4)) satisfies
    # 4*G <= V + 3*min(experts,V) <= count + 3*min(experts,count).
    # This bounds every route distribution, including duplicates and padding,
    # without reading GPU counts or changing any nonempty group's computation.
    tiles = (count + 3 * min(adapter.experts, count)) // 4
    counts = torch.zeros(adapter.experts, dtype=torch.int32, device=hidden.device)
    offsets = torch.empty_like(counts)
    routes = torch.full((tiles * 4,), -1, dtype=torch.int32, device=hidden.device)
    if reuse_inputs:
        from .native_routed_input_reuse import _reuse_kernels
        _reuse_kernels()[3][((count + 255) // 256,)](
            ids, weights, counts, count, adapter.experts, num_warps=4, debug=True)
    else:
        validate_routes[((count + 255) // 256,)](
            ids, weights, count, adapter.experts, num_warps=4, debug=True)
        count_routes[((count + 255) // 256,)](
            ids, counts, count, adapter.experts, num_warps=4)
    plan_offsets[(1,)](counts, offsets, adapter.experts,
                       1 << (adapter.experts - 1).bit_length(), num_warps=4)
    scatter_routes[((count + 255) // 256,)](
        ids, counts, offsets, routes, count, adapter.experts, num_warps=4)
    if reuse_inputs:
        from .native_routed_input_reuse import _reuse_kernels
        z_pair = torch.empty((2, count, adapter.rank), dtype=torch.float32, device=hidden.device)
        pair = torch.empty((2, count, adapter.intermediate), dtype=hidden.dtype, device=hidden.device)
        gate, up = pair[0], pair[1]
        z = z_pair[0]  # Down reuses this only after both gate/up epilogues.
        _reuse_kernels()[0][(count,)](
            hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"],
            z_pair, pair, adapter.hidden, adapter.rank, adapter.top_k, adapter.experts,
            count, adapter.intermediate, True,
            1 << (adapter.intermediate - 1).bit_length(),
            num_warps=4, enable_fp_fusion=False, debug=True)
    else:
        z = torch.empty((count, adapter.rank), dtype=torch.float32, device=hidden.device)
        gate = torch.empty((count, adapter.intermediate), dtype=hidden.dtype, device=hidden.device)
        up = torch.empty_like(gate)
    down = torch.empty((count, adapter.hidden), dtype=hidden.dtype, device=hidden.device)
    out = torch.empty_like(hidden)
    for part, target, half, gs_offset in (
            ("gate", gate, adapter.gate_half, adapter.gate_scale),
            ("up", up, 1 - adapter.gate_half,
             1 - adapter.gate_scale if adapter.gs_width == 2 else 0)):
        if reuse_inputs:
            projection_z = z_pair[0 if part == "gate" else 1]
        else:
            projection_z = z
            project_a[(count,)](
                hidden, ids, adapter.adapters[part + "_a"], z, target,
                adapter.hidden, adapter.rank, adapter.top_k, adapter.experts, True,
                adapter.intermediate, 1 << (adapter.intermediate - 1).bit_length(),
                num_warps=4, enable_fp_fusion=False, debug=True)
        project_grouped[((adapter.intermediate + 7) // 8, tiles)](
            adapter.w13, adapter.bs13, adapter.gs13, hidden, ids, routes,
            adapter.adapters[part + "_b"], projection_z, target,
            adapter.intermediate, adapter.hidden, adapter.rank, adapter.top_k, True,
            2 * adapter.intermediate, half * adapter.intermediate,
            adapter.gs_width, gs_offset, adapter.scale,
            num_warps=4, enable_fp_fusion=False, debug=True)
    # Two separate BF16 boundaries match torch's original silu and multiply.
    if reuse_inputs:
        from .native_routed_decode_fast import _activation_kernel
        activated = torch.empty_like(gate)
        _activation_kernel()[((count * adapter.intermediate + 255) // 256,)](
            pair, activated, count * adapter.intermediate, 256,
            num_warps=4, enable_fp_fusion=False, debug=True)
    else:
        activated = F.silu(gate) * up
    project_a[(count,)](
        activated, ids, adapter.adapters["down_a"], z, down,
        adapter.intermediate, adapter.rank, adapter.top_k, adapter.experts, False,
        adapter.hidden, 1 << (adapter.hidden - 1).bit_length(),
        num_warps=4, enable_fp_fusion=False, debug=True)
    project_grouped[((adapter.hidden + 7) // 8, tiles)](
        adapter.w2, adapter.bs2, adapter.gs2, activated, ids, routes,
        adapter.adapters["down_b"], z, down,
        adapter.hidden, adapter.intermediate, adapter.rank, adapter.top_k, False,
        adapter.hidden, 0, 1, 0, adapter.scale,
        num_warps=4, enable_fp_fusion=False, debug=True)
    if reuse_inputs:
        from .native_routed_input_reuse import reduce_routes_reusing_order
        reduce_routes_reusing_order(adapter, down, ids, weights, out)
    else:
        reduce_routes[((adapter.hidden + 255) // 256, hidden.shape[0])](
            down, ids, weights, out, adapter.hidden, adapter.top_k,
            1 << (adapter.top_k - 1).bit_length(), 256,
            num_warps=4, enable_fp_fusion=False)
    return out
