"""Exact routed NVFP4/LoRA for up to 40 rows, with paired gate/up and fused activation.

Keep the original BK256/four-warp FP32 reductions, BF16 base/LoRA boundaries,
and M<=4 split-BN16 / M>=5 tiled-BN8 policy. The SiLU/multiply kernel retains
both BF16 rounding points; down A/base and stable route reduction are unchanged.
The row bound covers ten EAGLE requests at four target-verification rows each.
Larger row counts change the independent route grid, not the reduction tile.
All scratch is invocation-owned and graph safe; route validation stays on GPU.
The opt-in split finish/activation fusion avoids the gate/up BF16 temporary;
the separate kernels remain the isolated numerical oracle.
"""
from functools import lru_cache

import torch

from .native_routed_lora_serving import _kernels, _projection_kernels
from .sm121_candidates import (
    native_routed_finish_fusion_enabled,
    native_routed_input_reuse_enabled,
)


def eligible(adapter, hidden, ids, weights):
    """Metadata-only predicate; never copies routes or synchronizes the device."""
    return (
        adapter.ready
        and not torch.is_grad_enabled()
        and (adapter.experts, adapter.hidden, adapter.intermediate,
             adapter.top_k, adapter.rank) == (512, 2560, 640, 10, 4)
        and adapter.projection_warps == 4
        and hidden.ndim == 2 and 1 <= hidden.shape[0] <= 40
        and hidden.shape[1] == adapter.hidden
        and hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
        and hidden.device.type == "cuda" and hidden.device == adapter.w13.device
        and tuple(ids.shape) == (hidden.shape[0], adapter.top_k)
        and tuple(weights.shape) == tuple(ids.shape)
        and ids.dtype in (torch.int32, torch.int64)
        and weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and ids.device == hidden.device and weights.device == hidden.device
        and ids.is_contiguous() and weights.is_contiguous()
    )


@lru_cache(maxsize=1)
def _gate_up_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def project_a_pair(X, IDS, WEIGHTS, GA, UA, Z,
                       K: tl.constexpr, R: tl.constexpr, TOP: tl.constexpr,
                       E: tl.constexpr, COUNT: tl.constexpr, BK: tl.constexpr):
        route = tl.program_id(0)
        part = tl.program_id(1)
        raw_expert = tl.load(IDS + route)
        if part == 0:
            weight = tl.load(WEIGHTS + route).to(tl.float32)
            valid = ((raw_expert >= 0) & (raw_expert < E)) | ((raw_expert == -1) & (weight == 0))
            tl.device_assert(valid, "invalid routed expert ID or nonzero padding weight")
            tl.device_assert((weight >= 0) & (weight < float("inf")), "invalid routed weight")
        expert = tl.maximum(raw_expert, 0)
        a_ptr = tl.where(part == 0, GA, UA)
        rr = tl.arange(0, R)
        kk = tl.arange(0, BK)
        total = tl.full((R,), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + kk
            x = tl.load(X + (route // TOP) * K + k, k < K, 0).to(tl.float32)
            a = tl.load(a_ptr + (expert * R + rr[:, None]) * K + k[None, :],
                        k[None, :] < K, 0)
            total += tl.sum(a * x[None, :], 1)
        tl.store(Z + (part * COUNT + route) * R + rr, total)

    @triton.jit
    def finish_pair(acc, GB, UB, Z, Y, expert, route, n, part,
                    N: tl.constexpr, R: tl.constexpr, COUNT: tl.constexpr,
                    SCALE: tl.constexpr):
        rr = tl.arange(0, R)
        b_ptr = tl.where(part == 0, GB, UB)
        b = tl.load(b_ptr + (expert * N + n[:, None]) * R + rr[None, :],
                    n[:, None] < N, 0)
        z = tl.load(Z + (part * COUNT + route) * R + rr)
        delta = tl.sum(b * z[None, :], 1).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = acc.to(tl.bfloat16).to(tl.float32) + delta
        tl.store(Y + ((part * COUNT + route) * N) + n, result.to(tl.bfloat16), n < N)

    @triton.jit
    def project_base_pair(W, BS, GS, X, IDS, GB, UB, Z, Y, PARTIAL,
                          N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                          TOP: tl.constexpr, COUNT: tl.constexpr,
                          GATE_HALF: tl.constexpr, GS_WIDTH: tl.constexpr,
                          GATE_SCALE: tl.constexpr, SCALE: tl.constexpr,
                          BN: tl.constexpr, SPLIT_K: tl.constexpr,
                          BK: tl.constexpr = 256):
        route = tl.program_id(1)
        part = tl.program_id(0) // tl.cdiv(N, BN)
        n = (tl.program_id(0) % tl.cdiv(N, BN)) * BN + tl.arange(0, BN)
        expert = tl.maximum(tl.load(IDS + route), 0)
        half = tl.where(part == 0, GATE_HALF, 1 - GATE_HALF)
        gs_offset = tl.where(part == 0, GATE_SCALE, 1 - GATE_SCALE) if GS_WIDTH == 2 else 0
        wr = expert * (2 * N) + half * N + n
        global_scale = tl.load(GS + expert * GS_WIDTH + gs_offset)
        kk = tl.arange(0, BK)
        acc = tl.full((BN,), 0, tl.float32)
        if SPLIT_K:
            first = tl.program_id(2)
            end = first + 1
        else:
            first = 0
            end = tl.cdiv(K, BK)
        for start in range(first, end):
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
            x = tl.load(X + (route // TOP) * K + k, k < K, 0).to(tl.float32)
            partial = tl.sum(weight * x[None, :], 1)
            if SPLIT_K:
                tl.store(PARTIAL + (((part * COUNT + route) * tl.cdiv(K, BK) + start) * N) + n,
                         partial, n < N)
            else:
                acc += partial
        if not SPLIT_K:
            finish_pair(acc, GB, UB, Z, Y, expert, route, n, part, N, R, COUNT, SCALE)

    @triton.jit
    def finish_split_pair(PARTIAL, IDS, GB, UB, Z, Y,
                          N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                          COUNT: tl.constexpr, SCALE: tl.constexpr, BN: tl.constexpr):
        route = tl.program_id(1)
        part = tl.program_id(0) // tl.cdiv(N, BN)
        n = (tl.program_id(0) % tl.cdiv(N, BN)) * BN + tl.arange(0, BN)
        expert = tl.maximum(tl.load(IDS + route), 0)
        acc = tl.full((BN,), 0, tl.float32)
        for start in range(tl.cdiv(K, 256)):
            acc += tl.load(PARTIAL + (((part * COUNT + route) * tl.cdiv(K, 256) + start) * N) + n,
                           n < N, 0)
        finish_pair(acc, GB, UB, Z, Y, expert, route, n, part, N, R, COUNT, SCALE)

    return project_a_pair, project_base_pair, finish_split_pair


@lru_cache(maxsize=1)
def _activation_kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def activate_pair(PAIR, X, SIZE: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        gate = tl.load(PAIR + offsets, offsets < SIZE, 0).to(tl.float32)
        up = tl.load(PAIR + SIZE + offsets, offsets < SIZE, 0).to(tl.float32)
        silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
        rounded = silu.to(tl.bfloat16).to(tl.float32)
        tl.store(X + offsets, (rounded * up).to(tl.bfloat16), offsets < SIZE)

    return activate_pair


@lru_cache(maxsize=1)
def _finish_split_activation_kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def finish(acc, B, Z, expert, route, n, part,
               N: tl.constexpr, R: tl.constexpr, COUNT: tl.constexpr,
               SCALE: tl.constexpr):
        # Same [BN, R] four-warp reduction and casts as finish_pair.
        rr = tl.arange(0, R)
        b = tl.load(B + (expert * N + n[:, None]) * R + rr[None, :],
                    n[:, None] < N, 0)
        z = tl.load(Z + (part * COUNT + route) * R + rr)
        delta = tl.sum(b * z[None, :], 1).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = acc.to(tl.bfloat16).to(tl.float32) + delta
        return result.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def finish_activate(PARTIAL, IDS, GB, UB, Z, X,
                        N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                        COUNT: tl.constexpr, SCALE: tl.constexpr,
                        BN: tl.constexpr):
        route = tl.program_id(1)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        expert = tl.maximum(tl.load(IDS + route), 0)
        gate_acc = tl.full((BN,), 0, tl.float32)
        up_acc = tl.full((BN,), 0, tl.float32)
        # Independent, ascending BK256 sums, not a new combined reduction.
        for start in range(tl.cdiv(K, 256)):
            gate_acc += tl.load(PARTIAL + ((route * tl.cdiv(K, 256) + start) * N) + n,
                                n < N, 0)
            up_acc += tl.load(PARTIAL + (((COUNT + route) * tl.cdiv(K, 256) + start) * N) + n,
                              n < N, 0)
        gate = finish(gate_acc, GB, Z, expert, route, n, 0, N, R, COUNT, SCALE)
        up = finish(up_acc, UB, Z, expert, route, n, 1, N, R, COUNT, SCALE)
        silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
        rounded = silu.to(tl.bfloat16).to(tl.float32)
        tl.store(X + route * N + n, (rounded * up).to(tl.bfloat16), n < N)

    return finish_activate


def forward(adapter, hidden, ids, weights):
    """Return BF16 [M,H]; ineligible calls raise, never recursively fall back."""
    if not eligible(adapter, hidden, ids, weights):
        raise ValueError("decode helper requires finalized resident 7183 rank4 geometry and M=1..40")
    m = hidden.shape[0]
    count, h, i, r = m * adapter.top_k, adapter.hidden, adapter.intermediate, adapter.rank
    split, bn = (True, 16) if m <= 4 else (False, 8)
    fuse_finish = split and native_routed_finish_fusion_enabled()
    reuse_inputs = native_routed_input_reuse_enabled()
    options = dict(num_warps=4, enable_fp_fusion=False, debug=True)
    z_pair = torch.empty((2, count, r), dtype=torch.float32, device=hidden.device)
    pair = None if fuse_finish else torch.empty((2, count, i), dtype=torch.bfloat16, device=hidden.device)
    z_down = z_pair[0]  # Reused only after the paired epilogue consumes Z.
    down = torch.empty((count, h), dtype=torch.bfloat16, device=hidden.device)
    out = torch.empty_like(hidden)
    partial = None
    if split:
        # Gate/up coexist until finish_pair; down reuses the same allocation.
        size = count * max(2 * i * ((h + 255) // 256), h * ((i + 255) // 256))
        partial = torch.empty(size, dtype=torch.float32, device=hidden.device)
    project_a_pair, project_base_pair, finish_pair = _gate_up_kernels()
    if reuse_inputs:
        from .native_routed_input_reuse import _reuse_kernels
        _reuse_kernels()[0][(count,)](
            hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"],
            z_pair, pair, h, r, adapter.top_k, adapter.experts, count, i, False, 1,
            **options)
    else:
        project_a_pair[(count, 2)](
            hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"], z_pair,
            h, r, adapter.top_k, adapter.experts, count, 256, **options)
    grid = (2 * ((i + bn - 1) // bn), count, (h + 255) // 256) if split else (
        2 * ((i + bn - 1) // bn), count)
    project_base_pair[grid](
        adapter.w13, adapter.bs13, adapter.gs13, hidden, ids,
        adapter.adapters["gate_b"], adapter.adapters["up_b"], z_pair, pair, partial,
        i, h, r, adapter.top_k, count, adapter.gate_half, adapter.gs_width,
        adapter.gate_scale, adapter.scale, bn, split, **options)
    activated = torch.empty((count, i), dtype=torch.bfloat16, device=hidden.device)
    if fuse_finish:
        _finish_split_activation_kernel()[((i + bn - 1) // bn, count)](
            partial, ids, adapter.adapters["gate_b"], adapter.adapters["up_b"], z_pair, activated,
            i, h, r, count, adapter.scale, bn, **options)
    else:
        if split:
            finish_pair[(2 * ((i + bn - 1) // bn), count)](
                partial, ids, adapter.adapters["gate_b"], adapter.adapters["up_b"], z_pair, pair,
                i, h, r, count, adapter.scale, bn, **options)
        _activation_kernel()[((count * i + 255) // 256,)](
            pair, activated, count * i, 256, **options)
    project_a, _, reduce_routes, _ = _kernels()
    project_a[(count,)](
        activated, ids, adapter.adapters["down_a"], z_down, i, r,
        adapter.top_k, adapter.experts, False, 256, **options)
    project_base, finish_split = _projection_kernels()
    grid = ((h + bn - 1) // bn, count, (i + 255) // 256) if split else (
        (h + bn - 1) // bn, count)
    project_base[grid](
        adapter.w2, adapter.bs2, adapter.gs2, activated, ids, adapter.adapters["down_b"],
        z_down, down, partial, h, i, r, adapter.top_k, adapter.experts, False,
        h, 0, 1, 0, adapter.scale, bn, split, **options)
    if split:
        finish_split[((h + bn - 1) // bn, count)](
            partial, ids, adapter.adapters["down_b"], z_down, down,
            h, i, r, adapter.scale, bn, **options)
    if reuse_inputs:
        from .native_routed_input_reuse import reduce_routes_reusing_order
        reduce_routes_reusing_order(adapter, down, ids, weights, out)
    else:
        reduce_routes[((h + 255) // 256, m)](
            down, ids, weights, out, h, adapter.top_k,
            1 << (adapter.top_k - 1).bit_length(), 256,
            num_warps=4, enable_fp_fusion=False)
    return out
