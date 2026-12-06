"""Opt-in, invocation-owned reuse for exact native routed LoRA.

Only hidden tiles and route metadata are shared; weights and projections are not
cached across calls. BK256/four-warp FP32 trees and BF16 boundaries stay intact.
The old kernels remain the oracle until isolated compiled acceptance succeeds.
"""
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _reuse_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def project_a_pair_shared(X, IDS, WEIGHTS, GA, UA, Z, PAD_OUT,
                              K: tl.constexpr, R: tl.constexpr, TOP: tl.constexpr,
                              E: tl.constexpr, COUNT: tl.constexpr,
                              N: tl.constexpr, ZERO_PAD: tl.constexpr,
                              BP: tl.constexpr, BK: tl.constexpr = 256):
        route = tl.program_id(0)
        raw_expert = tl.load(IDS + route)
        weight = tl.load(WEIGHTS + route).to(tl.float32)
        valid = ((raw_expert >= 0) & (raw_expert < E)) | ((raw_expert == -1) & (weight == 0))
        tl.device_assert(valid, "invalid routed expert ID or nonzero padding weight")
        tl.device_assert((weight >= 0) & (weight < float("inf")), "invalid routed weight")
        # Clamping protects the load address even for an assertion-failing input.
        expert = tl.minimum(tl.maximum(raw_expert, 0), E - 1)
        if not ZERO_PAD or ((raw_expert >= 0) & (raw_expert < E)):
            kk = tl.arange(0, BK)
            for block in tl.static_range(R // 4):
                rr = block * 4 + tl.arange(0, 4)
                gate = tl.full((4,), 0, tl.float32)
                up = tl.full((4,), 0, tl.float32)
                for start in range(tl.cdiv(K, BK)):
                    k = start * BK + kk
                    x = tl.load(X + (route // TOP) * K + k, k < K, 0).to(tl.float32)
                    ga = tl.load(GA + (expert * R + rr[:, None]) * K + k[None, :],
                                 k[None, :] < K, 0)
                    ua = tl.load(UA + (expert * R + rr[:, None]) * K + k[None, :],
                                 k[None, :] < K, 0)
                    gate += tl.sum(ga * x[None, :], 1)
                    up += tl.sum(ua * x[None, :], 1)
                tl.store(Z + route * R + rr, gate)
                tl.store(Z + (COUNT + route) * R + rr, up)
        elif ZERO_PAD:
            n = tl.arange(0, BP)
            tl.store(PAD_OUT + route * N + n, 0, n < N)
            tl.store(PAD_OUT + (COUNT + route) * N + n, 0, n < N)
            pad_rr = tl.arange(0, R)
            tl.store(Z + route * R + pad_rr, 0)
            tl.store(Z + (COUNT + route) * R + pad_rr, 0)

    @triton.jit
    def plan_reduction(IDS, WEIGHTS, ORDER, ORDERED_WEIGHTS,
                       TOP: tl.constexpr, E: tl.constexpr, BT: tl.constexpr):
        token = tl.program_id(0)
        slots = tl.arange(0, BT)
        ids = tl.load(IDS + token * TOP + slots, slots < TOP, 0)
        weights = tl.load(WEIGHTS + token * TOP + slots, slots < TOP, 0).to(tl.float32)
        valid = ((ids >= 0) & (ids < E)) | ((ids == -1) & (weights == 0))
        tl.device_assert(valid, "invalid routed expert ID or nonzero padding weight")
        tl.device_assert((weights >= 0) & (weights < float("inf")), "invalid routed weight")
        keys = tl.where(slots < TOP, tl.maximum(ids, 0) * TOP + slots, 2147483647)
        previous = tl.full((), -1, keys.dtype)
        for position in range(TOP):
            key = tl.min(tl.where(keys > previous, keys, 2147483647), 0)
            slot = key % TOP
            weight = tl.load(WEIGHTS + token * TOP + slot).to(tl.bfloat16)
            tl.store(ORDER + token * TOP + position, slot.to(tl.int32))
            tl.store(ORDERED_WEIGHTS + token * TOP + position, weight)
            previous = key

    @triton.jit
    def reduce_planned(Y, ORDER, WEIGHTS, OUT, H: tl.constexpr,
                       TOP: tl.constexpr, BN: tl.constexpr):
        token = tl.program_id(1)
        columns = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.full((BN,), 0, tl.float32)
        for position in range(TOP):
            slot = tl.load(ORDER + token * TOP + position)
            weight = tl.load(WEIGHTS + token * TOP + position).to(tl.float32)
            value = tl.load(Y + (token * TOP + slot) * H + columns,
                            columns < H, 0).to(tl.float32)
            weighted = (value * weight).to(tl.bfloat16).to(tl.float32)
            acc = (acc + weighted).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + token * H + columns, acc.to(tl.bfloat16), columns < H)

    @triton.jit
    def count_validated_routes(IDS, WEIGHTS, COUNTS, COUNT: tl.constexpr, E: tl.constexpr):
        route = tl.program_id(0) * 256 + tl.arange(0, 256)
        expert = tl.load(IDS + route, route < COUNT, 0)
        weight = tl.load(WEIGHTS + route, route < COUNT, 0).to(tl.float32)
        valid = ((expert >= 0) & (expert < E)) | ((expert == -1) & (weight == 0))
        tl.device_assert(valid, "invalid routed expert ID or nonzero padding weight")
        tl.device_assert((weight >= 0) & (weight < float("inf")), "invalid routed weight")
        active = (route < COUNT) & (expert >= 0) & (expert < E)
        expert = tl.minimum(tl.maximum(expert, 0), E - 1).to(tl.int32)
        tl.atomic_add(COUNTS + expert, 1, active, sem="relaxed")

    return project_a_pair_shared, plan_reduction, reduce_planned, count_validated_routes


def reduce_routes_reusing_order(adapter, down, ids, weights, out):
    """Build a fresh GPU plan each call/replay; no pointer-identity cache."""
    _, plan, reduce, _ = _reuse_kernels()
    order = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    ordered_weights = torch.empty(ids.shape, dtype=torch.bfloat16, device=ids.device)
    plan[(ids.shape[0],)](
        ids, weights, order, ordered_weights, adapter.top_k, adapter.experts,
        1 << (adapter.top_k - 1).bit_length(), num_warps=4, debug=True)
    reduce[((adapter.hidden + 255) // 256, ids.shape[0])](
        down, order, ordered_weights, out, adapter.hidden, adapter.top_k, 256,
        num_warps=4, enable_fp_fusion=False)
