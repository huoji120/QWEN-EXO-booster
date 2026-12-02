"""Opt-in SM121 routed BF16 Tensor Core experiment; NOT an exact projection.

Weights retain the reference E2M1 * (block_scale * global_scale) FP32
multiply order and BF16 decode boundary. BF16 dot operands accumulate in FP32,
but MMA changes the summation order from the reference BK256 reduction tree.
No TF32, weight cache, shared workspace, routing change, or adapter mutation.
Each route owns a padded 16-row MMA tile; only row zero contains its input.
This deliberately conservative first candidate needs actual-weight numerical
and full-forward B/C/B timing evidence before any deployment decision.
"""
from functools import lru_cache

import torch


def eligible(adapter, hidden, ids, weights):
    """Host-only geometry gate, after RoutedLoRA's layout validation."""
    return (
        hidden.device.type == "cuda"
        and torch.cuda.get_device_capability(hidden.device) == (12, 1)
        and (adapter.experts, adapter.hidden, adapter.intermediate, adapter.top_k)
        == (512, 2560, 640, 10)
        and adapter.rank == 4 and adapter.scale == 2.0
        and 1 <= hidden.shape[0] <= 1024
        and hidden.dtype == torch.bfloat16
        and ids.dtype in (torch.int32, torch.int64)
        and weights.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def project(W, BS, GS, X, IDS, B, Z, Y,
                N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                TOP: tl.constexpr, COMMON: tl.constexpr,
                WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                SCALE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        route = tl.program_id(1)
        expert = tl.maximum(tl.load(IDS + route), 0)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        m = tl.arange(0, 16)
        kk = tl.arange(0, BK)
        row = route // TOP if COMMON else route
        wr = expert * WROWS + ROW_OFFSET + n
        global_scale = tl.load(GS + expert * GS_WIDTH + GS_OFFSET)
        acc = tl.full((16, BN), 0, tl.float32)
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
            block_scale = tl.load(BS + wr[None, :] * (K // 16) + k[:, None] // 16,
                                  mask, 0.0).to(tl.float32)
            # Match reference parentheses and rounding; fusion is disabled at launch.
            weight = (value * (block_scale * global_scale)).to(tl.bfloat16)
            x = tl.load(X + row * K + k[None, :] + tl.zeros((16, 1), tl.int32),
                        (m[:, None] == 0) & (k[None, :] < K), 0).to(tl.bfloat16)
            # BF16 MMA, never TF32. FP32 accumulation is NOT the old reduction tree.
            acc = tl.dot(x, weight, acc, input_precision="ieee", out_dtype=tl.float32)
        base = tl.reshape(tl.gather(acc, tl.full((1, BN), 0, tl.int32), 0), (BN,))
        # Original rank4 product tree and all residual/base BF16 boundaries.
        rr = tl.arange(0, R)
        b = tl.load(B + (expert * N + n[:, None]) * R + rr[None, :],
                    n[:, None] < N, 0)
        z = tl.load(Z + route * R + rr)
        delta = tl.sum(b * z[None, :], 1).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = base.to(tl.bfloat16).to(tl.float32) + delta
        tl.store(Y + route * N + n, result.to(tl.bfloat16), n < N)

    return project


def project_base(adapter, W, BS, GS, X, IDS, B, Z, Y,
                 n, k, common, wrows, row_offset, gs_width, gs_offset, count):
    """Invocation-local projection; caller has validated geometry and routes."""
    bn, bk = 32, 64
    _kernel()[((n + bn - 1) // bn, count)](
        W, BS, GS, X, IDS, B, Z, Y, n, k, adapter.rank, adapter.top_k, common,
        wrows, row_offset, gs_width, gs_offset, adapter.scale, bn, bk,
        num_warps=4, enable_fp_fusion=False, debug=True)
