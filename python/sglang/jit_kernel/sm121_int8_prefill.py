# SPDX-License-Identifier: Apache-2.0
"""Fixed-schedule SM121 G128 INT8 prefill candidate, without weight unpacking.

Weights are rounded to BF16 after FP32 q*scale, before BF16 Tensor Core GEMM
with FP32 accumulation. Numerical/performance acceptance belongs to the caller;
this module does not enable dispatch, autotune, or perform import-time GPU work.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=None)
def _is_sm121(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (12, 1)


def eligible(x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor) -> bool:
    """Check only tensor/device metadata; never read or copy tensor contents."""
    return (
        x.is_cuda
        and q.is_cuda
        and scales.is_cuda
        and x.ndim == 2
        and q.ndim == 2
        and scales.ndim == 2
        and x.dtype == torch.bfloat16
        and q.dtype == torch.int8
        and scales.dtype == torch.bfloat16
        and x.device == q.device == scales.device
        and 128 <= x.shape[0] <= 1024
        and x.shape[1] == q.shape[1]
        and q.shape[1] in (640, 2560, 6144)
        and q.shape[0] > 0
        and scales.shape == (q.shape[0], q.shape[1] // 128)
        and x.is_contiguous()
        and q.is_contiguous()
        and scales.is_contiguous()
        and _is_sm121(x.device)
    )


@triton.jit
def _int8_prefill_kernel(
    X,
    Q,
    Scales,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    # Widen row addresses so positive N is not silently limited by N*K int32.
    weight_rows = columns.to(tl.int64)
    accumulator = tl.full((BM, BN), 0, tl.float32)

    # BK=64 or128 stays inside one G128 scale group. Both schedules retain
    # the BF16 dequantization boundary and were compared against FP32 GEMM.
    for block in range(K // BK):
        k_indices = block * BK + ks
        activation = tl.load(
            X + rows[:, None] * K + k_indices[None, :],
            mask=rows[:, None] < M,
            other=0,
        )
        quantized = tl.load(
            Q + weight_rows[None, :] * K + k_indices[:, None],
            mask=columns[None, :] < N,
            other=0,
        )
        scale = tl.load(
            Scales + weight_rows * (K // 128) + (block * BK) // 128,
            mask=columns < N,
            other=0,
        ).to(tl.float32)
        # This BF16 rounding boundary matches sm120_int8_unpack. Moving scale
        # after the dot or feeding FP32 dequantization to dot changes semantics.
        weight = (quantized.to(tl.float32) * scale[None, :]).to(
            tl.bfloat16, fp_downcast_rounding="rtne"
        )
        accumulator = tl.dot(
            activation,
            weight,
            accumulator,
            input_precision="ieee",
            out_dtype=tl.float32,
        )

    tl.store(
        Out + rows[:, None].to(tl.int64) * N + columns[None, :],
        accumulator.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        mask=(rows[:, None] < M) & (columns[None, :] < N),
    )


def sm121_int8_prefill(
    x: torch.Tensor, q: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Return BF16 x @ dequant(q, scales).T without bias on SM121 only.

    Requires contiguous CUDA BF16 x[M,K], INT8 q[N,K], BF16 scales[N,K/128]
    on one device, M=128..1024, K=640/2560/6144, N>0. M and N tails are
    masked. The only allocated tensor is the invocation-owned output; no
    dequantized matrix or workspace is cached. Warm each intended shape before
    CUDA Graph capture so compilation is outside capture/timing.
    """
    if not eligible(x, q, scales):
        raise ValueError(
            "sm121_int8_prefill requires contiguous BF16 x[M,K], INT8 q[N,K], "
            "BF16 scales[N,K/128] on one SM121 CUDA device, "
            "M=128..1024, K=640/2560/6144, N>0"
        )

    m, k = x.shape
    n = q.shape[0]
    # Fixed offline-accepted schedules; no runtime timing or autotuning.
    # Wider M tiles reuse weights; long-K large prefills use one G128 K tile.
    bm = 32 if m <= 256 else 64
    bk = 128 if k == 6144 and m >= 768 else 64
    with torch.cuda.device(x.device):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _int8_prefill_kernel[(triton.cdiv(m, bm), triton.cdiv(n, 64))](
            x,
            q,
            scales,
            out,
            m,
            n,
            k,
            BM=bm,
            BN=64,
            BK=bk,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
    return out
