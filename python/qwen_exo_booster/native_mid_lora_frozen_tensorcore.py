"""Offline-only, default-off BF16 MMA candidate for frozen training linears.

BF16 operands are exact representations of the oracle's FP32 casts, but MMA's
reduction order is NOT the IEEE SGEMM reduction order. Admission requires exact
FP32 accumulator AND final BF16 comparisons for each actual shape/direction.
Shape admission is evidence for supplied tensors, not a universal equivalence
proof: callers must additionally gate full forward/loss/all gradients/next Adam.
No serving imports, persistent weight casts, autotuning, or global math changes.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import math
import statistics

import torch
from torch.nn import functional as F


_ACTIVE = ContextVar("training_frozen_bf16_mma", default=None)
_MAX_SHAPES = 256


@dataclass(frozen=True)
class ExactShapeAdmission:
    shapes: frozenset


def current_admission():
    return _ACTIVE.get()


@contextmanager
def use_exact_shape_candidate(admission):
    """Explicit offline opt-in; an empty gate result leaves every call unchanged."""
    if not isinstance(admission, ExactShapeAdmission) or len(admission.shapes) > _MAX_SHAPES:
        raise ValueError("frozen_mma_invalid_admission")
    token = _ACTIVE.set(admission)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _ieee_enabled():
    return (torch.get_float32_matmul_precision() == "highest"
            and not torch.backends.cuda.matmul.allow_tf32)


def _eligible(x, weight, bias):
    return (x.device.type == "cuda" and x.ndim == 2 and weight.ndim == 2
            and x.dtype == weight.dtype == torch.bfloat16
            and x.device == weight.device and x.is_contiguous() and weight.is_contiguous()
            and not weight.requires_grad and x.shape[0] > 0
            and (bias is None or (not bias.requires_grad and bias.device == x.device
                 and bias.ndim == 1 and bias.shape[0] == weight.shape[0]
                 and bias.dtype in (torch.float32, torch.bfloat16) and bias.is_contiguous())))


def _key(x, weight, bias, backward):
    return (str(x.device), torch.cuda.get_device_capability(x.device), torch.__version__,
            tuple(x.shape), tuple(weight.shape), str(bias.dtype) if bias is not None else None,
            bool(backward))


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gemm(X, W, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BACKWARD: tl.constexpr, BIAS: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(tl.cdiv(K, BK)):
            k = block * BK + kk
            a = tl.load(X + m[:, None] * K + k[None, :],
                        (m[:, None] < M) & (k[None, :] < K), 0)
            if BACKWARD:
                offsets = k[:, None] * N + n[None, :]
            else:
                offsets = n[None, :] * K + k[:, None]
            b = tl.load(W + offsets, (k[:, None] < K) & (n[None, :] < N), 0)
            acc = tl.dot(a, b, acc, input_precision="ieee", out_dtype=tl.float32,
                         max_num_imprecise_acc=0)
        if BIAS:
            acc = acc + tl.load(B + n, n < N, 0).to(tl.float32)[None, :]
        tl.store(Y + m[:, None] * N + n[None, :], acc,
                 (m[:, None] < M) & (n[None, :] < N))
    return gemm


def candidate_chunk(x, weight, bias=None, *, backward=False, output_dtype=torch.float32):
    """Unadmitted experiment entry: caller supplies an original <=128-row chunk.

    FP32 output exposes pre-rounding differences. BF16 output rounds once at
    store, matching the oracle's cast boundary, not necessarily its values.
    Bias is added in FP32 after MMA; F.linear may fuse it differently, so biased
    cases have separate gates. No backward-bias or trainable-weight support.
    """
    if (not _eligible(x, weight, bias) or x.shape[0] > 128
            or output_dtype not in (torch.float32, torch.bfloat16)
            or (backward and bias is not None)
            or x.shape[1] != weight.shape[0 if backward else 1]):
        raise ValueError("frozen_mma_chunk_contract")
    n = weight.shape[1 if backward else 0]
    output = torch.empty((x.shape[0], n), device=x.device, dtype=output_dtype)
    with torch.cuda.device(x.device):
        _kernel()[((x.shape[0] + 31) // 32, (n + 63) // 64)](
            x, weight, weight if bias is None else bias, output,
            x.shape[0], n, x.shape[1], backward, bias is not None, 32, 64, 32,
            num_warps=4, enable_fp_fusion=False)
    return output


def try_projection(inputs, weight, bias=None, *, backward=False, admission=None):
    """All-or-oracle dispatch; never pad/change original 128-row/tail geometry."""
    if admission is None or torch.is_grad_enabled():
        return None
    flat = inputs.reshape(-1, inputs.shape[-1])
    if not _eligible(flat, weight, bias) or not _ieee_enabled():
        return None
    if backward and bias is not None:
        return None
    for start in range(0, flat.shape[0], 128):
        chunk = flat[start:start + 128]
        if _key(chunk, weight, bias, backward) not in admission.shapes:
            return None
    n = weight.shape[1 if backward else 0]
    result = torch.empty((flat.shape[0], n), device=flat.device, dtype=flat.dtype)
    for start in range(0, flat.shape[0], 128):
        result[start:start + 128].copy_(candidate_chunk(
            flat[start:start + 128], weight, bias, backward=backward,
            output_dtype=torch.bfloat16))
    return result.reshape(*inputs.shape[:-1], n)


def _error(actual, expected):
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    delta = actual.float() - expected.float()
    # Bitwise comparison includes signed zero; nonfinite results never admit.
    exact = finite and torch.equal(actual.contiguous().view(torch.uint8),
                                   expected.contiguous().view(torch.uint8))
    return {"bitwise_equal": exact, "finite": finite,
            "max_abs": float(delta.abs().max()),
            "different_elements": int(torch.count_nonzero(actual != expected))}


def _timed(call, device, repeats, iterations):
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record(torch.cuda.current_stream(device))
        for _ in range(iterations):
            call()
        end.record(torch.cuda.current_stream(device))
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0 / iterations)
    if not all(math.isfinite(v) and v > 0 for v in samples):
        raise RuntimeError("frozen_mma_invalid_timing")
    return samples


@torch.no_grad()
def gate_actual_projection(inputs, weight, gradient, bias=None, *, repeats=5, iterations=10):
    """Actual tensors in, content-blind receipt + exact-shape admission out.

    Checks EVERY actual 128-row/tail chunk in forward and materialized dX.
    Times each distinct shape once, B/C/B, after warming both implementations;
    timing includes input casts/result rounding, excludes once-per-call frozen
    weight/bias casts shared by all oracle chunks. This isolates GEMM speed,
    not whole-projection/training speed. Repeated shapes are admitted only if
    all supplied data chunks match. Full-model/Adam admission remains external.
    """
    flat = inputs.reshape(-1, inputs.shape[-1])
    grad = gradient.reshape(-1, gradient.shape[-1])
    if (not _eligible(flat, weight, bias) or not _eligible(grad, weight, None)
            or flat.shape[1] != weight.shape[1]
            or tuple(gradient.shape) != (*inputs.shape[:-1], weight.shape[0])
            or repeats < 1 or iterations < 1 or not _ieee_enabled()):
        raise ValueError("frozen_mma_actual_gate_contract_or_non_ieee")
    w = weight.float()
    b = None if bias is None else bias.float()
    passed, failed, timed = set(), set(), set()
    rows = []
    with torch.cuda.device(inputs.device), torch.autocast(device_type="cuda", enabled=False):
        for backward, source in ((False, flat), (True, grad)):
            for start in range(0, source.shape[0], 128):
                chunk = source[start:start + 128]
                local_bias = None if backward else bias
                key = _key(chunk, weight, local_bias, backward)
                if len(passed | failed | {key}) > _MAX_SHAPES:
                    raise ValueError("frozen_mma_too_many_shapes")
                def oracle_fp32():
                    return chunk.float().matmul(w) if backward else F.linear(chunk.float(), w, b)
                def oracle():
                    return oracle_fp32().to(torch.bfloat16)
                def candidate():
                    return candidate_chunk(chunk, weight, local_bias, backward=backward,
                                           output_dtype=torch.bfloat16)
                expected = oracle_fp32()
                accumulator = _error(candidate_chunk(chunk, weight, local_bias, backward=backward), expected)
                final = _error(candidate(), expected.to(torch.bfloat16))
                if accumulator["bitwise_equal"] and final["bitwise_equal"]:
                    passed.add(key)
                else:
                    failed.add(key)
                row = {"direction": "dx" if backward else "forward", "start": start,
                       "shape": list(chunk.shape), "weight_shape": list(weight.shape),
                       "bias": local_bias is not None, "fp32": accumulator, "bf16": final}
                if key not in timed:
                    # JIT and allocator warming precede all three measured legs.
                    for _ in range(3):
                        oracle()
                        candidate()
                    before = _timed(oracle, inputs.device, repeats, iterations)
                    middle = _timed(candidate, inputs.device, repeats, iterations)
                    after = _timed(oracle, inputs.device, repeats, iterations)
                    row["timing_B_C_B"] = {"baseline_before_us": before, "candidate_us": middle,
                        "baseline_after_us": after,
                        "speedup": (statistics.median(before) + statistics.median(after))
                                   / (2 * statistics.median(middle)),
                        "baseline_drift_ratio": statistics.median(after) / statistics.median(before)}
                    timed.add(key)
                rows.append(row)
    admission = ExactShapeAdmission(frozenset(passed - failed))
    return {"gpu": torch.cuda.get_device_name(inputs.device), "torch": torch.__version__,
            "all_exact": not failed, "admitted_shapes": len(admission.shapes),
            "failed_shapes": len(failed), "chunks": rows,
            "full_model_and_adam_gate_required": True,
            "timing_excludes_once_per_call_weight_bias_cast": True}, admission
