"""Deterministic FP32 selected-QSA row accumulation without expanded scatter indices.

Build one call-owned plan per query chunk and share it across heads and dK/dV.
Occurrences are summed in flattened query/selection order, then added to the
existing destination once. This deliberately does not promise bitwise equality
with torch scatter: serial and distributed training must use the same reducer.
The fused outer-product entry point preserves that same FP32 multiply-then-add
order without materializing [B,C,S,D]; source operands may be strided views.
The optional dual-output entry point shares plan/index loads in one launch but
keeps each output's accumulator and FP32 rounding identical to two single calls.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class RowPlan:
    order: torch.Tensor
    pointers: torch.Tensor
    batch: int
    length: int
    rows: int
    queries: int
    selected: int
    device: torch.device
    source_layout: str = "contiguous[B,C*S,D]"


@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def histogram(KEYS, COUNTS, TOTAL: tl.constexpr, BINS: tl.constexpr,
                  BLOCK: tl.constexpr):
        # Fixed-output equivalent of bincount(minlength=BINS). torch.bincount
        # reads a CUDA maximum on the host even when minlength is supplied.
        key = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = tl.full((BLOCK,), TOTAL, tl.int32)
        for _ in range((TOTAL + 1).bit_length()):
            mid = lo + (hi - lo) // 2
            value = tl.load(KEYS + mid, (key < BINS) & (mid < TOTAL), BINS)
            lower = value < key
            active = lo < hi
            lo = tl.where(active & lower, mid + 1, lo)
            hi = tl.where(active & ~lower, mid, hi)
        first = lo
        hi = tl.full((BLOCK,), TOTAL, tl.int32)
        for _ in range((TOTAL + 1).bit_length()):
            mid = lo + (hi - lo) // 2
            value = tl.load(KEYS + mid, (key < BINS) & (mid < TOTAL), BINS)
            lower = value <= key
            active = lo < hi
            lo = tl.where(active & lower, mid + 1, lo)
            hi = tl.where(active & ~lower, mid, hi)
        tl.store(COUNTS + key, (lo - first).to(tl.int64), key < BINS)

    @triton.jit
    def add_rows(DEST, SOURCE, ORDER, POINTERS, N: tl.constexpr,
                 D: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
                 DS2: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        batch = tl.program_id(1)
        key = batch * (N + 1) + row
        begin = tl.load(POINTERS + key)
        end = tl.load(POINTERS + key + 1)
        if begin < end:
            d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
            total = tl.full((BLOCK_D,), 0, tl.float32)
            for occurrence in tl.range(begin, end):
                source_row = tl.load(ORDER + occurrence)
                value = tl.load(SOURCE + source_row * D + d, d < D, 0)
                total = total + value
            out = DEST + batch * DS0 + row * DS1 + d * DS2
            old = tl.load(out, d < D, 0)
            tl.store(out, old + total, d < D)

    @triton.jit
    def add_outer_rows(DEST, SCALARS, VECTORS, ORDER, POINTERS,
                       N: tl.constexpr, C: tl.constexpr, S: tl.constexpr,
                       D: tl.constexpr, DS0: tl.constexpr, DS1: tl.constexpr,
                       DS2: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
                       SS2: tl.constexpr, VS0: tl.constexpr, VS1: tl.constexpr,
                       VS2: tl.constexpr, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        batch = tl.program_id(1)
        key = batch * (N + 1) + row
        begin = tl.load(POINTERS + key)
        end = tl.load(POINTERS + key + 1)
        if begin < end:
            d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
            total = tl.full((BLOCK_D,), 0, tl.float32)
            for occurrence in tl.range(begin, end):
                # ORDER is global across batches, not a per-batch row index.
                source_row = tl.load(ORDER + occurrence)
                source_batch = source_row // (C * S)
                query = (source_row % (C * S)) // S
                selection = source_row % S
                scalar = tl.load(SCALARS + source_batch * SS0 + query * SS1 + selection * SS2)
                vector = tl.load(VECTORS + source_batch * VS0 + query * VS1 + d * VS2,
                                 d < D, 0)
                # FP fusion is disabled at launch: round the product before
                # adding it, exactly as the materialized einsum + add_rows_.
                product = scalar * vector
                total = total + product
            out = DEST + batch * DS0 + row * DS1 + d * DS2
            old = tl.load(out, d < D, 0)
            tl.store(out, old + total, d < D)

    @triton.jit
    def add_outer_rows_pair(DEST0, SCALARS0, VECTORS0, DEST1, SCALARS1, VECTORS1,
                            ORDER, POINTERS, N: tl.constexpr, C: tl.constexpr,
                            S: tl.constexpr, D: tl.constexpr,
                            DS00: tl.constexpr, DS01: tl.constexpr, DS02: tl.constexpr,
                            SS00: tl.constexpr, SS01: tl.constexpr, SS02: tl.constexpr,
                            VS00: tl.constexpr, VS01: tl.constexpr, VS02: tl.constexpr,
                            DS10: tl.constexpr, DS11: tl.constexpr, DS12: tl.constexpr,
                            SS10: tl.constexpr, SS11: tl.constexpr, SS12: tl.constexpr,
                            VS10: tl.constexpr, VS11: tl.constexpr, VS12: tl.constexpr,
                            BLOCK_D: tl.constexpr):
        # One program owns both outputs for one (batch,row). No atomics, shared
        # writes, or change to the accepted per-row occurrence ordering.
        row = tl.program_id(0)
        batch = tl.program_id(1)
        key = batch * (N + 1) + row
        begin = tl.load(POINTERS + key)
        end = tl.load(POINTERS + key + 1)
        if begin < end:
            d = tl.arange(0, BLOCK_D)
            total0 = tl.full((BLOCK_D,), 0, tl.float32)
            total1 = tl.full((BLOCK_D,), 0, tl.float32)
            for occurrence in tl.range(begin, end):
                source_row = tl.load(ORDER + occurrence)
                source_batch = source_row // (C * S)
                query = (source_row % (C * S)) // S
                selection = source_row % S
                scalar0 = tl.load(SCALARS0 + source_batch * SS00 + query * SS01 + selection * SS02)
                scalar1 = tl.load(SCALARS1 + source_batch * SS10 + query * SS11 + selection * SS12)
                vector0 = tl.load(VECTORS0 + source_batch * VS00 + query * VS01 + d * VS02,
                                  d < D, 0)
                vector1 = tl.load(VECTORS1 + source_batch * VS10 + query * VS11 + d * VS12,
                                  d < D, 0)
                # enable_fp_fusion=False keeps each product rounded before
                # its own ordered sum; neither accumulator feeds the other.
                product0 = scalar0 * vector0
                product1 = scalar1 * vector1
                total0 = total0 + product0
                total1 = total1 + product1
            out0 = DEST0 + batch * DS00 + row * DS01 + d * DS02
            out1 = DEST1 + batch * DS10 + row * DS11 + d * DS12
            old0 = tl.load(out0, d < D, 0)
            old1 = tl.load(out1, d < D, 0)
            tl.store(out0, old0 + total0, d < D)
            tl.store(out1, old1 + total1, d < D)

    return histogram, add_rows, add_outer_rows, add_outer_rows_pair


def build_row_plan(indices: torch.Tensor, valid: torch.Tensor, length: int) -> RowPlan:
    """Build stable row lists on GPU; invalid entries occupy ignored sentinel bins.

    Selected-QSA guarantees at most one valid occurrence of a key per query.
    GPU assertions reject out-of-range keys or more than C occurrences per key.
    No content, counts, or pointers are copied to the host.
    """
    if (indices.device.type != "cuda" or indices.dtype not in (torch.int32, torch.int64)
            or indices.ndim != 3 or not indices.is_contiguous()
            or valid.device != indices.device or valid.dtype != torch.bool
            or valid.shape != indices.shape or not valid.is_contiguous()):
        raise ValueError("row plan requires contiguous CUDA integer indices and bool valid [B,C,S]")
    batch, queries, selected = indices.shape
    if (not isinstance(length, int) or isinstance(length, bool) or length <= 0
            or batch <= 0 or not 1 <= queries <= 128 or selected <= 0
            or indices.numel() >= 2**31 or batch * (length + 1) >= 2**31):
        raise ValueError("unsupported row plan extent (requires 1<=C<=128, positive B,N,S)")
    torch._assert_async(((~valid) | ((indices >= 0) & (indices < length))).all(),
                        "valid QSA index outside destination")
    offsets = torch.arange(batch, device=indices.device, dtype=torch.int64)[:, None, None]
    keys = (torch.where(valid, indices, length).to(torch.int64)
            + offsets * (length + 1)).flatten()
    order = torch.argsort(keys, stable=True)
    sorted_keys = keys[order]
    bins = batch * (length + 1)
    counts = torch.empty(bins, dtype=torch.int64, device=indices.device)
    histogram, _, _, _ = _kernels()
    with torch.cuda.device(indices.device):
        histogram[((bins + 255) // 256,)](sorted_keys, counts, keys.numel(), bins, 256)
    torch._assert_async((counts.reshape(batch, length + 1)[:, :length] <= queries).all(),
                        "QSA row count exceeds query-chunk bound")
    pointers = torch.empty(bins + 1, dtype=torch.int64, device=indices.device)
    pointers[:1].zero_()
    torch.cumsum(counts, dim=0, out=pointers[1:])
    return RowPlan(order, pointers, batch, length, queries * selected, queries,
                   selected, indices.device)


def add_rows_(destination: torch.Tensor, source: torch.Tensor, plan: RowPlan) -> torch.Tensor:
    """Accumulate FP32 [B,C*S,D] into nonoverlapping strided FP32 [B,N,D].

    Both tensors must have disjoint storage and no autograd history. Empty
    destination rows are untouched. Launches allocate no scratch; a built plan
    and its source/destination buffers may be retained for CUDA graph replay.
    """
    if (not isinstance(plan, RowPlan) or destination.device != plan.device
            or source.device != plan.device or destination.dtype != torch.float32
            or source.dtype != torch.float32 or destination.ndim != 3 or source.ndim != 3
            or destination.shape[:2] != (plan.batch, plan.length)
            or source.shape[:2] != (plan.batch, plan.rows)
            or destination.shape[2] != source.shape[2] or not source.is_contiguous()
            or destination.requires_grad or source.requires_grad
            or destination.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()):
        raise ValueError("row reduction requires disjoint FP32 CUDA destination/source matching plan")
    dim = source.shape[2]
    s0, s1, s2 = destination.stride()
    if (not 1 <= dim <= 256 or s2 <= 0 or s1 < dim * s2
            or (plan.batch > 1 and s0 < plan.length * s1)):
        raise ValueError("unsupported destination dimension/strides; overlapping rows rejected")
    _, kernel, _, _ = _kernels()
    block = 128 if dim <= 128 else 256
    with torch.cuda.device(plan.device):
        kernel[(plan.length, plan.batch, 1)](
            destination, source, plan.order, plan.pointers, plan.length, dim,
            s0, s1, s2, block, num_warps=4, enable_fp_fusion=False)
    return destination


def _validate_outer_rows(destination: torch.Tensor, scalars: torch.Tensor,
                         vectors: torch.Tensor, plan: RowPlan) -> None:
    if (not isinstance(plan, RowPlan) or plan.device.type != "cuda"
            or destination.device != plan.device or scalars.device != plan.device
            or vectors.device != plan.device or destination.dtype != torch.float32
            or scalars.dtype != torch.float32 or vectors.dtype != torch.float32
            or destination.ndim != 3 or scalars.ndim != 3 or vectors.ndim != 3
            or destination.shape[:2] != (plan.batch, plan.length)
            or scalars.shape != (plan.batch, plan.queries, plan.selected)
            or vectors.shape != (plan.batch, plan.queries, destination.shape[2])
            or plan.rows != plan.queries * plan.selected
            or destination.requires_grad or scalars.requires_grad or vectors.requires_grad
            or destination.untyped_storage().data_ptr() in (
                scalars.untyped_storage().data_ptr(), vectors.untyped_storage().data_ptr())):
        raise ValueError("outer row reduction requires disjoint FP32 CUDA destination/operands matching plan")
    dim = destination.shape[2]
    s0, s1, s2 = destination.stride()
    if (not 1 <= dim <= 256 or s2 <= 0 or s1 < dim * s2
            or (plan.batch > 1 and s0 < plan.length * s1)):
        raise ValueError("unsupported destination dimension/strides; overlapping rows rejected")


def add_outer_rows_(destination: torch.Tensor, scalars: torch.Tensor,
                    vectors: torch.Tensor, plan: RowPlan) -> torch.Tensor:
    """Add ordered FP32 outer products without a [B,C,S,D] temporary.

    Equivalent to add_rows_(destination, einsum("bcs,bcd->bcsd", scalars,
    vectors).flatten(1, 2).contiguous(), plan). Scalars [B,C,S] and vectors
    [B,C,D] may have arbitrary read-only strides, including broadcast strides.
    The plan must come from build_row_plan and remain unmodified. Destination
    rows must not overlap, alias either operand, or be written concurrently.
    Like add_rows_, this is an accumulation primitive without autograd support.
    """
    _validate_outer_rows(destination, scalars, vectors, plan)
    dim = destination.shape[2]
    s0, s1, s2 = destination.stride()
    _, _, kernel, _ = _kernels()
    block = 128 if dim <= 128 else 256
    with torch.cuda.device(plan.device):
        kernel[(plan.length, plan.batch, 1)](
            destination, scalars, vectors, plan.order, plan.pointers,
            plan.length, plan.queries, plan.selected, dim, s0, s1, s2,
            *scalars.stride(), *vectors.stride(), block,
            num_warps=4, enable_fp_fusion=False)
    return destination


def add_outer_rows_pair_(destination0: torch.Tensor, scalars0: torch.Tensor,
                         vectors0: torch.Tensor, destination1: torch.Tensor,
                         scalars1: torch.Tensor, vectors1: torch.Tensor,
                         plan: RowPlan) -> tuple[torch.Tensor, torch.Tensor]:
    """Optional single-launch equivalent of two ordered add_outer_rows_ calls.

    Both FP32 destinations are [B,N,D] with the same D; each scalar [B,C,S]
    and vector [B,C,D] operand may independently use read-only strided views.
    Destinations must have disjoint storage from each other, all operands and
    the plan. Read-only operands may alias each other. Empty rows stay untouched.
    There is no scratch allocation, implicit opt-in, or autograd support.
    """
    _validate_outer_rows(destination0, scalars0, vectors0, plan)
    _validate_outer_rows(destination1, scalars1, vectors1, plan)
    if destination0.shape != destination1.shape:
        raise ValueError("paired outer row reduction requires matching destination shapes")
    output0 = destination0.untyped_storage().data_ptr()
    output1 = destination1.untyped_storage().data_ptr()
    readonly = (scalars0, vectors0, scalars1, vectors1, plan.order, plan.pointers)
    if (output0 == output1 or any(t.untyped_storage().data_ptr() in (output0, output1)
                                 for t in readonly)):
        raise ValueError("paired outer row reduction requires disjoint output storage")
    dim = destination0.shape[2]
    block = 128 if dim <= 128 else 256
    _, _, _, kernel = _kernels()
    with torch.cuda.device(plan.device):
        kernel[(plan.length, plan.batch)](
            destination0, scalars0, vectors0, destination1, scalars1, vectors1,
            plan.order, plan.pointers, plan.length, plan.queries, plan.selected, dim,
            *destination0.stride(), *scalars0.stride(), *vectors0.stride(),
            *destination1.stride(), *scalars1.stride(), *vectors1.stride(), block,
            num_warps=4, enable_fp_fusion=False)
    return destination0, destination1
