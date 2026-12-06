"""Graph-safe full routed LoRA over untouched ModelOpt NVFP4 expert storage.

This is the training-reference precision path, not the W4A4 serving kernel:
packed weights decode to BF16, base and adapter reductions use FP32, and every
projection/activation/route-add retains the training BF16 rounding boundaries.
Only scratch is chunked; neither routes nor expert weights leave the GPU.

Projection variants do not switch precision:
``tiled`` widens output tiles and decodes E2M1 using exact IEEE bit patterns;
``split_k`` also computes each original 256-wide FP32 reduction independently,
then accumulates those partials in the original order. Neither uses tensor cores,
atomics, transformed scales, or reassociation across K chunks. Changing Triton
layouts still requires compiled zero-difference acceptance before promotion.
The constructor defaults to the BN4/BK256 reference baseline. Installation uses
``auto``: full-forward token counts <=4 select split-K BN16; larger calls use
tiled BN8, including their final partial chunk. Auto ignores projection_bn;
all variants require four warps. Dispatch is call-local and chosen before scratch
allocation. Split-K scratch is bounded by the existing token chunk and reused
by gate/up/down within that chunk.

An independent explicit SM121 Tensor Core experiment may override ``auto``.
Unlike the strict variants above it changes base summation order; it retains
BF16-decoded weights and the original adapter/activation/route boundaries.
It is default-off and requires separate numerical acceptance before deployment.
"""
from functools import lru_cache
import weakref

import torch
import torch.nn.functional as F
from qwen_exo_booster.native_routed_lora_geometry import routed_block_count

from qwen_exo_booster.sm121_candidates import (
    native_routed_grouped_gemm_enabled,
    native_routed_tensorcore_enabled,
)


@lru_cache(maxsize=1)
def _rank_block_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def project_a_block(X, A, expert, row, block: tl.constexpr,
                        K: tl.constexpr, R: tl.constexpr, BK: tl.constexpr):
        rr = block * 4 + tl.arange(0, 4)
        kk = tl.arange(0, BK)
        total = tl.full((4,), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + kk
            x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
            a = tl.load(A + (expert * R + rr[:, None]) * K + k[None, :],
                        k[None, :] < K, 0)
            total += tl.sum(a * x[None, :], 1)
        return total

    @triton.jit
    def residual(B, Z, expert, route, n, N: tl.constexpr, R: tl.constexpr):
        # Block zero keeps its original four-wide tree, without a leading +0.
        rr = tl.arange(0, 4)
        b = tl.load(B + (expert * N + n[:, None]) * R + rr[None, :],
                    n[:, None] < N, 0)
        z = tl.load(Z + tl.maximum(route, 0) * R + rr, route >= 0, 0)
        delta = tl.sum(b * z[None, :], 1)
        for block in tl.static_range(1, R // 4):
            columns = block * 4 + rr
            b = tl.load(B + (expert * N + n[:, None]) * R + columns[None, :],
                        n[:, None] < N, 0)
            z = tl.load(Z + tl.maximum(route, 0) * R + columns, route >= 0, 0)
            delta = delta + tl.sum(b * z[None, :], 1)
        return delta

    return project_a_block, residual


@lru_cache(maxsize=1)
def _kernels():
    import triton
    import triton.language as tl
    project_a_block, residual = _rank_block_kernels()

    @triton.jit
    def validate_routes(IDS, WEIGHTS, COUNT: tl.constexpr, E: tl.constexpr):
        offsets = tl.program_id(0) * 256 + tl.arange(0, 256)
        ids = tl.load(IDS + offsets, offsets < COUNT, 0)
        weights = tl.load(WEIGHTS + offsets, offsets < COUNT, 0).to(tl.float32)
        valid = ((ids >= 0) & (ids < E)) | ((ids == -1) & (weights == 0))
        tl.device_assert(valid, "invalid routed expert ID or nonzero padding weight")
        tl.device_assert((weights >= 0) & (weights < float("inf")), "invalid routed weight")

    @triton.jit
    def project_a(X, IDS, A, Z, K: tl.constexpr, R: tl.constexpr,
                  TOP: tl.constexpr, E: tl.constexpr, COMMON: tl.constexpr,
                  BK: tl.constexpr):
        route = tl.program_id(0)
        expert = tl.maximum(tl.load(IDS + route), 0)
        row = route // TOP if COMMON else route
        for block in tl.static_range(R // 4):
            total = project_a_block(X, A, expert, row, block, K, R, BK)
            rr = block * 4 + tl.arange(0, 4)
            tl.store(Z + route * R + rr, total)

    @triton.jit
    def project_base(W, BS, GS, X, IDS, B, Z, Y,
                     N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                     TOP: tl.constexpr, E: tl.constexpr, COMMON: tl.constexpr,
                     WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                     GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                     SCALE: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        route = tl.program_id(1)
        expert = tl.maximum(tl.load(IDS + route), 0)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        acc = tl.full((BN,), 0, tl.float32)
        global_scale = tl.load(GS + expert * GS_WIDTH + GS_OFFSET)
        row = route // TOP if COMMON else route
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + kk
            mask = (n[:, None] < N) & (k[None, :] < K)
            wr = expert * WROWS + ROW_OFFSET + n
            byte = tl.load(W + wr[:, None] * (K // 2) + k[None, :] // 2, mask, 0)
            code = (byte >> ((k[None, :] % 2) * 4)) & 15
            mag = code & 7
            value = tl.where(mag < 2, mag.to(tl.float32) * .5,
                    tl.where(mag < 4, 1. + (mag - 2).to(tl.float32) * .5,
                    tl.where(mag < 6, 2. + (mag - 4).to(tl.float32),
                             4. + (mag - 6).to(tl.float32) * 2.)))
            value = (value.to(tl.uint32, bitcast=True) |
                     ((code.to(tl.uint32) & 8) << 28)).to(tl.float32, bitcast=True)
            block_scale = tl.load(BS + wr[:, None] * (K // 16) + k[None, :] // 16,
                                  mask, 0.0).to(tl.float32)
            weight = (value * (block_scale * global_scale)).to(tl.bfloat16).to(tl.float32)
            x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
            acc += tl.sum(weight * x[None, :], 1)
        delta = residual(B, Z, expert, route, n, N, R).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = acc.to(tl.bfloat16).to(tl.float32) + delta
        tl.store(Y + route * N + n, result.to(tl.bfloat16), n < N)

    @triton.jit
    def reduce_routes(Y, IDS, WEIGHTS, OUT, H: tl.constexpr,
                      TOP: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
        token = tl.program_id(1)
        columns = tl.program_id(0) * BN + tl.arange(0, BN)
        slots = tl.arange(0, BT)
        ids = tl.load(IDS + token * TOP + slots, slots < TOP, 0)
        # Include slot in the key: repeated routes retain stable source order.
        keys = tl.where(slots < TOP, tl.maximum(ids, 0) * TOP + slots, 2147483647)
        acc = tl.full((BN,), 0, tl.float32)
        # Keep the loop carry consistent with either accepted ID dtype.
        previous = tl.full((), -1, keys.dtype)
        for unused in range(TOP):
            key = tl.min(tl.where(keys > previous, keys, 2147483647), 0)
            slot = key % TOP
            route = token * TOP + slot
            weight = tl.load(WEIGHTS + route).to(tl.bfloat16).to(tl.float32)
            value = tl.load(Y + route * H + columns, columns < H, 0).to(tl.float32)
            weighted = (value * weight).to(tl.bfloat16).to(tl.float32)
            acc = (acc + weighted).to(tl.bfloat16).to(tl.float32)
            previous = key
        tl.store(OUT + token * H + columns, acc.to(tl.bfloat16), columns < H)

    return project_a, project_base, reduce_routes, validate_routes


@lru_cache(maxsize=1)
def _projection_kernels():
    import triton
    import triton.language as tl
    _, residual = _rank_block_kernels()

    @triton.jit
    def finish_projection(acc, B, Z, Y, expert, route, n,
                          N: tl.constexpr, R: tl.constexpr, SCALE: tl.constexpr):
        delta = residual(B, Z, expert, route, n, N, R).to(tl.bfloat16).to(tl.float32)
        delta = (delta * SCALE).to(tl.bfloat16).to(tl.float32)
        result = acc.to(tl.bfloat16).to(tl.float32) + delta
        tl.store(Y + route * N + n, result.to(tl.bfloat16), n < N)

    @triton.jit
    def project_base_tiled(W, BS, GS, X, IDS, B, Z, Y, PARTIAL,
                           N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                           TOP: tl.constexpr, E: tl.constexpr, COMMON: tl.constexpr,
                           WROWS: tl.constexpr, ROW_OFFSET: tl.constexpr,
                           GS_WIDTH: tl.constexpr, GS_OFFSET: tl.constexpr,
                           SCALE: tl.constexpr, BN: tl.constexpr,
                           SPLIT_K: tl.constexpr, BK: tl.constexpr = 256):
        route = tl.program_id(1)
        expert = tl.maximum(tl.load(IDS + route), 0)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        wr = expert * WROWS + ROW_OFFSET + n
        global_scale = tl.load(GS + expert * GS_WIDTH + GS_OFFSET)
        row = route // TOP if COMMON else route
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
            # E2M1 positive magnitudes: 0,.5,1,1.5,2,3,4,6. Preserve -0.
            # Both where arms execute: never multiply an unbounded magnitude
            # by the .5 bit pattern, even when that arm is not selected.
            bits = tl.where(mag < 2, tl.where(mag == 1, 0x3f000000, 0),
                            (mag << 22) + 0x3f000000)
            value = (bits | ((code & 8) << 28)).to(tl.float32, bitcast=True)
            block_scale = tl.load(BS + wr[:, None] * (K // 16) + k[None, :] // 16,
                                  mask, 0.0).to(tl.float32)
            weight = (value * (block_scale * global_scale)).to(tl.bfloat16).to(tl.float32)
            x = tl.load(X + row * K + k, k < K, 0).to(tl.float32)
            partial = tl.sum(weight * x[None, :], 1)
            if SPLIT_K:
                # Store the tree result, not (0 + result): retain baseline's
                # one ordered addition per chunk, including signed-zero cases.
                tl.store(PARTIAL + (route * tl.cdiv(K, BK) + start) * N + n,
                         partial, n < N)
            else:
                acc += partial
        if not SPLIT_K:
            finish_projection(acc, B, Z, Y, expert, route, n, N, R, SCALE)

    @triton.jit
    def finish_split_projection(PARTIAL, IDS, B, Z, Y,
                                N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                                SCALE: tl.constexpr, BN: tl.constexpr):
        route = tl.program_id(1)
        expert = tl.maximum(tl.load(IDS + route), 0)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.full((BN,), 0, tl.float32)
        for start in range(tl.cdiv(K, 256)):
            acc += tl.load(PARTIAL + (route * tl.cdiv(K, 256) + start) * N + n,
                           n < N, 0)
        finish_projection(acc, B, Z, Y, expert, route, n, N, R, SCALE)

    return project_base_tiled, finish_split_projection


def _pack_adapters(tensors, rank, experts, hidden, intermediate, device):
    """Validate every independent leaf, then pack only the small FP32 adapters."""
    blocks = routed_block_count(rank)
    expected = {"gate_a": (4, hidden), "gate_b": (intermediate, 4),
                "up_a": (4, hidden), "up_b": (intermediate, 4),
                "down_a": (4, intermediate), "down_b": (hidden, 4)}
    if set(tensors) != set(range(experts)):
        raise ValueError("routed adapter must contain every expert")
    source_device = None
    for expert in range(experts):
        if set(tensors[expert]) != set(expected):
            raise ValueError("routed adapter projection set mismatch")
        for name, shape in expected.items():
            leaves = (tensors[expert][name],) if blocks == 1 else tensors[expert][name]
            if not isinstance(leaves, tuple) or len(leaves) != blocks:
                raise ValueError("routed adapter rank block coverage mismatch")
            for tensor in leaves:
                if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                        or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all())):
                    raise ValueError("invalid routed FP32 adapter tensor")
                if source_device is None:
                    source_device = tensor.device
                elif tensor.device != source_device:
                    raise ValueError("routed adapter source devices must match")
    packed = {}
    for name, shape in expected.items():
        if blocks == 1:
            packed[name] = torch.stack([tensors[n][name] for n in range(experts)]).to(device)
            continue
        axis = 0 if name.endswith("_a") else 1
        full_shape = list(shape)
        full_shape[axis] = rank
        storage = torch.empty((experts, *full_shape), dtype=torch.float32, device=source_device)
        for expert in range(experts):
            for block, tensor in enumerate(tensors[expert][name]):
                storage[expert].narrow(axis, block * 4, 4).copy_(tensor)
        packed[name] = storage.to(device)
    return packed


class RoutedLoRA:
    """Immutable raw-weight views and once-packed FP32 adapters; per-call scratch."""
    def __init__(self, layer, tensors, *, rank, alpha, layer_id,
                 on_first_apply=None, chunk_tokens=64, projection_variant="baseline",
                 projection_bn=4, projection_warps=4):
        routed_block_count(rank)
        if type(alpha) not in (int, float) or alpha != 2 * rank:
            raise ValueError("routed serving requires rank4/8/16 and alpha=2*rank")
        if type(chunk_tokens) is not int or not 1 <= chunk_tokens <= 64:
            raise ValueError("routed scratch chunk must be in [1,64]")
        if projection_variant not in ("baseline", "tiled", "split_k", "auto"):
            raise ValueError("unknown routed projection variant")
        if type(projection_bn) is not int or projection_bn not in (4, 8, 16, 32):
            raise ValueError("routed projection BN must be 4, 8, 16, or 32")
        # Eight warps changed the compiled FP32 reduction tree in acceptance.
        # Reject it rather than silently admitting a numerical tolerance.
        if type(projection_warps) is not int or projection_warps != 4:
            raise ValueError("routed projection requires four warps for exact reduction")
        if projection_variant == "baseline" and (projection_bn != 4 or projection_warps != 4):
            raise ValueError("baseline routed projection requires BN4 and four warps")
        self.projection_variant = projection_variant
        self.projection_bn = projection_bn
        self.projection_warps = projection_warps
        self.layer = weakref.ref(layer)
        self.layer_id, self.rank, self.scale = layer_id, rank, alpha / rank
        self.chunk_tokens, self.on_first_apply = chunk_tokens, on_first_apply
        self.ready = False
        for name in ("moe_tp_size", "moe_ep_size"):
            if getattr(layer, name, None) != 1:
                raise ValueError("routed serving requires TP1 EP1")
        config = layer.moe_runner_config
        if (not config.is_gated or config.activation != "silu"
                or config.apply_router_weight_on_input
                or getattr(config, "num_fused_shared_experts", 0)):
            raise ValueError("routed serving requires unfused gated SiLU experts and output routing")
        if (getattr(layer, "qwen_exo_moe_cpu_offload", False)
                or getattr(layer, "inference_moe_w13_interleaved", False)):
            raise ValueError("routed serving requires resident noninterleaved raw weights")
        # create_weights predeclares swizzled blockscale placeholders; only
        # derived postload fields prove the original layout was transformed.
        if any(hasattr(layer, name) for name in
               ("g1_alphas", "w13_blockscale_mma", "g1_scale_c")):
            raise ValueError("routed adapter must be installed before quantization postload")
        self.w13, self.w2 = layer.w13_weight, layer.w2_weight
        self.bs13, self.bs2 = layer.w13_weight_scale, layer.w2_weight_scale
        self.gs13, self.gs2 = layer.w13_weight_scale_2, layer.w2_weight_scale_2
        self.experts, twice_i, half_h = self.w13.shape
        self.hidden, self.intermediate = half_h * 2, twice_i // 2
        e, h, i = self.experts, self.hidden, self.intermediate
        self.top_k = layer.top_k
        if e != layer.num_experts or e != layer.num_local_experts or not 1 <= self.top_k <= e:
            raise ValueError("routed expert count/topk mismatch")
        device = self.w13.device
        if device.type != "cuda" or h % 16 or i % 16 or twice_i != 2 * i:
            raise ValueError("invalid routed raw NVFP4 geometry/device")
        specs = ((self.w13, (e, 2*i, h//2), torch.uint8),
                 (self.w2, (e, h, i//2), torch.uint8),
                 (self.bs13, (e, 2*i, h//16), torch.float8_e4m3fn),
                 (self.bs2, (e, h, i//16), torch.float8_e4m3fn),
                 (self.gs2, (e,), torch.float32))
        for tensor, shape, dtype in specs:
            if (tuple(tensor.shape) != shape or tensor.dtype != dtype
                    or tensor.device != device or not tensor.is_contiguous()):
                raise ValueError("invalid routed raw NVFP4 tensor layout")
        if (tuple(self.gs13.shape) not in ((e,), (e, 2))
                or self.gs13.dtype != torch.float32 or self.gs13.device != device
                or not self.gs13.is_contiguous()):
            raise ValueError("invalid routed gate/up global scales")
        self.gs_width = 1 if self.gs13.ndim == 1 else 2
        # The ordinary FusedMoE loader swaps w1/w3, including scale columns,
        # for TRTLLM; load_up_proj_weight_first adds a second weight-only swap.
        swapped = bool(getattr(layer, "use_flashinfer_trtllm_moe", False))
        weight_swapped = swapped ^ bool(getattr(layer.quant_method, "load_up_proj_weight_first", False))
        self.gate_half = int(weight_swapped)
        self.gate_scale = int(swapped) if self.gs_width == 2 else 0
        self.adapters = _pack_adapters(tensors, rank, e, h, i, device)
        self.raw_identity = tuple((id(t), t.data_ptr()) for t in
                                  (self.w13,self.w2,self.bs13,self.bs2,self.gs13,self.gs2))

    def finalize(self):
        if self.ready:
            return
        for scale in (self.bs13,self.bs2,self.gs13,self.gs2):
            values = scale.float()
            if not bool(torch.isfinite(values).all()) or not bool((values > 0).all()):
                raise ValueError("invalid raw routed quantization scales")
        self.ready = True

    def _project_base(self, W, BS, GS, X, IDS, B, Z, Y, partial,
                      n, k, common, wrows, row_offset, gs_width, gs_offset, count,
                      variant, bn):
        if variant == "tensorcore_experiment":
            from qwen_exo_booster.native_routed_tensorcore import project_base
            project_base(self,W,BS,GS,X,IDS,B,Z,Y,n,k,common,wrows,row_offset,
                         gs_width,gs_offset,count)
            return
        if variant == "baseline":
            project_base = _kernels()[1]
            project_base[((n+3)//4,count)](
                W,BS,GS,X,IDS,B,Z,Y,n,k,self.rank,self.top_k,self.experts,common,
                wrows,row_offset,gs_width,gs_offset,self.scale,4,256,
                num_warps=4,enable_fp_fusion=False,debug=True)
            return
        project_base, finish_split = _projection_kernels()
        warps = self.projection_warps
        split = variant == "split_k"
        grid = ((n+bn-1)//bn,count,(k+255)//256) if split else ((n+bn-1)//bn,count)
        project_base[grid](
            W,BS,GS,X,IDS,B,Z,Y,partial,n,k,self.rank,self.top_k,self.experts,common,
            wrows,row_offset,gs_width,gs_offset,self.scale,bn,split,
            num_warps=warps,enable_fp_fusion=False,debug=True)
        if split:
            finish_split[((n+bn-1)//bn,count)](
                partial,IDS,B,Z,Y,n,k,self.rank,self.scale,bn,
                num_warps=warps,enable_fp_fusion=False,debug=True)

    def forward_gpu(self, hidden, ids, weights):
        """Standalone numerical/graph smoke entry point; call finalize first."""
        if not self.ready:
            raise RuntimeError("routed weights have not completed postload")
        if torch.is_grad_enabled():
            raise RuntimeError("routed serving requires no_grad/inference_mode")
        if (hidden.device != self.w13.device or hidden.dtype != torch.bfloat16
                or hidden.ndim != 2 or hidden.shape[1] != self.hidden
                or not hidden.is_contiguous()):
            raise ValueError("routed hidden must be contiguous CUDA BF16 [tokens,H]")
        shape = (hidden.shape[0], self.top_k)
        if (tuple(ids.shape) != shape or ids.dtype not in (torch.int32,torch.int64)
                or tuple(weights.shape) != shape
                or weights.dtype not in (torch.float32,torch.bfloat16,torch.float16)
                or ids.device != hidden.device or weights.device != hidden.device
                or not ids.is_contiguous() or not weights.is_contiguous()):
            raise ValueError("invalid standard routed topk tensors")
        tensorcore = False
        if self.projection_variant == "auto":
            # Grouped GEMM owns this experiment switch. Sparse/small unsupported
            # shapes keep legacy auto, never the rejected per-route padded MMA.
            if native_routed_grouped_gemm_enabled():
                from qwen_exo_booster.native_routed_grouped_gemm import eligible, forward
                if eligible(self, hidden, ids, weights):
                    return forward(self, hidden, ids, weights)
            elif native_routed_tensorcore_enabled():
                from qwen_exo_booster.native_routed_tensorcore import eligible
                tensorcore = eligible(self, hidden, ids, weights)
        if self.projection_variant == "auto" and not tensorcore:
            if 1 <= hidden.shape[0] <= 40:
                from qwen_exo_booster.native_routed_decode_fast import eligible, forward
                if eligible(self, hidden, ids, weights):
                    return forward(self, hidden, ids, weights)
            elif 64 <= hidden.shape[0] <= 1024:
                # Bound grouped workspace to the validated prefill chunk size.
                # Sparse small batches and larger calls retain chunked execution.
                from qwen_exo_booster.native_routed_prefill import eligible, forward
                if eligible(self, hidden, ids, weights):
                    return forward(self, hidden, ids, weights)
        variant, bn = self.projection_variant, self.projection_bn
        if tensorcore:
            variant = "tensorcore_experiment"
        elif variant == "auto":
            # Select once per call, not per final chunk; never mutate the state
            # shared by concurrent requests or previously captured graphs.
            variant, bn = ("split_k", 16) if hidden.shape[0] <= 4 else ("tiled", 8)
        project_a, _, reduce_routes, validate_routes = _kernels()
        out = torch.empty_like(hidden)
        for start in range(0, hidden.shape[0], self.chunk_tokens):
            stop = min(start + self.chunk_tokens, hidden.shape[0])
            x, route_ids = hidden[start:stop], ids[start:stop]
            count = (stop-start)*self.top_k
            validate_routes[((count+255)//256,)](route_ids,weights[start:stop],count,self.experts,
                                                num_warps=4,debug=True)
            z = torch.empty((count,self.rank),dtype=torch.float32,device=hidden.device)
            gate = torch.empty((count,self.intermediate),dtype=hidden.dtype,device=hidden.device)
            up = torch.empty_like(gate)
            down = torch.empty((count,self.hidden),dtype=hidden.dtype,device=hidden.device)
            partial = None
            if variant == "split_k":
                partial_size = count * max(self.intermediate * ((self.hidden+255)//256),
                                           self.hidden * ((self.intermediate+255)//256))
                partial = torch.empty(partial_size,dtype=torch.float32,device=hidden.device)
            for part, target, half, gs_offset in (
                    ("gate",gate,self.gate_half,self.gate_scale),
                    ("up",up,1-self.gate_half,1-self.gate_scale if self.gs_width == 2 else 0)):
                project_a[(count,)](x,route_ids,self.adapters[part+"_a"],z,
                    self.hidden,self.rank,self.top_k,self.experts,True,256,
                    num_warps=4,enable_fp_fusion=False,debug=True)
                self._project_base(
                    self.w13,self.bs13,self.gs13,x,route_ids,self.adapters[part+"_b"],z,target,partial,
                    self.intermediate,self.hidden,True,2*self.intermediate,half*self.intermediate,
                    self.gs_width,gs_offset,count,variant,bn)
            activated = F.silu(gate) * up
            project_a[(count,)](activated,route_ids,self.adapters["down_a"],z,
                self.intermediate,self.rank,self.top_k,self.experts,False,256,
                num_warps=4,enable_fp_fusion=False,debug=True)
            self._project_base(
                self.w2,self.bs2,self.gs2,activated,route_ids,self.adapters["down_b"],z,down,partial,
                self.hidden,self.intermediate,False,self.hidden,0,1,0,count,variant,bn)
            reduce_routes[((self.hidden+255)//256,stop-start)](
                down,route_ids,weights[start:stop],out[start:stop],self.hidden,self.top_k,
                1 << (self.top_k-1).bit_length(),256,num_warps=4,enable_fp_fusion=False)
        return out

    def apply(self, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput, StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput
        if (not isinstance(dispatch_output, StandardDispatchOutput)
                or dispatch_output.hidden_states_scale is not None
                or not isinstance(dispatch_output.topk_output, StandardTopKOutput)):
            raise RuntimeError("routed serving requires unquantized StandardTopKOutput dispatch")
        topk = dispatch_output.topk_output
        result = self.forward_gpu(dispatch_output.hidden_states,topk.topk_ids,topk.topk_weights)
        if self.on_first_apply is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("routed first-apply evidence must be warmed before capture")
            callback, self.on_first_apply = self.on_first_apply, None
            callback()
        return StandardCombineInput(result)


def install_routed_lora(layer, tensors, *, rank=4, alpha=8.0, layer_id,
                        on_first_apply=None):
    """Install before ModelOpt postload; return an idempotent rollback closure.

    The two ModelOpt hooks only inspect this attribute. Removing it restores
    ordinary behavior, including future postload, without rebinding any method.
    """
    if hasattr(layer, "_qwen_exo_routed_lora"):
        raise ValueError("routed adapter already installed")
    state = RoutedLoRA(layer,tensors,rank=rank,alpha=alpha,layer_id=layer_id,
                       on_first_apply=on_first_apply,projection_variant="auto")
    layer._qwen_exo_routed_lora = state
    def rollback():
        if getattr(layer,"_qwen_exo_routed_lora",None) is state:
            delattr(layer,"_qwen_exo_routed_lora")
    return rollback
