"""Opt-in, fresh-sequence QSA training without sequence-square tensors.

Selection retains the installed training selector's FP32 scoring and stable
block ties. Forward uses full-key native SDPA in the original dtype. First-order
backward uses measured CUDA BF16 efficient-attention rounding: native output for
Delta, native-dtype probabilities and scaled dS, then FP32 gradient accumulation.
Other dtypes retain mathematical FP32/FP64 backward. Bitwise parity is not claimed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import inspect
import math
import types

import torch
from torch.autograd.function import once_differentiable


_MARKER = "bounded_qsa_unpadded_causal_v1"
_SELECTION_CONTEXT = ContextVar("qsa_selection_context", default=None)


class QSASelectionCache:
    """One checkpoint invocation's bounded, non-differentiable block choices.

    Construct afresh for each layer invocation, never on a module or report.
    The original forward and its one nonreentrant replay share this object;
    autograd retains it through backward. No index features or dense masks are
    retained. When the budget is tight, keep only whole chunks that fit.
    """
    def __init__(self, max_bytes):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("QSA selection cache byte budget must be nonnegative")
        self.max_bytes = max_bytes
        self._state = "new"
        self._chunks = {}
        self.bytes = 0
        self._replayed = False

    def begin(self, index_q, block_keys, ratio, topk, chunk, replay):
        batch, length = index_q.shape[:2]
        blocks = block_keys.shape[1]
        spec = (tuple(index_q.shape), tuple(block_keys.shape), index_q.dtype,
                block_keys.dtype, index_q.device, block_keys.device, ratio, topk, chunk)
        if replay:
            if self._state != "ready" or self._replayed or spec != self._spec:
                raise ValueError("QSA selection replay requires its own completed forward")
            self._replayed = True
            return
        if self._state != "new":
            raise ValueError("QSA selection cache cannot cross forward invocations")
        self._state, self._spec = "building", spec
        self.dtype = torch.uint16 if blocks <= 65536 else torch.int32
        # Preserve the score-independent all-block shortcut. Never allocate
        # a packed buffer merely to discover that it exceeds the byte budget.
        self.row_bytes = batch * min(topk, blocks) * (2 if blocks <= 65536 else 4)
        self.enabled = 0 < topk < blocks and self.row_bytes <= self.max_bytes


@contextmanager
def qsa_selection_context(cache, *, replay=False):
    """Pair with checkpoint context_fn; only one QSA invocation per context.

    This is lexical/task-local state, restored even on checkpoint early-stop.
    Replay is valid only for the same deterministic checkpoint invocation.
    """
    if not isinstance(cache, QSASelectionCache) or type(replay) is not bool:
        raise ValueError("QSA selection context requires a cache and boolean replay")
    if _SELECTION_CONTEXT.get() is not None:
        raise ValueError("QSA selection contexts cannot overlap")
    token = _SELECTION_CONTEXT.set((cache, replay))
    try:
        yield
    finally:
        _SELECTION_CONTEXT.reset(token)


def _stable_score_topk(scores, count):
    """Exact stable descending selection for QSA's nonnegative FP32 scores.

    FP32 positive bit patterns are monotonic. Canonical NaNs sort before +inf,
    as in torch's descending stable sort; masked -inf sorts last. A unique
    inverse block ID breaks every tie without rounding/perturbing any score.
    Unsorted top-k is sufficient: token indices are ordered before attention.
    """
    blocks = scores.shape[-1]
    if blocks >= 2 ** 31:
        raise ValueError("QSA block count exceeds exact selector key capacity")
    bits = scores.contiguous().view(torch.int32).to(torch.int64)
    bits = torch.where(scores == 0, 0, bits)  # +0 and -0 compare equal.
    bits = torch.where(torch.isnan(scores), 0x7fffffff, bits)
    bits = torch.where(scores == -torch.inf, -1, bits)
    keys = (bits << 32) | (0xffffffff - torch.arange(blocks, device=scores.device))
    return keys.topk(count, dim=-1, sorted=False).indices


def _extent(report, name, shape):
    shape = list(shape)
    if name not in report or math.prod(shape) >= math.prod(report[name]):
        report[name] = shape


def _check_metadata(metadata, hidden):
    expected = (_MARKER, hidden.shape[0], hidden.shape[1])
    if not isinstance(metadata, tuple) or metadata != expected:
        raise ValueError("bounded_qsa requires verified fresh unpadded causal metadata")


def _selected_indices(index_q, block_keys, start, stop, ratio, topk, report, cache=None, *, ordered=True):
    """Return only this chunk's token indices and valid slots, never a QxN mask."""
    batch, length = index_q.shape[:2]
    blocks = block_keys.shape[1]
    device = index_q.device
    queries = torch.arange(start, stop, device=device)
    complete = (queries + 1) // ratio
    count = min(topk, blocks)
    if count:
        if count == blocks:
            block_ids = torch.arange(blocks, device=device)
            chosen = block_ids.expand(batch, stop - start, -1)
        elif cache is not None and cache.enabled and start in cache._chunks:
            chosen = cache._chunks[start].to(torch.long)
            report["selection_cache_hits"] = report.get("selection_cache_hits", 0) + 1
        else:
            block_ids = torch.arange(blocks, device=device)
            visible = block_ids[None, :] < complete[:, None]
            _extent(report, "max_temporary_mask_extent", visible.shape)
            scores = torch.matmul(index_q[:, start:stop].float().transpose(1, 2),
                                  block_keys.float().transpose(1, 2).unsqueeze(1))
            scores = scores.relu_().sum(1) / math.sqrt(index_q.shape[-1])
            scores.masked_fill_(~visible.unsqueeze(0), -torch.inf)
            chosen = (_stable_score_topk(scores, count) if report.get("selection_topk", False)
                      else scores.argsort(dim=-1, descending=True, stable=True)[..., :count])
            report["selection_score_calls"] = report.get("selection_score_calls", 0) + 1
            if (cache is not None and cache.enabled and cache._state == "building"
                    and cache.bytes + cache.row_bytes * (stop - start) <= cache.max_bytes):
                packed = chosen.to(cache.dtype)
                cache._chunks[start] = packed
                cache.bytes += packed.numel() * packed.element_size()
                report["selection_cache_peak_bytes"] = max(
                    report.get("selection_cache_peak_bytes", 0), cache.bytes)
        valid_blocks = chosen < complete[None, :, None]
        tokens = chosen[..., None] * ratio + torch.arange(ratio, device=device)
        tokens = tokens.flatten(-2)
        valid = valid_blocks.repeat_interleave(ratio, -1)
    else:
        tokens = torch.empty((batch, stop - start, 0), dtype=torch.long, device=device)
        valid = torch.empty_like(tokens, dtype=torch.bool)
    # A complete block is eligible only after its final token. The incomplete
    # causal tail is unconditional and does not consume the block budget.
    tail = complete[:, None] * ratio + torch.arange(ratio - 1, device=device)
    tail_valid = tail <= queries[:, None]
    tokens = torch.cat((tokens, tail.unsqueeze(0).expand(batch, -1, -1)), -1)
    valid = torch.cat((valid, tail_valid.unsqueeze(0).expand(batch, -1, -1)), -1)
    _extent(report, "max_selected_index_extent", tokens.shape)
    _extent(report, "max_temporary_mask_extent", valid.shape)
    if not ordered:
        # The forward mask scatters True to a set. Invalid slots go to its
        # sentinel. Only sparse backward needs a prescribed reduction order.
        return tokens, valid
    tokens = tokens.masked_fill(~valid, length).sort(dim=-1).values
    return tokens.clamp_max(length - 1), tokens < length


def _repeat_kv(hidden, groups):
    # Match transformers.integrations.sdpa_attention.repeat_kv exactly. Native
    # CPU/CUDA SDPA disables enable_gqa when a boolean attention mask is supplied.
    if groups == 1:
        return hidden
    batch, heads, length, dim = hidden.shape
    return hidden[:, :, None].expand(batch, heads, groups, length, dim).reshape(
        batch, heads * groups, length, dim)


def _selected_mask(index_q, block_keys, start, stop, ratio, topk, report, cache=None, key_extent=None):
    indices, valid = _selected_indices(index_q, block_keys, start, stop, ratio, topk, report, cache,
                                      ordered=False)
    batch, length = index_q.shape[:2]
    if key_extent is not None:
        if not stop <= key_extent <= length:
            raise ValueError("QSA key extent excludes a visible token")
        length = key_extent
    # A sentinel absorbs invalid slots without false writes overwriting a valid
    # key. Only [B,C,N+1] exists; no mask for the complete query sequence exists.
    mask = torch.zeros(batch, stop - start, length + 1, dtype=torch.bool, device=index_q.device)
    mask.scatter_(-1, torch.where(valid, indices, length), True)
    _extent(report, "max_temporary_mask_extent", mask.shape)
    return mask[..., :length].unsqueeze(1).contiguous()


def _native_sdpa(query, key, value, mask, scaling, report):
    _extent(report, "max_attention_score_extent",
            (query.shape[0], query.shape[1], query.shape[2], key.shape[2]))
    if query.device.type == "cuda" and query.dtype == torch.bfloat16:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # The BF16 backward below reproduces this backend's operand rounding.
        # Refuse unsupported kernels rather than silently changing that contract.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=0., scale=scaling, is_causal=False)
    return torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=mask, dropout_p=0., scale=scaling, is_causal=False)


class _ChunkedSDPAAttention(torch.autograd.Function):
    """Bounded attention with optional proven expanded-KV head provenance.

    Only CP's repeat-before-exchange caller supplies ``kv_head_origins``.
    Enabling ``training_reuse_expanded_kv`` snapshots that immutable tuple for
    backward and reuses only read-only gathered/cast K/V, never head gradients
    or upstream tensors. Each GEMM retains its original shape and order.
    With deterministic row reduction, the same proven path pairs the ordered
    dK/dV reducer launches while keeping their accumulators and operands separate.
    """
    @staticmethod
    def forward(ctx, q, k, v, index_q, block_keys, ratio, topk, chunk, scaling, report,
                kv_head_origins=None):
        if (q.ndim != 4 or k.ndim != 4 or v.shape != k.shape
                or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
                or q.shape[1] % k.shape[1] or q.dtype != k.dtype or k.dtype != v.dtype
                or q.device != k.device or k.device != v.device
                or q.device.type not in ("cpu", "cuda")
                or q.dtype not in (torch.float64, torch.float32, torch.bfloat16, torch.float16)):
            raise ValueError("bounded_qsa unsupported Q/K/V geometry or precision")
        if type(chunk) is not int or chunk <= 0:
            raise ValueError("bounded_qsa query chunk must be positive")
        reuse_expanded_kv = report.get("training_reuse_expanded_kv", False)
        if type(reuse_expanded_kv) is not bool:
            raise ValueError("QSA expanded KV reuse flag must be boolean")
        if kv_head_origins is not None and (
                type(kv_head_origins) is not tuple or len(kv_head_origins) != k.shape[1]
                or any(type(origin) is not int or origin < 0 for origin in kv_head_origins)
                or any(left > right for left, right in zip(kv_head_origins, kv_head_origins[1:]))):
            raise ValueError("QSA KV head origins must be an ordered immutable provenance tuple")
        ctx.kv_head_origins = (kv_head_origins if reuse_expanded_kv and q.shape[1] == k.shape[1]
                               else None)
        ctx.reuse_expanded_kv = ctx.kv_head_origins is not None
        length = q.shape[2]
        chunk = min(chunk, max(1, length // 2))
        ctx.options = ratio, topk, chunk, scaling, report
        selection_scope = _SELECTION_CONTEXT.get()
        cache_bytes = report.get("selection_cache_bytes", 0)
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ValueError("QSA selection cache byte budget must be nonnegative")
        cache, replay = (selection_scope if selection_scope is not None else
                         (QSASelectionCache(cache_bytes), False) if cache_bytes else (None, False))
        if cache is not None:
            cache.begin(index_q, block_keys, ratio, topk, chunk, replay)
        ctx.selection_cache = cache
        groups = q.shape[1] // k.shape[1]
        output = torch.empty_like(q)
        with torch.autocast(device_type=q.device.type, enabled=False):
            key, value = _repeat_kv(k, groups), _repeat_kv(v, groups)
            for start in range(0, length, chunk):
                stop = min(start + chunk, length)
                # Stable selection never exposes keys >= stop for these causal
                # queries. Keep the full input strides and original SDPA backend;
                # even a masked-tail shape change requires a compiled parity gate.
                extent = min(length, ((stop + 1023) // 1024) * 1024) if report.get("trim_future_keys") else length
                mask = _selected_mask(index_q, block_keys, start, stop, ratio, topk, report, cache, extent)
                output[:, :, start:stop] = _native_sdpa(
                    q[:, :, start:stop], key[:, :, :extent], value[:, :, :extent], mask, scaling, report)
        if cache is not None:
            cache._state = "ready"
        ctx.save_for_backward(q, k, v, index_q, block_keys, output)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        q, k, v, index_q, block_keys, native_output = ctx.saved_tensors
        ratio, topk, chunk, scaling, report = ctx.options
        accumulation = torch.float64 if q.dtype == torch.float64 else torch.float32
        native_rounding = q.device.type == "cuda" and q.dtype == torch.bfloat16
        groups, length, dim = q.shape[1] // k.shape[1], q.shape[2], q.shape[3]
        head_origins = ctx.kv_head_origins
        dq = torch.zeros_like(q, dtype=accumulation)
        # Native repeat_kv receives one BF16 gradient per expanded query head,
        # then sums those rounded gradients into each original KV head.
        dk = torch.zeros_like(q, dtype=accumulation)
        dv = torch.zeros_like(q, dtype=accumulation)
        _extent(report, "max_kv_gradient_accumulator_extent", (2, *q.shape))
        report["max_kv_gradient_accumulator_bytes"] = max(
            report.get("max_kv_gradient_accumulator_bytes", 0),
            2 * dk.numel() * dk.element_size())
        batch_ids = torch.arange(q.shape[0], device=q.device)[:, None, None]
        with torch.autocast(device_type=q.device.type, enabled=False):
            for start in range(0, length, chunk):
                stop = min(start + chunk, length)
                indices, valid = _selected_indices(index_q, block_keys, start, stop, ratio, topk,
                                                   report, ctx.selection_cache)
                if indices.shape[-1] == 0:
                    continue
                scatter = indices.flatten(1).unsqueeze(-1).expand(-1, -1, dim)
                row_plan = None
                if report.get("deterministic_row_reduce"):
                    if q.device.type != "cuda" or accumulation != torch.float32:
                        raise ValueError("deterministic row reduction requires CUDA FP32 accumulators")
                    from .native_qsa_row_reduce import build_row_plan, add_outer_rows_
                    if ctx.reuse_expanded_kv:
                        from .native_qsa_row_reduce import add_outer_rows_pair_
                    row_plan = build_row_plan(indices.contiguous(), valid.contiguous(), length)
                for head in range(k.shape[1]):
                    # The actual CP repeat/exchange provenance, not equality of
                    # queries or upstream gradients, permits these two reads to
                    # survive until the next head. No gradient storage is shared.
                    if head_origins is None or head == 0 or head_origins[head] != head_origins[head - 1]:
                        keys = k[:, head][batch_ids, indices].to(accumulation)
                        values = v[:, head][batch_ids, indices].to(accumulation)
                    queries = q[:, head * groups:(head + 1) * groups, start:stop].to(accumulation)
                    scores = torch.einsum("bgcd,bcsd->bgcs", queries, keys) * scaling
                    scores.masked_fill_(~valid[:, None], -torch.inf)
                    # Boolean native SDPA returns zero for an empty selected row.
                    scores = torch.where(valid.any(-1)[:, None, :, None], scores, 0.)
                    probabilities = scores.softmax(-1).masked_fill(~valid[:, None], 0.)
                    if native_rounding:
                        probabilities = probabilities.to(q.dtype).to(accumulation)
                    _extent(report, "max_backward_score_extent", scores.shape)
                    upstream = grad_output[:, head * groups:(head + 1) * groups, start:stop].to(accumulation)
                    dp = torch.einsum("bgcd,bcsd->bgcs", upstream, values)
                    if native_rounding:
                        # Measured ScaledDotProductEfficientAttentionBackward0:
                        # Delta uses the rounded forward output, not P*dP. P and
                        # scaled dS are BF16 operands of FP32-accumulating GEMMs.
                        stored_output = native_output[:, head * groups:(head + 1) * groups, start:stop]
                        delta = (upstream * stored_output.to(accumulation)).sum(-1, keepdim=True)
                        ds = (probabilities * (dp - delta) * scaling).to(q.dtype).to(accumulation)
                    else:
                        ds = probabilities * (dp - (dp * probabilities).sum(-1, keepdim=True)) * scaling
                    dq[:, head * groups:(head + 1) * groups, start:stop] = torch.einsum(
                        "bgcs,bcsd->bgcd", ds, keys)
                    # Keep expanded query heads separate across all chunks.
                    # Deterministic accumulation forms each FP32 outer product
                    # in the ordered reducer, avoiding the [B,C,S,D] temporary.
                    for group in range(groups):
                        expanded_head = head * groups + group
                        if row_plan is None:
                            key_grad = torch.einsum("bcs,bcd->bcsd", ds[:, group], queries[:, group])
                            dk[:, expanded_head].scatter_add_(1, scatter, key_grad.flatten(1, 2))
                            del key_grad
                            value_grad = torch.einsum("bcs,bcd->bcsd", probabilities[:, group], upstream[:, group])
                            dv[:, expanded_head].scatter_add_(1, scatter, value_grad.flatten(1, 2))
                            del value_grad
                        elif ctx.reuse_expanded_kv:
                            add_outer_rows_pair_(
                                dk[:, expanded_head], ds[:, group].detach(), queries[:, group].detach(),
                                dv[:, expanded_head], probabilities[:, group].detach(),
                                upstream[:, group].detach(), row_plan)
                        else:
                            # FP32 saved-tensor views can retain requires_grad
                            # even inside this once-differentiable backward.
                            add_outer_rows_(dk[:, expanded_head], ds[:, group].detach(),
                                            queries[:, group].detach(), row_plan)
                            add_outer_rows_(dv[:, expanded_head], probabilities[:, group].detach(),
                                            upstream[:, group].detach(), row_plan)
                    del queries, scores, probabilities, upstream, dp, ds
                    if (head_origins is None or head + 1 == k.shape[1]
                            or head_origins[head] != head_origins[head + 1]):
                        # Release before allocating the next origin's gathers;
                        # at most one head's K/V pair is retained per chunk.
                        del keys, values
        # Casting each full expanded-head gradient before the head reduction
        # reproduces native repeat_kv autograd; do not fuse this into FP32 sum.
        # Release each accumulator before allocating the next native-dtype copy.
        dq = dq.to(q.dtype)
        dk = dk.to(k.dtype)
        if groups != 1:
            dk = dk.reshape(k.shape[0], k.shape[1], groups, length, dim).sum(2)
        dv = dv.to(v.dtype)
        if groups != 1:
            dv = dv.reshape(v.shape[0], v.shape[1], groups, length, dim).sum(2)
        return dq, dk, dv, *(None,) * (len(ctx.needs_input_grad) - 3)


def _index_features(indexer, hidden, positions, rotary):
    with torch.no_grad():
        batch, length, _ = hidden.shape
        cos, sin = positions
        if (cos.ndim != 3 or cos.shape != sin.shape or cos.shape[:2] != (batch, length)
                or cos.device != hidden.device or sin.device != hidden.device):
            raise ValueError("bounded_qsa requires full fresh rotary positions")
        ratio, dim = indexer.compress_ratio, indexer.index_head_dim
        qk = indexer.index_qk_proj(hidden)
        q, keys = qk.split([indexer.index_n_heads * dim, dim], -1)
        q = indexer.q_layernorm(q.reshape(batch, length, indexer.index_n_heads, dim))
        q = rotary(q, cos=cos, sin=sin, unsqueeze_dim=2)
        blocks = length // ratio
        pooled = keys[:, :blocks * ratio].reshape(batch, blocks, ratio, dim).float().mean(2)
        pooled = indexer.k_layernorm(pooled.to(keys.dtype))
        pooled = rotary(pooled.unsqueeze(2), cos=cos[:, :blocks * ratio:ratio],
                        sin=sin[:, :blocks * ratio:ratio], unsqueeze_dim=2).squeeze(2)
        return q, pooled


@contextmanager
def bounded_qsa(reference, *, query_chunk_size=64, deterministic_row_reduce=False, per_head_backward=False,
                selection_topk=False, selection_cache_bytes=0):
    """Temporarily patch only this reference's QSA modules and model-input hook.

    Keep the context open through prefix collection and checkpointed backward.
    Input must be fresh, contiguous, unpadded text with cache disabled. Attention
    weights, nonzero dropout and arbitrary masks/positions fail closed. Captured
    prefix metadata consists solely of a primitive tuple, so native_mid_lora's
    immutable boundary snapshots need no special cases. Parameters are untouched.

    selection_topk replaces only the stable block sort with exact integer keys.
    selection_cache_bytes caps compressed choices per attention invocation, not
    per model: simultaneous retained layers multiply that cap. Zero keeps the
    original recomputation. An explicit qsa_selection_context additionally shares
    choices with that invocation's nonreentrant checkpoint replay. Attention key
    extent, backend, probability rounding and gradient reduction are unchanged.
    """
    if type(query_chunk_size) is not int or query_chunk_size <= 0:
        raise ValueError("bounded_qsa query_chunk_size must be a positive integer")
    if type(deterministic_row_reduce) is not bool or (deterministic_row_reduce and query_chunk_size > 128):
        raise ValueError("deterministic row reduction requires a boolean flag and chunks <=128")
    if type(per_head_backward) is not bool:
        raise ValueError("per-head backward selection must be boolean")
    if type(selection_topk) is not bool:
        raise ValueError("QSA top-k selection flag must be boolean")
    if type(selection_cache_bytes) is not int or selection_cache_bytes < 0:
        raise ValueError("QSA selection cache byte budget must be nonnegative")
    model = reference.model
    if getattr(model, "_bounded_qsa_active", False):
        raise ValueError("bounded_qsa contexts cannot overlap on the same model")
    native = importlib.import_module(type(model).__module__)
    attentions = [m for m in model.modules() if isinstance(m, native.Qwen4ExpTextAttention)]
    indexers = [m for m in model.modules() if isinstance(m, native.Qwen4ExpTextQSAIndexer)]
    if not attentions or {id(m.indexer) for m in attentions} != {id(m) for m in indexers}:
        raise ValueError("bounded_qsa requires native QSA attention/indexer pairs")
    for module in indexers:
        if (module.index_kv_heads != 1 or module.compress_ratio <= 0 or module.block_topk < 0
                or module.index_n_heads <= 0 or module.index_head_dim <= 0
                or module.block_topk != module.token_budget // module.compress_ratio):
            raise ValueError("bounded_qsa unsupported native indexer geometry")
    if any(m.attention_dropout != 0 for m in attentions):
        raise ValueError("bounded_qsa requires zero configured attention dropout")
    if any(m.config._attn_implementation != "sdpa" for m in attentions):
        raise ValueError("bounded_qsa requires the native SDPA attention implementation")
    report = {"implementation": "bounded_native_sdpa_measured_bf16_backward", "indexers": len(indexers),
              "query_chunk_size": query_chunk_size, "full_sequence_square_mask": False,
              "deterministic_row_reduce": deterministic_row_reduce,
              "per_head_backward": per_head_backward,
              "selection_topk": selection_topk, "selection_cache_bytes": selection_cache_bytes,
              "selection_autograd": False, "attention_accumulation": "native_sdpa_original_dtype",
              "cuda_bf16_backend": "efficient_attention_only",
              "kv_gradient_accumulation": "expanded_heads_fp64_for_fp64_else_fp32_then_native_cast_then_head_sum",
              "backward_probabilities": "recomputed_softmax_bf16_rounded_on_cuda_bf16_else_fp32_or_fp64",
              "backward_delta": "saved_native_output_dot_upstream_on_cuda_bf16_else_probability_dot_dp",
              "backward_scaled_ds": "bf16_rounded_on_cuda_bf16_else_fp32_or_fp64",
              "saved_native_output": True,
              "measured_backward_backend": "ScaledDotProductEfficientAttentionBackward0_cuda_bf16",
              "native_backward_bitwise_parity": False,
              "attention_key_extent": "full_sequence", "enable_gqa": False,
              "compute_complexity": "quadratic_attention_chunk_bounded_memory",
              "topk_ties": "stable_descending_score_then_ascending_block_index",
              "mask_contract": "fresh_unpadded_contiguous_causal_primitive_metadata",
              "higher_order_gradients": False, "max_temporary_mask_extent": [0],
              "max_selected_index_extent": [0], "max_attention_score_extent": [0],
              "max_backward_score_extent": [0],
              "max_kv_gradient_accumulator_extent": [0], "max_kv_gradient_accumulator_bytes": 0,
              "indexer_geometry": [{"compress_ratio": m.compress_ratio,
                                    "block_topk": m.block_topk,
                                    "token_budget": m.token_budget} for m in indexers]}
    signature = inspect.signature(model.forward)

    def prepare(_module, args, kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        values = bound.arguments
        extra = values.get("kwargs", {})
        if values.get("past_key_values") is not None or values.get("use_cache"):
            raise ValueError("bounded_qsa does not support cache")
        if extra.get("output_attentions") or extra.get("cache_position") is not None:
            raise ValueError("bounded_qsa does not support attention output or cache positions")
        ids, embeds = values.get("input_ids"), values.get("inputs_embeds")
        if (ids is None) == (embeds is None):
            raise ValueError("bounded_qsa requires exactly one input source")
        source = ids if ids is not None else embeds
        if source.ndim != (2 if ids is not None else 3) or min(source.shape[:2]) <= 0:
            raise ValueError("bounded_qsa requires nonempty batch/sequence inputs")
        batch, length = source.shape[:2]
        mask = values.get("attention_mask")
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != (batch, length)
                                 or mask.device != source.device or not bool((mask == 1).all())):
            raise ValueError("bounded_qsa rejects padding, packed sequences and custom masks")
        positions = values.get("position_ids")
        if positions is not None:
            expected = torch.arange(length, device=source.device)
            if (positions.device != source.device or positions.ndim not in (2, 3)
                    or positions.shape[-2:] != (batch, length)
                    or (positions.ndim == 3 and positions.shape[0] not in (1, 3, 4))
                    or not bool((positions == expected).all())):
                raise ValueError("bounded_qsa requires contiguous zero-based text positions")
        # HF5.17 and HF5.19 name the same indexed-attention mask differently.
        # Both readers receive the identical bounded marker, never a dense mask.
        marker = (_MARKER, batch, length)
        values["attention_mask"] = {"qwen_sparse_attention": marker,
                                    "indexed_attention": marker, "linear_attention": None}
        values["use_cache"] = False
        report["sequence_length"] = length
        report["batch_size"] = batch
        return bound.args, bound.kwargs

    def index_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None):
        if past_key_values is not None:
            raise ValueError("bounded_qsa does not support indexer cache")
        _check_metadata(attention_mask, hidden_states)
        return _index_features(self, hidden_states, position_embeddings, native.apply_rotary_pos_emb)

    def attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        if past_key_values is not None or kwargs.get("use_cache") or kwargs.get("output_attentions"):
            raise ValueError("bounded_qsa does not support cache or attention weights")
        if self.attention_dropout != 0:
            raise ValueError("bounded_qsa requires zero attention dropout")
        if kwargs.get("position_bias") is not None:
            raise ValueError("bounded_qsa does not support custom SDPA position bias")
        _check_metadata(attention_mask, hidden_states)
        index_q, block_keys = self.indexer(hidden_states, position_embeddings, attention_mask, None)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        queries, gate = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2).chunk(2, -1)
        queries = self.q_norm(queries.reshape(hidden_shape)).transpose(1, 2)
        keys = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        values = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        queries, keys = native.apply_rotary_pos_emb(queries, keys, *position_embeddings)
        if per_head_backward:
            # Keep the original BF16 expanded-head gradient cast, then let the
            # ordinary repeat autograd sum all heads on their token owner.
            groups = queries.shape[1] // keys.shape[1]
            keys, values = _repeat_kv(keys, groups), _repeat_kv(values, groups)
        # Never let even an oversized requested chunk create a full NxN tensor.
        chunk = min(query_chunk_size, max(1, hidden_states.shape[1] // 2))
        output = _ChunkedSDPAAttention.apply(queries, keys, values, index_q, block_keys,
            self.indexer.compress_ratio, self.indexer.block_topk, chunk, self.scaling, report)
        output = output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        output = output * torch.sigmoid(gate.reshape(*input_shape, -1))
        return self.o_proj(output), None

    originals = [(m, "forward" in m.__dict__, m.__dict__.get("forward")) for m in (*indexers, *attentions)]
    handle = None
    model._bounded_qsa_active = True
    try:
        for module in indexers:
            module.forward = types.MethodType(index_forward, module)
        for module in attentions:
            module.forward = types.MethodType(attention_forward, module)
        handle = model.register_forward_pre_hook(prepare, with_kwargs=True)
        yield report
    finally:
        if handle is not None:
            handle.remove()
        for module, owned, original in originals:
            if owned:
                module.forward = original
            else:
                del module.forward
        del model._bounded_qsa_active
