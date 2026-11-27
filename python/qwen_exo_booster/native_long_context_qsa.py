"""Opt-in, fresh-sequence QSA training without sequence-square tensors.

Selection retains the installed training selector's FP32 scoring and stable
block ties. Forward uses full-key native SDPA in the original dtype. First-order
backward uses measured CUDA BF16 efficient-attention rounding: native output for
Delta, native-dtype probabilities and scaled dS, then FP32 gradient accumulation.
Other dtypes retain mathematical FP32/FP64 backward. Bitwise parity is not claimed.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import inspect
import math
import types

import torch
from torch.autograd.function import once_differentiable


_MARKER = "bounded_qsa_unpadded_causal_v1"


def _extent(report, name, shape):
    shape = list(shape)
    if name not in report or math.prod(shape) >= math.prod(report[name]):
        report[name] = shape


def _check_metadata(metadata, hidden):
    expected = (_MARKER, hidden.shape[0], hidden.shape[1])
    if not isinstance(metadata, tuple) or metadata != expected:
        raise ValueError("bounded_qsa requires verified fresh unpadded causal metadata")


def _selected_indices(index_q, block_keys, start, stop, ratio, topk, report):
    """Return only this chunk's token indices and valid slots, never a QxN mask."""
    batch, length = index_q.shape[:2]
    blocks = block_keys.shape[1]
    device = index_q.device
    queries = torch.arange(start, stop, device=device)
    complete = (queries + 1) // ratio
    count = min(topk, blocks)
    if count:
        block_ids = torch.arange(blocks, device=device)
        visible = block_ids[None, :] < complete[:, None]
        _extent(report, "max_temporary_mask_extent", visible.shape)
        if count == blocks:
            chosen = block_ids.expand(batch, stop - start, -1)
        else:
            scores = torch.matmul(index_q[:, start:stop].float().transpose(1, 2),
                                  block_keys.float().transpose(1, 2).unsqueeze(1))
            scores = scores.relu_().sum(1) / math.sqrt(index_q.shape[-1])
            scores.masked_fill_(~visible.unsqueeze(0), -torch.inf)
            chosen = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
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
    # Ascending token order mirrors dense masked attention's reduction order.
    tokens = tokens.masked_fill(~valid, length).sort(dim=-1).values
    valid = tokens < length
    _extent(report, "max_selected_index_extent", tokens.shape)
    _extent(report, "max_temporary_mask_extent", valid.shape)
    return tokens.clamp_max(length - 1), valid


def _repeat_kv(hidden, groups):
    # Match transformers.integrations.sdpa_attention.repeat_kv exactly. Native
    # CPU/CUDA SDPA disables enable_gqa when a boolean attention mask is supplied.
    if groups == 1:
        return hidden
    batch, heads, length, dim = hidden.shape
    return hidden[:, :, None].expand(batch, heads, groups, length, dim).reshape(
        batch, heads * groups, length, dim)


def _selected_mask(index_q, block_keys, start, stop, ratio, topk, report):
    indices, valid = _selected_indices(index_q, block_keys, start, stop, ratio, topk, report)
    batch, length = index_q.shape[:2]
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
    @staticmethod
    def forward(ctx, q, k, v, index_q, block_keys, ratio, topk, chunk, scaling, report):
        if (q.ndim != 4 or k.ndim != 4 or v.shape != k.shape
                or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]
                or q.shape[1] % k.shape[1] or q.dtype != k.dtype or k.dtype != v.dtype
                or q.device != k.device or k.device != v.device
                or q.device.type not in ("cpu", "cuda")
                or q.dtype not in (torch.float64, torch.float32, torch.bfloat16, torch.float16)):
            raise ValueError("bounded_qsa unsupported Q/K/V geometry or precision")
        if type(chunk) is not int or chunk <= 0:
            raise ValueError("bounded_qsa query chunk must be positive")
        length = q.shape[2]
        chunk = min(chunk, max(1, length // 2))
        ctx.options = ratio, topk, chunk, scaling, report
        groups = q.shape[1] // k.shape[1]
        output = torch.empty_like(q)
        with torch.autocast(device_type=q.device.type, enabled=False):
            key, value = _repeat_kv(k, groups), _repeat_kv(v, groups)
            for start in range(0, length, chunk):
                stop = min(start + chunk, length)
                mask = _selected_mask(index_q, block_keys, start, stop, ratio, topk, report)
                output[:, :, start:stop] = _native_sdpa(
                    q[:, :, start:stop], key, value, mask, scaling, report)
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
                indices, valid = _selected_indices(index_q, block_keys, start, stop, ratio, topk, report)
                if indices.shape[-1] == 0:
                    continue
                scatter = indices.flatten(1).unsqueeze(-1).expand(-1, -1, dim)
                for head in range(k.shape[1]):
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
                    # One head's [B,C,S,D] outer product at a time avoids the
                    # much larger [B,groups,C,S,D] gradient temporary.
                    for group in range(groups):
                        expanded_head = head * groups + group
                        key_grad = torch.einsum("bcs,bcd->bcsd", ds[:, group], queries[:, group])
                        dk[:, expanded_head].scatter_add_(1, scatter, key_grad.flatten(1, 2))
                        del key_grad
                        value_grad = torch.einsum("bcs,bcd->bcsd", probabilities[:, group], upstream[:, group])
                        dv[:, expanded_head].scatter_add_(1, scatter, value_grad.flatten(1, 2))
                        del value_grad
                    del keys, values, queries, scores, probabilities, upstream, dp, ds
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
        return dq, dk, dv, *(None,) * 7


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
def bounded_qsa(reference, *, query_chunk_size=64):
    """Temporarily patch only this reference's QSA modules and model-input hook.

    Keep the context open through prefix collection and checkpointed backward.
    Input must be fresh, contiguous, unpadded text with cache disabled. Attention
    weights, nonzero dropout and arbitrary masks/positions fail closed. Captured
    prefix metadata consists solely of a primitive tuple, so native_mid_lora's
    immutable boundary snapshots need no special cases. Parameters are untouched.
    """
    if type(query_chunk_size) is not int or query_chunk_size <= 0:
        raise ValueError("bounded_qsa query_chunk_size must be a positive integer")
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
                    or (positions.ndim == 3 and positions.shape[0] not in (1, 4))
                    or not bool((positions == expected).all())):
                raise ValueError("bounded_qsa requires contiguous zero-based text positions")
        values["attention_mask"] = {"qwen_sparse_attention": (_MARKER, batch, length),
                                    "linear_attention": None}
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
