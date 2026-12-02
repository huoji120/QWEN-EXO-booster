"""Fresh-sequence Ulysses attention for the native Qwen4Exp training model.

Projection and output/gate work stays on token owners. Only projected heads and
small detached QSA index features cross sequence partitions. Keep this context
open through checkpoint replay and backward; parameters are never replaced.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib
import types

import torch
import torch.nn.functional as F
from .native_context_collectives import ContextLayout

from .native_long_context_qsa import _ChunkedSDPAAttention, _MARKER, _repeat_kv


def _check_fresh(kwargs):
    for name in ("past_key_values", "past_key_value", "cache_params", "cache_position",
                 "position_bias", "cu_seq_lens_q", "cu_seq_lens_k", "cu_seqlens",
                 "initial_state"):
        if kwargs.get(name) is not None:
            raise ValueError(f"context attention does not support {name}")
    if kwargs.get("use_cache") or kwargs.get("output_attentions"):
        raise ValueError("context attention requires cache and attention outputs disabled")


def _check_hidden(hidden, layout, batch, device):
    if (hidden.ndim != 3 or hidden.shape[:2] != (batch, layout.local_length)
            or hidden.device != device):
        raise ValueError("context attention requires the declared local token partition")


def _positions(position_embeddings, hidden, layout, batch):
    if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
        raise ValueError("context attention requires global cosine/sine positions")
    cos, sin = position_embeddings
    if (not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor)
            or cos.ndim != 3 or cos.shape != sin.shape
            or cos.shape[:2] != (batch, layout.total_length)
            or cos.device != hidden.device or sin.device != hidden.device):
        raise ValueError("context attention requires full fresh rotary positions")
    start, stop = layout.offset, layout.offset + layout.local_length
    return cos[:, start:stop], sin[:, start:stop]


def _index_features(indexer, hidden, positions, layout, rotary):
    """Partition native_long_context_qsa._index_features without gathering hidden.

    All index heads contribute to selection. Raw keys are gathered *before*
    FP32 pooling, so a compressed block may straddle uneven token partitions.
    """
    with torch.no_grad():
        batch, length, _ = hidden.shape
        cos, sin = positions
        start, stop = layout.offset, layout.offset + length
        ratio, dim = indexer.compress_ratio, indexer.index_head_dim
        qk = indexer.index_qk_proj(hidden)
        q, keys = qk.split([indexer.index_n_heads * dim, dim], -1)
        q = indexer.q_layernorm(q.reshape(batch, length, indexer.index_n_heads, dim))
        q = rotary(q, cos=cos[:, start:stop], sin=sin[:, start:stop], unsqueeze_dim=2)
        q = layout.gather_sequence_no_grad(q)
        keys = layout.gather_sequence_no_grad(keys)
        blocks = layout.total_length // ratio
        pooled = keys[:, :blocks * ratio].reshape(batch, blocks, ratio, dim).float().mean(2)
        pooled = indexer.k_layernorm(pooled.to(keys.dtype))
        pooled = rotary(pooled.unsqueeze(2), cos=cos[:, :blocks * ratio:ratio],
                        sin=sin[:, :blocks * ratio:ratio], unsqueeze_dim=2).squeeze(2)
        return q, pooled


def _expanded_kv_head_origins(kv_heads, groups, query_heads, layout):
    """Origins after native repeat_kv and ContextLayout's contiguous head split.

    This is provenance, not an equality guess from shapes or tensor values.
    Unknown layout implementations and incompatible geometries retain the
    ordinary per-head gather path.
    """
    if (type(layout) is not ContextLayout
            or any(type(value) is not int or value <= 0 for value in (kv_heads, groups, query_heads))
            or kv_heads * groups != query_heads or query_heads % layout.world_size):
        return None
    local_heads = query_heads // layout.world_size
    first = layout.rank * local_heads
    return tuple(head // groups for head in range(first, first + local_heads))


@contextmanager
def context_parallel_attention(reference, layout, full_input_ids, query_chunk_size=128, *,
                               training_qsa_topk=False, training_qsa_cache_bytes=0):
    """Patch this reference's QSA/indexer/GDN instances, then restore on exit.

    ``layout`` implements B,T,H,D sequence_to_heads/heads_to_sequence, detached
    gather_sequence_no_grad. QSA receives global
    ``position_embeddings`` and either no mask or the full-sequence bounded-QSA
    marker. GDN receives no mask. Cache, packed sequences and padding are not
    supported. The caller supplies zero-based global RoPE and unpadded input IDs.
    GDN convolves full-sequence channel partitions with frozen per-rank weights;
    it does not exchange temporal halos or partially accumulated input gradients.
    Set the yielded report's ``training_reuse_expanded_kv`` before forward to
    reuse read-only gathered K/V within proven repeated-head runs in backward;
    gradients, native casts, repeat reduction and head exchange stay unchanged.
    """
    if type(query_chunk_size) is not int or query_chunk_size <= 0:
        raise ValueError("context attention query_chunk_size must be positive")
    if (not isinstance(full_input_ids, torch.Tensor) or full_input_ids.ndim != 2
            or full_input_ids.shape[0] <= 0 or full_input_ids.shape[1] != layout.total_length
            or full_input_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("context attention requires full unpadded input IDs")
    batch, total = full_input_ids.shape
    model = reference.model
    if getattr(model, "_context_parallel_attention_active", False):
        raise ValueError("context attention contexts cannot overlap")
    if getattr(model, "_bounded_qsa_active", False):
        raise ValueError("context attention cannot overlap bounded_qsa")
    native = importlib.import_module(type(model).__module__)
    attentions = [m for m in model.modules() if isinstance(m, native.Qwen4ExpTextAttention)]
    indexers = [m for m in model.modules() if isinstance(m, native.Qwen4ExpTextQSAIndexer)]
    gdns = [m for m in model.modules() if isinstance(m, native.Qwen4ExpTextGatedDeltaNet)]
    if not attentions or not gdns or {id(m.indexer) for m in attentions} != {id(m) for m in indexers}:
        raise ValueError("context attention requires native hybrid QSA/indexer/GDN modules")
    for module in attentions:
        config = module.config
        if (module.attention_dropout != 0 or config._attn_implementation != "sdpa"
                or config.num_attention_heads % layout.world_size
                or config.num_attention_heads % config.num_key_value_heads
                or module.num_key_value_groups != config.num_attention_heads // config.num_key_value_heads):
            raise ValueError("context attention unsupported QSA heads, dropout or backend")
    for module in indexers:
        if (module.index_kv_heads != 1 or module.compress_ratio <= 0
                or module.index_n_heads <= 0 or module.index_head_dim <= 0
                or module.block_topk < 0
                or module.block_topk != module.token_budget // module.compress_ratio):
            raise ValueError("context attention unsupported QSA indexer geometry")
    convolution_parameters = {}
    for module in gdns:
        if (module.num_v_heads % layout.world_size or module.num_k_heads % layout.world_size
                or module.num_v_heads % module.num_k_heads or module.conv_kernel_size != 4):
            raise ValueError("context attention unsupported GDN heads or convolution geometry")
        weight, bias = module.conv1d.weight, module.conv1d.bias
        if weight.requires_grad or (bias is not None and bias.requires_grad):
            raise ValueError("context attention requires frozen GDN convolution parameters")
        if (weight.shape != (2 * module.key_dim + module.value_dim, 1, module.conv_kernel_size)
                or weight.device != full_input_ids.device
                or (bias is not None and (bias.shape != (weight.shape[0],) or bias.device != weight.device))):
            raise ValueError("context attention unsupported GDN convolution parameter layout")
        # Each rank owns corresponding Q/K/V heads, not one contiguous slice of
        # the packed QKV axis. Frozen slices are materialized once per context.
        sizes = (module.key_dim, module.key_dim, module.value_dim)
        def local_channels(value):
            return torch.cat([
                part.narrow(0, layout.rank * (size // layout.world_size), size // layout.world_size)
                for part, size in zip(value.detach().split(sizes, dim=0), sizes)
            ], dim=0)
        convolution_parameters[module] = (
            local_channels(weight).squeeze(1), None if bias is None else local_channels(bias))
    report = {
        "implementation": "ulysses_native_qsa_gdn", "world_size": layout.world_size,
        "rank": layout.rank, "sequence_length": total, "local_sequence_length": layout.local_length,
        "sequence_offset": layout.offset, "query_chunk_size": query_chunk_size,
        "deterministic_row_reduce": True,
        "training_reuse_expanded_kv": False,
        "selection_topk": training_qsa_topk,
        # Suffix checkpoint contexts own their caches; do not allocate a second
        # autograd cache in the frozen prefix or in the layer replay.
        "selection_cache_bytes": 0,
        "qsa_modules": len(attentions), "gdn_modules": len(gdns),
        "selection_autograd": False, "indexer_heads": [m.index_n_heads for m in indexers],
        "indexer_pooling": "global_raw_keys_fp32_mean_then_native_dtype_norm_rope",
        "full_hidden_all_gather": False, "full_sequence_square_mask": False,
        "kv_repetition": "local_before_head_exchange_native_cast_before_original_head_reduction",
        "gdn_repetition": "full_sequence_head_local_repeat_interleave_after_convolution",
        "gdn_state": "full_sequence_per_head_no_cross_partition_state",
        "gdn_convolution": "full_sequence_per_head_frozen_channel_partition",
        "gdn_convolution_halo": 0, "native_backward_bitwise_parity": False,
    }
    marker = (_MARKER, batch, total)

    def check_qsa(hidden_states, attention_mask):
        _check_hidden(hidden_states, layout, batch, full_input_ids.device)
        if attention_mask is not None and (not isinstance(attention_mask, tuple) or attention_mask != marker):
            raise ValueError("context QSA rejects padding, packed sequences and custom masks")

    def index_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None):
        if past_key_values is not None:
            raise ValueError("context QSA indexer does not support cache")
        check_qsa(hidden_states, attention_mask)
        _positions(position_embeddings, hidden_states, layout, batch)
        return _index_features(self, hidden_states, position_embeddings, layout, native.apply_rotary_pos_emb)

    def attention_forward(self, hidden_states, position_embeddings, attention_mask=None,
                          past_key_values=None, **kwargs):
        _check_fresh(dict(kwargs, past_key_values=past_key_values))
        check_qsa(hidden_states, attention_mask)
        if self.attention_dropout != 0:
            raise ValueError("context QSA requires zero attention dropout")
        local_positions = _positions(position_embeddings, hidden_states, layout, batch)
        index_q, block_keys = self.indexer(hidden_states, position_embeddings, attention_mask, None)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        queries, gate = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2).chunk(2, -1)
        queries = self.q_norm(queries.reshape(hidden_shape)).transpose(1, 2)
        keys = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        values = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        queries, keys = native.apply_rotary_pos_emb(queries, keys, *local_positions)
        # Repeat on token owners before exchanging heads. Backward first returns
        # every expanded head in BF16, then performs the original 12-way sum;
        # never reduce 6 heads remotely and sum those partial reductions again.
        kv_head_origins = None
        if report.get("training_reuse_expanded_kv") and keys.shape == values.shape:
            kv_head_origins = _expanded_kv_head_origins(
                keys.shape[1], self.num_key_value_groups, queries.shape[1], layout)
        keys = _repeat_kv(keys, self.num_key_value_groups)
        values = _repeat_kv(values, self.num_key_value_groups)
        queries = layout.sequence_to_heads(queries.transpose(1, 2)).transpose(1, 2)
        keys = layout.sequence_to_heads(keys.transpose(1, 2)).transpose(1, 2)
        values = layout.sequence_to_heads(values.transpose(1, 2)).transpose(1, 2)
        output = _ChunkedSDPAAttention.apply(
            queries, keys, values, index_q, block_keys, self.indexer.compress_ratio,
            self.indexer.block_topk, query_chunk_size, self.scaling, report, kv_head_origins)
        output = layout.heads_to_sequence(output.transpose(1, 2))
        output = output.reshape(*input_shape, -1).contiguous()
        output = output * torch.sigmoid(gate.reshape(*input_shape, -1))
        return self.o_proj(output), None

    def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        _check_fresh(dict(kwargs, cache_params=cache_params))
        _check_hidden(hidden_states, layout, batch, full_input_ids.device)
        if attention_mask is not None:
            raise ValueError("context GDN rejects padding, packed sequences and custom masks")
        seq_len = layout.local_length
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        query, key, value = mixed_qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = layout.sequence_to_heads(query.reshape(batch, seq_len, -1, self.head_k_dim))
        key = layout.sequence_to_heads(key.reshape(batch, seq_len, -1, self.head_k_dim))
        value = layout.sequence_to_heads(value.reshape(batch, seq_len, -1, self.head_v_dim))
        # Convolution sees the complete sequence for each owned channel. This
        # keeps native BF16 activation/backward rounding and avoids summing
        # separately rounded convolution gradients at temporal shard boundaries.
        mixed_qkv = torch.cat((query.flatten(2), key.flatten(2), value.flatten(2)), dim=-1)
        weight, bias = convolution_parameters[self]
        mixed_qkv = native.causal_conv1d_fn(
            mixed_qkv.transpose(1, 2), weight, bias, activation=self.activation).transpose(1, 2)
        local_key_dim = self.key_dim // layout.world_size
        local_value_dim = self.value_dim // layout.world_size
        query, key, value = mixed_qkv.split([local_key_dim, local_key_dim, local_value_dim], dim=-1)
        query = query.reshape(batch, total, -1, self.head_k_dim)
        key = key.reshape(batch, total, -1, self.head_k_dim)
        value = value.reshape(batch, total, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        repetitions = self.num_v_heads // self.num_k_heads
        if repetitions > 1:
            query = query.repeat_interleave(repetitions, dim=2)
            key = key.repeat_interleave(repetitions, dim=2)
        g = layout.sequence_to_heads(g.unsqueeze(-1)).squeeze(-1)
        beta = layout.sequence_to_heads(beta.unsqueeze(-1)).squeeze(-1)
        output, _ = native.torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=True)
        output = layout.heads_to_sequence(output)
        output = self.norm(output.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(output.reshape(batch, seq_len, -1))

    modules = (*indexers, *attentions, *gdns)
    originals = [(m, "forward" in m.__dict__, m.__dict__.get("forward")) for m in modules]
    model._context_parallel_attention_active = True
    try:
        for module in indexers:
            module.forward = types.MethodType(index_forward, module)
        for module in attentions:
            module.forward = types.MethodType(attention_forward, module)
        for module in gdns:
            module.forward = types.MethodType(gdn_forward, module)
        yield report
    finally:
        for module, owned, original in originals:
            if owned:
                module.forward = original
            else:
                del module.forward
        del model._context_parallel_attention_active
