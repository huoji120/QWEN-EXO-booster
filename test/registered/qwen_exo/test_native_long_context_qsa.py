"""CPU and explicitly opted-in CUDA QSA oracles; no checkpoint or corpus loads."""
import inspect
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

from qwen_exo_booster.native_long_context_qsa import (
    _MARKER, _ChunkedSDPAAttention, _selected_indices, _selected_mask, bounded_qsa,
)


def _dense_mask(index_q, block_keys, ratio, topk):
    batch, length = index_q.shape[:2]
    mask = torch.zeros(batch, 1, length, length, dtype=torch.bool, device=index_q.device)
    for b in range(batch):
        for query in range(length):
            complete = (query + 1) // ratio
            scores = (index_q[b, query].float() @ block_keys[b, :complete].float().T)
            scores = scores.relu().sum(0) / math.sqrt(index_q.shape[-1])
            selected = scores.argsort(descending=True, stable=True)[:min(complete, topk)]
            for block in selected.tolist():
                mask[b, 0, query, block * ratio:(block + 1) * ratio] = True
            mask[b, 0, query, complete * ratio:query + 1] = True
    return mask


def _dense_attention(q, k, v, mask, scale):
    groups = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    scores = q @ k.transpose(-1, -2) * scale
    scores = scores.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(-1, keepdim=True), scores, 0.)
    weights = scores.softmax(-1).masked_fill(~mask, 0.)
    return weights @ v


@pytest.mark.parametrize("ratio,topk,length", [(1, 0, 9), (1, 3, 17), (3, 0, 13),
    (3, 2, 19), (4, 7, 15), (4, 2, 3), (4, 2, 20)])
@pytest.mark.parametrize("chunk", [1, 4, 7])
@pytest.mark.parametrize("ties", [False, True])
def test_chunked_sdpa_forward_and_all_qkv_gradients(ratio, topk, length, chunk, ties):
    generator = torch.Generator().manual_seed(123)
    q, k, v = [torch.randn(2, heads, length, 4, generator=generator, dtype=torch.float64,
                           requires_grad=True) for heads in (4, 2, 2)]
    index_q = torch.randn(2, length, 3, 4, generator=generator)
    block_keys = torch.randn(2, length // ratio, 4, generator=generator)
    if ties:
        index_q.zero_()
    mask = _dense_mask(index_q, block_keys, ratio, topk)
    report = {}
    for start in range(0, length, chunk):
        stop = min(start + chunk, length)
        indices, valid = _selected_indices(index_q, block_keys, start, stop, ratio, topk, report)
        actual_mask = torch.zeros(2, stop - start, length + 1, dtype=torch.bool)
        actual_mask.scatter_(-1, torch.where(valid, indices, length), True)
        assert torch.equal(actual_mask[..., :length], mask[:, 0, start:stop])
    expected = _dense_attention(q, k, v, mask, .37)
    weight = torch.randn(expected.shape, generator=generator, dtype=torch.float64)
    wanted_grads = torch.autograd.grad((expected * weight).sum(), (q, k, v))
    actual = _ChunkedSDPAAttention.apply(q, k, v, index_q, block_keys, ratio, topk, chunk, .37, report)
    actual_grads = torch.autograd.grad((actual * weight).sum(), (q, k, v))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    for got, want in zip(actual_grads, wanted_grads):
        torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-12)
    assert report["max_selected_index_extent"][1] <= chunk
    assert report["max_selected_index_extent"][2] <= topk * ratio + ratio - 1
    assert report["max_kv_gradient_accumulator_extent"] == [2, *q.shape]
    assert report["max_kv_gradient_accumulator_bytes"] == 2 * q.numel() * q.element_size()
    json.dumps(report)


def test_saved_autograd_state_is_linear_not_per_chunk():
    length, ratio = 97, 4
    q = torch.randn(1, 4, length, 8, requires_grad=True)
    k = torch.randn(1, 2, length, 8, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    index_q = torch.randn(1, length, 3, 8)
    block_keys = torch.randn(1, length // ratio, 8)
    saved = []
    def pack(tensor):
        saved.append(tuple(tensor.shape))
        return tensor
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result = _ChunkedSDPAAttention.apply(q, k, v, index_q, block_keys, ratio, 3, 7, .5, {})
    # The native forward output adds one linear tensor, never per-chunk state.
    assert saved == [tuple(t.shape) for t in (q, k, v, index_q, block_keys, result)]
    result.square().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))


def _native_fixture():
    native = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    config = SimpleNamespace(hidden_size=24, indexer_n_heads=3, indexer_kv_heads=1,
        indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=3, rms_norm_eps=1e-6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, attention_dropout=0.,
        attention_bias=True, _attn_implementation="sdpa", ple_layer_ids=[], hc_count=1,
        num_hidden_layers=1)
    attention = native.Qwen4ExpTextAttention(config, 0).double()

    class Rotary(torch.nn.Module):
        def forward(self, hidden, positions):
            angles = positions[0].to(hidden.dtype)[..., None] * torch.arange(
                1, 5, device=hidden.device, dtype=hidden.dtype)[None, None] * .01
            angles = angles.repeat(1, 1, 2)
            return angles.cos(), angles.sin()

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = attention
        def forward(self, hidden, position_embeddings, attention_mask, past_key_values=None, **kwargs):
            return self.self_attn(hidden, position_embeddings, attention_mask, past_key_values)[0]

    class Harness(torch.nn.Module):
        # Use the real native model's mask-creation and per-layer call path,
        # without constructing its MLP/PLE/GDN or loading any model assets.
        forward = inspect.unwrap(native.Qwen4ExpTextModel.forward)
        def __init__(self):
            super().__init__()
            self.config = config
            self.embed_tokens = torch.nn.Embedding(32, 24).double()
            self.layers = torch.nn.ModuleList([Decoder()])
            self.rotary_emb = Rotary()
            self.hyper_connection_mixer = torch.nn.Identity()
    Harness.__module__ = native.__name__
    model = Harness()
    return native, SimpleNamespace(model=model), attention


def test_native_attention_input_parameter_gradients_and_hook_restoration(monkeypatch):
    from qwen_exo_booster.native_ple_qsa_training import install_chunked_qsa
    native, reference, attention = _native_fixture()
    length = 19
    hidden = torch.randn(2, length, 24, dtype=torch.float64, requires_grad=True)
    position_ids = torch.arange(length).view(1, 1, -1).expand(3, 2, -1)
    positions = reference.model.rotary_emb(hidden, position_ids)
    mask = torch.ones(length, length, dtype=torch.bool).tril().expand(2, 1, -1, -1)
    install_chunked_qsa(reference.model, native, 4)
    original_indexer = attention.indexer.forward
    original_attention = attention.forward
    expected = attention(hidden, positions, mask)[0]
    weight = torch.randn_like(expected)
    expected.mul(weight).sum().backward()
    wanted_input = hidden.grad.clone()
    wanted_params = {name: p.grad.clone() for name, p in attention.named_parameters() if p.grad is not None}
    hidden.grad = None
    attention.zero_grad(set_to_none=True)
    hook_count = len(reference.model._forward_pre_hooks)
    def forbidden_mask(**kwargs):
        raise AssertionError("native full causal mask allocation was reached")
    monkeypatch.setattr(native, "create_causal_mask", forbidden_mask)
    monkeypatch.setattr(native, "create_recurrent_attention_mask", forbidden_mask)
    captured = []
    capture = reference.model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs.copy()), with_kwargs=True)
    try:
        with bounded_qsa(reference, query_chunk_size=4) as report:
            actual = reference.model(inputs_embeds=hidden, use_cache=False).last_hidden_state
            assert captured[0]["attention_mask"] == (_MARKER, 2, length)
            actual.mul(weight).sum().backward()
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
            torch.testing.assert_close(hidden.grad, wanted_input, rtol=1e-9, atol=1e-10)
            for name, parameter in attention.named_parameters():
                if name in wanted_params:
                    torch.testing.assert_close(parameter.grad, wanted_params[name], rtol=1e-9, atol=1e-10)
                else:
                    assert parameter.grad is None
            assert report["full_sequence_square_mask"] is False
            json.dumps(report)
            with pytest.raises(ValueError, match="overlap"):
                with bounded_qsa(reference):
                    pass
    finally:
        capture.remove()
    assert len(reference.model._forward_pre_hooks) == hook_count
    assert attention.forward == original_attention
    assert attention.indexer.forward is original_indexer
    assert not hasattr(reference.model, "_bounded_qsa_active")


def test_snapshot_metadata_and_exception_cleanup():
    from qwen_exo_booster.native_mid_lora import _snapshot
    _, reference, attention = _native_fixture()
    original = attention.forward
    metadata = _snapshot({"attention_mask": (_MARKER, 1, 9)})
    hidden = torch.randn(1, 9, 24, dtype=torch.float64, requires_grad=True)
    positions = reference.model.rotary_emb(hidden, torch.arange(9).view(1, 1, -1))
    with pytest.raises(RuntimeError, match="sentinel"):
        with bounded_qsa(reference):
            attention(hidden, positions, metadata["attention_mask"])[0].sum().backward()
            raise RuntimeError("sentinel")
    assert attention.forward == original
    assert not reference.model._forward_pre_hooks


@pytest.mark.parametrize("invalid", ["padding", "dense", "cache", "positions", "weights", "dropout"])
def test_unsupported_contracts_fail_closed(invalid):
    _, reference, attention = _native_fixture()
    ids = torch.zeros(1, 9, dtype=torch.long)
    kwargs = {"input_ids": ids, "use_cache": False}
    if invalid == "padding":
        kwargs["attention_mask"] = torch.tensor([[1, 1, 1, 0, 1, 1, 1, 1, 1]])
    elif invalid == "dense":
        kwargs["attention_mask"] = torch.ones(1, 1, 9, 9, dtype=torch.bool).tril()
    elif invalid == "cache":
        kwargs["past_key_values"] = object()
    elif invalid == "positions":
        kwargs["position_ids"] = torch.arange(1, 10).view(1, -1)
    elif invalid == "weights":
        kwargs["output_attentions"] = True
    else:
        attention.attention_dropout = .1
    with pytest.raises(ValueError, match="bounded_qsa"):
        with bounded_qsa(reference):
            reference.model(**kwargs)
    assert not reference.model._forward_pre_hooks


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_low_precision_sdpa_matches_fp32_oracle(dtype):
    torch.manual_seed(733)
    q = torch.randn(1, 4, 23, 8, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 2, 23, 8, dtype=dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    index_q, block_keys = torch.randn(1, 23, 3, 8), torch.randn(1, 5, 8)
    mask = _dense_mask(index_q, block_keys, 4, 2)
    expected = _dense_attention(q.float(), k.float(), v.float(), mask, .25).to(dtype)
    weight = torch.randn_like(expected)
    wanted = torch.autograd.grad((expected * weight).sum(), (q, k, v))
    actual = _ChunkedSDPAAttention.apply(q, k, v, index_q, block_keys, 4, 2, 7, .25, {})
    got = torch.autograd.grad((actual * weight).sum(), (q, k, v))
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for left, right in zip(got, wanted):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)


def test_128k_selection_has_only_chunk_by_block_or_budget_extents():
    # This is an allocation-shape gate, not a claim of 128K model capacity.
    # All-zero features also prove stable low-index ties at the far boundary.
    length, ratio, chunk = 131072, 128, 64
    index_q = torch.zeros(1, length, 2, 4)
    block_keys = torch.zeros(1, length // ratio, 4)
    report = {}
    indices, valid = _selected_indices(index_q, block_keys, length - chunk, length,
                                        ratio, 2, report)
    assert indices.shape == (1, chunk, 2 * ratio + ratio - 1)
    assert torch.equal(indices[0, -1, :2 * ratio], torch.arange(2 * ratio))
    assert valid[0, -1].sum() == 2 * ratio
    assert report["max_temporary_mask_extent"] == [chunk, length // ratio]
    assert report["max_selected_index_extent"] == list(indices.shape)
    mask = _selected_mask(index_q, block_keys, length - chunk, length, ratio, 2, report)
    assert mask.shape == (1, 1, chunk, length)
    assert report["max_temporary_mask_extent"] == [1, chunk, length + 1]
    assert mask[0, 0, -1, :2 * ratio].all()
    assert not mask[0, 0, -1, 2 * ratio:].any()


_cuda_window = pytest.mark.skipif(
    os.environ.get("QWEN_EXO_BOUNDED_QSA_CUDA_TEST") != "1",
    reason="CUDA oracle requires an explicitly authorized GPU window",
)


def _cuda_close(actual, expected, label, record_property):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), label
    difference = actual.float() - expected.float()
    absolute = difference.abs().max().item()
    relative_l2 = (difference.norm() / expected.float().norm().clamp_min(1e-12)).item()
    record_property(f"{label}_max_abs", absolute)
    record_property(f"{label}_relative_l2", relative_l2)
    # BF16 rounding and native grouped-head reductions need nonzero tolerance;
    # require both elementwise agreement and <=1.5% aggregate relative error.
    torch.testing.assert_close(actual, expected, rtol=.03, atol=.004, msg=label)
    assert relative_l2 <= .015, (label, relative_l2)


@_cuda_window
@pytest.mark.parametrize("ratio,topk,length,chunk", [(1, 3, 97, 7), (4, 0, 97, 13),
    (4, 3, 129, 17), (8, 4, 131, 64)])
def test_cuda_bf16_qkv_against_dense_eager_and_sdpa(ratio, topk, length, chunk, record_property):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    generator = torch.Generator(device="cuda").manual_seed(1273)
    q, k, v = [torch.randn(2, heads, length, 32, device="cuda", dtype=torch.bfloat16,
                           generator=generator, requires_grad=True) for heads in (8, 2, 2)]
    index_q = torch.randn(2, length, 3, 8, device="cuda", generator=generator)
    block_keys = torch.randn(2, length // ratio, 8, device="cuda", generator=generator)
    mask = _dense_mask(index_q, block_keys, ratio, topk)
    scale = 32 ** -.5
    weight = torch.randn(q.shape, device="cuda", dtype=q.dtype, generator=generator) * .2
    eager = _dense_attention(q.float(), k.float(), v.float(), mask, scale).to(q.dtype)
    eager_grads = torch.autograd.grad((eager * weight).sum(), (q, k, v))
    sdpa = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=mask,
        dropout_p=0., is_causal=False, scale=scale)
    sdpa_grads = torch.autograd.grad((sdpa * weight).sum(), (q, k, v))
    previous = None
    for repeat in range(2):
        report = {}
        actual = _ChunkedSDPAAttention.apply(q, k, v, index_q, block_keys, ratio, topk, chunk, scale, report)
        gradients = torch.autograd.grad((actual * weight).sum(), (q, k, v))
        for oracle_name, expected, wanted in (("eager", eager, eager_grads), ("sdpa", sdpa, sdpa_grads)):
            _cuda_close(actual, expected, f"{oracle_name}_{repeat}_output", record_property)
            for name, got, want in zip(("dq", "dk", "dv"), gradients, wanted):
                _cuda_close(got, want, f"{oracle_name}_{repeat}_{name}", record_property)
        if previous is not None:
            for name, got, old in zip(("dq", "dk", "dv"), gradients, previous):
                _cuda_close(got, old, f"native_sdpa_repeat_{name}", record_property)
        previous = gradients
        assert report["max_selected_index_extent"][1] <= chunk
    torch.cuda.synchronize()


@_cuda_window
@pytest.mark.parametrize("ties", [False, True])
def test_cuda_bf16_indexer_matches_existing_training_selector(ties):
    from qwen_exo_booster.native_ple_qsa_training import install_chunked_qsa
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    native, reference, attention = _native_fixture()
    reference.model.to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(1943)
    hidden = torch.randn(2, 97, 24, device="cuda", dtype=torch.bfloat16, generator=generator)
    if ties:
        with torch.no_grad():
            attention.indexer.index_qk_proj.weight.zero_()
    position_ids = torch.arange(97, device="cuda").view(1, 1, -1).expand(3, 2, -1)
    positions = reference.model.rotary_emb(hidden, position_ids)
    mask = torch.ones(97, 97, device="cuda", dtype=torch.bool).tril().expand(2, 1, -1, -1)
    install_chunked_qsa(reference.model, native, query_chunk_size=7)
    with torch.no_grad():
        expected = attention.indexer(hidden, positions, mask)
        with bounded_qsa(reference, query_chunk_size=7) as report:
            index_q, block_keys = attention.indexer(hidden, positions, (_MARKER, 2, 97))
            for start in range(0, 97, 7):
                stop = min(start + 7, 97)
                indices, valid = _selected_indices(index_q, block_keys, start, stop,
                    attention.indexer.compress_ratio, attention.indexer.block_topk, report)
                selected = torch.zeros(2, stop - start, 98, device="cuda", dtype=torch.bool)
                selected.scatter_(-1, torch.where(valid, indices, 97), True)
                assert torch.equal(selected[..., :97], expected[:, 0, start:stop])
    torch.cuda.synchronize()


def test_native_sdpa_forward_contract_and_non_sdpa_backward(monkeypatch):
    length, chunk = 23, 7
    q = torch.randn(1, 4, length, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, length, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    index_q, block_keys = torch.randn(1, length, 3, 8), torch.randn(1, 5, 8)
    expected = _dense_mask(index_q, block_keys, 4, 2)
    native_sdpa = torch.nn.functional.scaled_dot_product_attention
    observed = []
    def capture(query, key, value, **kwargs):
        assert query.dtype == key.dtype == value.dtype == torch.float64
        assert query.shape[2] <= chunk and key.shape == value.shape == (1, 4, length, 8)
        assert kwargs["is_causal"] is False and kwargs["dropout_p"] == 0.
        assert "enable_gqa" not in kwargs
        mask = kwargs["attn_mask"]
        assert mask.dtype == torch.bool and mask.shape == (1, 1, query.shape[2], length)
        observed.append(mask.clone())
        return native_sdpa(query, key, value, **kwargs)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", capture)
    output = _ChunkedSDPAAttention.apply(q, k, v, index_q, block_keys, 4, 2, chunk, .25, {})
    output.square().sum().backward()
    chunks = math.ceil(length / chunk)
    # Backward must not round native BF16 dK/dV for each query chunk; it uses
    # mathematical FP32/FP64 recomputation rather than another native SDPA call.
    assert len(observed) == chunks
    assert torch.equal(torch.cat(observed, 2), expected)


@_cuda_window
def test_cuda_native_attention_input_and_projection_gradients(record_property):
    from qwen_exo_booster.native_ple_qsa_training import install_chunked_qsa
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    native, reference, attention = _native_fixture()
    reference.model.to(device="cuda", dtype=torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(2971)
    length = 129
    hidden = torch.randn(2, length, 24, device="cuda", dtype=torch.bfloat16,
                         generator=generator, requires_grad=True)
    positions = reference.model.rotary_emb(hidden,
        torch.arange(length, device="cuda").view(1, 1, -1).expand(3, 2, -1))
    mask = torch.ones(length, length, device="cuda", dtype=torch.bool).tril().expand(2, 1, -1, -1)
    install_chunked_qsa(reference.model, native, query_chunk_size=17)
    expected = attention(hidden, positions, mask)[0]
    weight = torch.randn(expected.shape, device="cuda", dtype=expected.dtype, generator=generator) * .2
    expected.mul(weight).sum().backward()
    wanted_input = hidden.grad.clone()
    wanted_params = {name: parameter.grad.clone() for name, parameter in attention.named_parameters()
                     if parameter.grad is not None}
    hidden.grad = None
    attention.zero_grad(set_to_none=True)
    with bounded_qsa(reference, query_chunk_size=17):
        actual = attention(hidden, positions, (_MARKER, 2, length))[0]
        actual.mul(weight).sum().backward()
    _cuda_close(actual, expected, "native_attention_output", record_property)
    _cuda_close(hidden.grad, wanted_input, "native_attention_input_gradient", record_property)
    for name, parameter in attention.named_parameters():
        if name in wanted_params:
            _cuda_close(parameter.grad, wanted_params[name], f"native_attention_{name}", record_property)
        else:
            assert parameter.grad is None
    torch.cuda.synchronize()


def test_non_sdpa_backend_and_custom_position_bias_fail_closed():
    _, reference, attention = _native_fixture()
    attention.config._attn_implementation = "eager"
    with pytest.raises(ValueError, match="native SDPA"):
        with bounded_qsa(reference):
            pass
    attention.config._attn_implementation = "sdpa"
    hidden = torch.randn(1, 9, 24, dtype=torch.float64)
    positions = reference.model.rotary_emb(hidden, torch.arange(9).view(1, 1, -1))
    with bounded_qsa(reference):
        with pytest.raises(ValueError, match="position bias"):
            attention(hidden, positions, (_MARKER, 1, 9), position_bias=torch.zeros(1))


def test_external_kv_repeat_preserves_full_causal_gradient():
    from qwen_exo_booster.native_long_context_qsa import _repeat_kv
    generator = torch.Generator().manual_seed(731)
    q = torch.randn(1, 4, 17, 8, dtype=torch.float64, generator=generator)
    k = torch.randn(1, 2, 17, 8, dtype=torch.float64, generator=generator)
    v = torch.randn(1, 2, 17, 8, dtype=torch.float64, generator=generator)
    iq = torch.randn(1, 17, 2, 4, dtype=torch.float64, generator=generator)
    bk = torch.randn(1, 4, 4, dtype=torch.float64, generator=generator)
    direction = torch.randn(q.shape, dtype=torch.float64, generator=generator)
    results = []
    for external in (False, True):
        inputs = [x.clone().requires_grad_(True) for x in (q, k, v)]
        keys, values = inputs[1:]
        if external:
            keys, values = _repeat_kv(keys, 2), _repeat_kv(values, 2)
        output = _ChunkedSDPAAttention.apply(inputs[0], keys, values, iq, bk, 4, 2, 5, 8 ** -.5, {})
        grads = torch.autograd.grad((output * direction).sum(), inputs)
        results.append((output, grads))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-12, atol=1e-12)
    for original, per_head in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(original, per_head, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("count", [0, 1, 3, 7, 12])
def test_integer_topk_preserves_stable_score_membership(count):
    from qwen_exo_booster.native_long_context_qsa import _stable_score_topk
    scores = torch.tensor([[0., -0., 1., 1., float("inf"), float("nan"),
                            float("nan"), -float("inf"), 1e-30, 1e30, 0., 1.]])
    expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :count]
    actual = _stable_score_topk(scores, count)
    assert torch.equal(actual.sort().values, expected.sort().values)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("ratio,topk,length", [(1, 0, 17), (4, 2, 29), (3, 7, 19), (4, 0, 3)])
def test_optimized_selected_tokens_are_identical(ties, ratio, topk, length):
    generator = torch.Generator().manual_seed(722)
    iq = torch.randn(2, length, 3, 8, generator=generator)
    bk = torch.randn(2, length // ratio, 8, generator=generator)
    if ties:
        iq.zero_()
    for start in range(0, length, 5):
        args = (iq, bk, start, min(start + 5, length), ratio, topk)
        baseline = _selected_indices(*args, {})
        candidate = _selected_indices(*args, {"selection_topk": True})
        assert all(torch.equal(a, b) for a, b in zip(baseline, candidate))


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("cache_bytes", [0, 1, 60, 4096])
def test_selection_cache_exact_forward_gradients_and_checkpoint_replay(checkpointed, cache_bytes):
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
    from qwen_exo_booster.native_long_context_qsa import QSASelectionCache, qsa_selection_context
    generator = torch.Generator().manual_seed(230)
    length, chunk, ratio, topk = 29, 5, 4, 3
    leaves = [torch.randn(1, h, length, 4, generator=generator, dtype=torch.float64,
                          requires_grad=True) for h in (2, 1, 1)]
    iq = torch.randn(1, length, 2, 4, generator=generator)
    bk = torch.randn(1, length // ratio, 4, generator=generator)
    upstream = torch.randn(leaves[0].shape, generator=generator, dtype=torch.float64)
    baseline = _ChunkedSDPAAttention.apply(*leaves, iq, bk, ratio, topk, chunk, .5, {})
    wanted = torch.autograd.grad((baseline * upstream).sum(), leaves)
    report = {"selection_topk": True, "selection_cache_bytes": cache_bytes}
    cache = QSASelectionCache(cache_bytes)
    def run(*args):
        return _ChunkedSDPAAttention.apply(*args, iq, bk, ratio, topk, chunk, .5, report)
    if checkpointed:
        def contexts():
            return qsa_selection_context(cache), qsa_selection_context(cache, replay=True)
        with set_checkpoint_early_stop(False):
            result = checkpoint(run, *leaves, use_reentrant=False, context_fn=contexts)
    else:
        result = run(*leaves)
    actual = torch.autograd.grad((result * upstream).sum(), leaves)
    assert torch.equal(result, baseline)
    assert all(torch.equal(a, b) for a, b in zip(actual, wanted))
    calls = math.ceil(length / chunk)
    if cache_bytes >= length * topk * 2:
        assert report["selection_score_calls"] == calls
        assert report["selection_cache_hits"] == calls * (2 if checkpointed else 1)
        assert report["selection_cache_peak_bytes"] == length * topk * 2
    elif cache_bytes == 60:
        assert report["selection_cache_peak_bytes"] == cache_bytes
        assert report["selection_cache_hits"] == 2 * (2 if checkpointed else 1)
        assert report["selection_score_calls"] == calls + (calls - 2) * (2 if checkpointed else 1)
    else:
        assert report["selection_score_calls"] == calls * (3 if checkpointed else 2)
        assert report.get("selection_cache_peak_bytes", 0) == 0
    json.dumps(report)


def test_selection_cache_invocation_and_context_isolation():
    from qwen_exo_booster.native_long_context_qsa import (
        QSASelectionCache, qsa_selection_context, _SELECTION_CONTEXT,
    )
    cache = QSASelectionCache(4096)
    iq, bk = torch.randn(1, 17, 2, 4), torch.randn(1, 4, 4)
    with pytest.raises(ValueError, match="completed forward"):
        cache.begin(iq, bk, 4, 2, 4, True)
    cache.begin(iq, bk, 4, 2, 4, False)
    with pytest.raises(ValueError, match="cross forward"):
        cache.begin(iq, bk, 4, 2, 4, False)
    with pytest.raises(RuntimeError, match="sentinel"):
        with qsa_selection_context(cache):
            assert _SELECTION_CONTEXT.get() == (cache, False)
            with pytest.raises(ValueError, match="overlap"):
                with qsa_selection_context(cache):
                    pass
            raise RuntimeError("sentinel")
    assert _SELECTION_CONTEXT.get() is None
    fresh = QSASelectionCache(4096)
    assert fresh._chunks == {} and fresh.bytes == 0


@pytest.mark.parametrize("blocks,expected_dtype", [(65536, torch.uint16), (65537, torch.int32)])
def test_selection_cache_compression_boundary(blocks, expected_dtype):
    from qwen_exo_booster.native_long_context_qsa import QSASelectionCache
    cache = QSASelectionCache(1024)
    iq = torch.empty(1, 3, 1, 1)
    bk = torch.empty(1, blocks, 1)
    cache.begin(iq, bk, 1, 2, 1, False)
    assert cache.dtype == expected_dtype
    # Boundary block IDs survive packing without sign extension/truncation.
    ids = torch.tensor([0, blocks - 1], dtype=torch.long)
    assert torch.equal(ids.to(cache.dtype).to(torch.long), ids)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_cuda_window)])
def test_exact_topk_long_scores_and_nonfinite_ties(device):
    from qwen_exo_booster.native_long_context_qsa import _stable_score_topk
    generator = torch.Generator(device=device).manual_seed(887)
    # Positive finite FP32 bit patterns include subnormals, adjacent values and
    # widely separated magnitudes; numerical score perturbations would lose ties.
    bits = torch.randint(0, 0x7f800000, (4, 32768), generator=generator,
                         device=device, dtype=torch.int32)
    scores = bits.view(torch.float32)
    scores[0].zero_()
    scores[1, ::3] = 1.
    scores[2, :1024] = float("nan")
    scores[2, 1024:2048] = float("inf")
    scores[3, :32000] = -float("inf")
    expected = scores.argsort(dim=-1, descending=True, stable=True)[..., :512]
    actual = _stable_score_topk(scores, 512)
    assert torch.equal(actual.sort().values, expected.sort().values)
