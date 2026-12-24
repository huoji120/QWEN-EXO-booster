"""Small real HC/LoRA/cache fixtures; GPU cases run only in an isolated window."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from qwen_exo_booster.native_attention_lora_serving import (
    FusedProjectionResidual,
    GdnInputResidual,
    ProjectionResidual,
    _linear_hook,
)
from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.layers.qwen4_rk_loop import _cache_view, _RKLayer, _second_stage, prepare_rk_loop
from sglang.srt.layers.utils import MultiPlatformOp
from sglang.srt.model_executor.model_runner_components.layer_setup import compute_attention_and_moe_layers
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration, Qwen4ExpLayerExtensionMixin

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _adapter(width, target):
    return ProjectionResidual(
        torch.randn(16, width) * 0.04,
        torch.randn(width, 16) * 0.04,
        1.0, target, ("fixture", "fixture-sha"),
    )


class _QuantProjection(nn.Module):
    """Postloaded INT8 storage with the actual native residual hook contract."""

    def __init__(self, width, target, adapted=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randint(-8, 9, (width, width), dtype=torch.int8), requires_grad=False)
        self.register_buffer("weight_scale", torch.tensor(0.03125))
        if adapted:
            self._qwen_exo_native_attention_residual = _adapter(width, target)
            self.register_forward_hook(_linear_hook, with_kwargs=True)

    def forward(self, input_):
        return F.linear(input_.float(), self.weight.float() * self.weight_scale).to(input_.dtype), None


class _CacheAttention(MultiPlatformOp):
    """Causal stateful arithmetic using the same bound dispatch as QSAIndexer."""

    def __init__(self, slot):
        super().__init__()
        self.layer_id = slot

    def forward_native(self, hidden, state):
        rows = []
        for row in hidden:
            old = state[self.layer_id]
            new = (old * 0.25 + row.float()).to(hidden.dtype)
            state[self.layer_id] = new
            rows.append(new)
        return torch.stack(rows) if rows else hidden.clone()

    forward_cpu = forward_native
    forward_cuda = forward_native


class _GDN(nn.Module):
    def __init__(self, width, slot):
        super().__init__()
        self.layer_id = slot
        self.in_proj_qkvz = _QuantProjection(width, "qkvz", adapted=False)
        self.in_proj_ba = _QuantProjection(width, "ba", adapted=False)
        self.out_proj = _QuantProjection(width, "out")
        self._qwen_exo_native_attention_input = GdnInputResidual(
            FusedProjectionResidual([_adapter(width, "qkvz")]),
            FusedProjectionResidual([_adapter(width, "ba")]),
        )
        self.attn = _CacheAttention(slot)
        self._fused_in_proj_weight = self.in_proj_qkvz.weight

    def forward(self, hidden, batch):
        q, _ = self.in_proj_qkvz(hidden)
        b, _ = self.in_proj_ba(hidden)
        q, b = self._qwen_exo_native_attention_input(hidden, q, b)
        core = self.attn(torch.tanh(q + b), batch.cache)
        return self.out_proj(core)[0]


def _hc(width, device="cpu", dtype=torch.bfloat16):
    config = HyperConnectionConfig(hc_count=4, hidden_size=width, hc_lowrank=4,
                                   params_dtype=dtype, hc_per_branch_norm=True)
    # Build this small fixture on CPU even when the later test uses CUDA.
    # Availability must agree with the temporary device selector: otherwise
    # the ctor queries CUDA capabilities with current_device() == "cpu".
    # All patches end before moving the fixture or executing any GPU kernel.
    with patch("torch.cuda.current_device", return_value="cpu"), patch("torch.cuda.is_available", return_value=False), patch("torch.compile", side_effect=lambda fn: fn):
        hc = GatedResidual(config)
    hc._jit_mix_ok = False
    hc._jit_combine_ok = False
    return hc.to(device=device, dtype=dtype)


class _Layer(Qwen4ExpLayerExtensionMixin, nn.Module):
    def __init__(self, slot=22, qsa=False, width=8):
        super().__init__()
        self.layer_id, self.hidden_size, self.hc_count = slot, width, 4
        self.ple = None
        self.is_qsa = qsa
        self.attn_hyper_connection = _hc(width)
        self.mlp_hyper_connection = _hc(width)
        self.mlp = nn.Module()
        self.mlp.shared_expert = _QuantProjection(width, "shared")
        self.mlp.experts = _QuantProjection(width, "routed")
        self.mlp.experts.layer_id = slot
        if qsa:
            self.qkv_proj = _QuantProjection(width, "qkv")
            self.o_proj = _QuantProjection(width, "o")
            self.attn = _CacheAttention(slot)
            self.indexer = _CacheAttention(slot)
            self._qsa_prefill_topk_bridges = []
        else:
            self.linear_attn = _GDN(width, slot)

    def forward(self, *, hidden_states, residual, forward_batch, **kwargs):
        hidden, residual = self._prepare_qwen4_exp_attn(hidden_states, residual, forward_batch, ple_batch=None)
        if self.is_qsa:
            q = self.qkv_proj(hidden)[0]
            indexed = self._index(q, forward_batch)
            hidden = self.o_proj(self.attn(indexed, forward_batch.cache))[0]
        else:
            hidden = self.linear_attn(hidden, forward_batch)
        hidden, residual = self._prepare_qwen4_exp_mlp(hidden, residual, forward_batch)
        hidden = self.mlp.shared_expert(hidden)[0] + self.mlp.experts(hidden)[0]
        return self._postprocess_qwen4_exp_layer(hidden, residual, forward_batch)

    def _index(self, hidden, batch):
        return self.indexer(hidden, batch.indexer)


class _BreakableQSA(_Layer):
    def _compute_qsa_topk_indices_eager(self, hidden, positions, batch):
        return self.indexer(hidden, batch.indexer)

    def _index(self, hidden, batch):
        from sglang.srt.models.qwen4_exp import _breakable_qsa_indexer

        bridges = self._qsa_prefill_topk_bridges
        _breakable_qsa_indexer(self, hidden, None, bridges[0] if bridges else None)
        return bridges[0]


def _batch(width=8):
    return SimpleNamespace(cache=torch.zeros(68, width, dtype=torch.bfloat16),
                           indexer=torch.zeros(68, width, dtype=torch.bfloat16))


def _reference(first, second, inputs, batch):
    anchor, _ = first(hidden_states=inputs, residual=None, forward_batch=batch)
    midpoint = torch.lerp(inputs, anchor, 0.5)
    tail, _ = second(hidden_states=midpoint, residual=None, forward_batch=batch)
    result = (0.5 * anchor.float() + 0.25 * (midpoint.float() + tail.float())).to(inputs.dtype)
    return result, anchor, midpoint, tail


@pytest.mark.parametrize("qsa", [False, True])
@pytest.mark.parametrize("rows", [1, 7])
def test_real_hc_lora_arithmetic_input_ownership_and_state(qsa, rows):
    torch.manual_seed(31)
    physical = 23 if qsa else 22
    logical = 49 if qsa else 48
    first = _Layer(physical, qsa)
    second = _second_stage(first, logical)
    inputs = torch.randn(rows, 32).bfloat16()
    original = inputs.clone()
    reference_batch = _batch()
    with torch.no_grad():
        expected, anchor, midpoint, tail = _reference(first, second, inputs, reference_batch)
        observed = []
        def retain_stage(module, args, kwargs, output):
            observed.append((kwargs["hidden_states"], kwargs["hidden_states"].clone(), output[0], output[0].clone()))
        first.register_forward_hook(retain_stage, with_kwargs=True)
        second.register_forward_hook(retain_stage, with_kwargs=True)
        batch = _batch()
        result, residual = _RKLayer(first, second)(hidden_states=inputs, residual=None, forward_batch=batch)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs, original, rtol=0, atol=0)
    torch.testing.assert_close(batch.cache, reference_batch.cache, rtol=0, atol=0)
    torch.testing.assert_close(batch.indexer, reference_batch.indexer, rtol=0, atol=0)
    assert residual is None
    assert len({inputs.data_ptr(), anchor.data_ptr(), midpoint.data_ptr(), tail.data_ptr()}) == 4
    # Each logical stage writes a different state row, including QSA dispatch.
    assert batch.cache[physical].count_nonzero() and batch.cache[logical].count_nonzero()
    assert not torch.equal(batch.cache[physical], batch.cache[logical])
    if qsa:
        assert batch.indexer[physical].count_nonzero() and batch.indexer[logical].count_nonzero()
    torch.testing.assert_close(observed[0][2], observed[0][3], rtol=0, atol=0)
    torch.testing.assert_close(observed[1][0], observed[1][1], rtol=0, atol=0)
    assert result.data_ptr() == observed[1][2].data_ptr()


@pytest.mark.parametrize("qsa", [False, True])
@pytest.mark.parametrize("steps", [2, 4, 6])
def test_full_prefix_matches_cached_continuation(qsa, steps):
    torch.manual_seed(17)
    first = _Layer(23 if qsa else 22, qsa)
    stages = [_second_stage(first, (49 if qsa else 48) + 4 * i) for i in range(steps - 1)]
    loop = _RKLayer(first, *stages)
    inputs = torch.randn(6, 32).bfloat16()
    full, chunks = _batch(), _batch()
    with torch.no_grad():
        expected, _ = loop(hidden_states=inputs, residual=None, forward_batch=full)
        actual = torch.cat([loop(hidden_states=part, residual=None, forward_batch=chunks)[0]
                            for part in inputs.split([2, 3, 1])])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(chunks.cache, full.cache, rtol=0, atol=0)
    torch.testing.assert_close(chunks.indexer, full.indexer, rtol=0, atol=0)


@pytest.mark.parametrize("qsa", [False, True])
def test_postload_all_parameter_buffer_pointers_shared_and_registries_private(qsa):
    layer = _Layer(23 if qsa else 22, qsa)
    first_state = {name: value.data_ptr() for name, value in layer.state_dict().items()}
    view = _second_stage(layer, 49 if qsa else 48)
    for method in ("named_parameters", "named_buffers"):
        originals = dict(getattr(layer, method)())
        copies = dict(getattr(view, method)())
        assert originals.keys() == copies.keys()
        for name, original in originals.items():
            assert copies[name] is original, name
            assert copies[name].data_ptr() == original.data_ptr(), name
    pairs = [(layer, view)]
    if qsa:
        pairs += [(layer.attn, view.attn), (layer.indexer, view.indexer)]
        assert view._qsa_prefill_topk_bridges is not layer._qsa_prefill_topk_bridges
    else:
        pairs += [(layer.linear_attn, view.linear_attn), (layer.linear_attn.attn, view.linear_attn.attn)]
        assert view.linear_attn._fused_in_proj_weight is layer.linear_attn._fused_in_proj_weight
    for original, copied in pairs:
        for name in ("_modules", "_parameters", "_buffers", "_forward_hooks", "_forward_pre_hooks",
                     "_backward_hooks", "_forward_hooks_with_kwargs", "_non_persistent_buffers_set"):
            assert getattr(original, name) is not getattr(copied, name), name
        copied.register_buffer("view_only", torch.ones(1), persistent=False)
        assert not hasattr(original, "view_only")
    assert view.mlp is layer.mlp
    assert view.mlp.experts.layer_id == layer.layer_id
    assert first_state == {name: value.data_ptr() for name, value in layer.state_dict().items()}


def test_bound_dispatch_and_hook_registration_receive_logical_view():
    module = _CacheAttention(23)
    module._original_forward_method = module.forward_native
    view = _cache_view(module, 49)
    seen = []
    handle = view.register_forward_hook(lambda receiver, args, result: seen.append(receiver.layer_id))
    state = torch.zeros(52, 8, dtype=torch.bfloat16)
    view(torch.ones(1, 8, dtype=torch.bfloat16), state)
    assert seen == [49]
    assert state[49].sum() == 8 and state[23].sum() == 0
    assert view._forward_method.__self__ is view
    assert view._original_forward_method.__self__ is view
    handle.remove()
    assert not module._forward_hooks


def test_bfloat16_finish_rounds_once_and_preserves_anchor_midpoint():
    # A fixed cancellation/tie fixture distinguishes the old double-BF16 lerp.
    inputs = torch.tensor([[0.9921875]], dtype=torch.bfloat16)
    anchor = torch.tensor([[1.0078125]], dtype=torch.bfloat16)
    tail = torch.tensor([[1.0078125]], dtype=torch.bfloat16)
    midpoint = torch.lerp(inputs, anchor, 0.5)
    expected = (0.5 * anchor.float() + 0.25 * (midpoint.float() + tail.float())).bfloat16()
    old = tail.clone().lerp_(midpoint, 0.5).lerp_(anchor, 0.5)
    assert not torch.equal(old, expected)
    seen = []
    def first(**kwargs):
        return anchor, None
    def second(**kwargs):
        seen.append(kwargs["hidden_states"])
        return tail.clone(), None
    actual, _ = _RKLayer(first, second)(hidden_states=inputs, residual=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(seen[0], midpoint, rtol=0, atol=0)


@pytest.mark.parametrize("steps", [2, 4, 6])
def test_empty_rank_still_executes_all_collective_stages(steps):
    calls = []
    def stage(**kwargs):
        calls.append(len(calls))
        return kwargs["hidden_states"], None
    result, residual = _RKLayer(*([stage] * steps))(hidden_states=torch.empty(0, 32), residual=None)
    assert calls == list(range(steps))
    assert result.shape == (0, 32) and residual is None


@pytest.mark.parametrize("kwargs", [{"residual": torch.zeros(1)}, {"residual": None, "next_hyper_connection": object()}])
def test_reject_deferred_hc_boundaries(kwargs):
    with pytest.raises(RuntimeError, match="HC"):
        _RKLayer(None, None)(hidden_states=torch.zeros(1, 32), **kwargs)


@pytest.mark.parametrize("stage", ["first", "second"])
def test_reject_unmaterialized_stage_output(stage):
    def materialized(**kwargs):
        return kwargs["hidden_states"].clone(), None
    def deferred(**kwargs):
        return kwargs["hidden_states"], (kwargs["hidden_states"],)
    loop = _RKLayer(deferred if stage == "first" else materialized,
                    deferred if stage == "second" else materialized)
    with pytest.raises(RuntimeError, match=f"{stage} stage"):
        loop(hidden_states=torch.zeros(2, 32), residual=None)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_strided_hc_fallback_preserves_input_and_rounding(dtype):
    torch.manual_seed(5)
    inputs = torch.randn(32, 3).to(dtype).t()
    original = inputs.clone()
    first, second = _AffineStage(0.75, 0.125), _AffineStage(-0.25, 0.375)
    expected, _, _, _ = _reference(first, second, inputs, None)
    actual, _ = _RKLayer(first, second)(hidden_states=inputs, residual=None)
    assert not actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs, original, rtol=0, atol=0)


def _model_fixture():
    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(model)
    core = nn.Module()
    core.layers = nn.ModuleList([_Layer(i, qsa=(i % 4 == 3)) for i in range(48)])
    core.start_layer, core.end_layer = 0, 48
    core.rk_loop_stages, core.rk_loop_forwards = (), None
    model.model = core
    model._qwen4_original_config = SimpleNamespace(qwen_exo_native_mid_lora={})
    model._qwen_exo_native_mid_lora = dict(first_layer=16, last_layer=31, adapter_schema="fixture")
    kinds = ["attention" if i % 4 == 3 else "linear_attention" for i in range(48)]
    return model, SimpleNamespace(layers_block_type=kinds, layer_types=kinds, num_hidden_layers=48)


@pytest.mark.parametrize("steps", [2, 4, 6])
def test_prepare_keeps_physical_weight_inventory_and_appends_logical_dispatch(steps):
    model, config = _model_fixture()
    pointers = {k: v.data_ptr() for k, v in model.state_dict().items()}
    cache = prepare_rk_loop(model, config, steps=steps)
    count = 48 + 4 * (steps - 1)
    assert config.num_hidden_layers == 48 and len(config.layer_types) == 48
    assert cache.num_hidden_layers == count
    assert pointers == {k: v.data_ptr() for k, v in model.state_dict().items()}
    layers = compute_attention_and_moe_layers(model.model)
    assert [layer.layer_id for layer in layers.attention_layers] == list(range(count))
    for logical in range(48, count):
        physical = 22 + (logical - 48) % 4
        assert model.model.layers[physical].layer_id == physical
        assert layers.moe_layers[logical] is layers.moe_layers[physical]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an authorized isolated CUDA window"))])
@pytest.mark.parametrize("steps", [4, 6])
def test_multi_stage_refinement_matches_independent_substep_reference(dtype, device, steps):
    # Cross a Triton block boundary and exercise a partial final block.
    inputs = torch.tensor([[0.9921875, -0.375, 1.25]], dtype=dtype, device=device).repeat(173, 1)
    original = inputs.clone()
    calls = []
    coefficients = [(0.75, 0.125), (-0.25, 0.375), (0.5, -0.125), (1.25, 0.25),
                    (-0.5, 0.125), (0.875, -0.25)][:steps]
    step = 1.0 / steps
    stages = []
    for index, (scale, bias) in enumerate(coefficients):
        def stage(index=index, scale=scale, bias=bias, **kwargs):
            calls.append((index, kwargs["hidden_states"].clone()))
            return (kwargs["hidden_states"].float() * scale + bias).to(dtype), None
        stages.append(stage)
    anchor = (inputs.float() * coefficients[0][0] + coefficients[0][1]).to(dtype)
    current = torch.lerp(inputs, anchor, step)
    for scale, bias in coefficients[1:-1]:
        output = (current.float() * scale + bias).to(dtype)
        current = torch.lerp(current, output, step)
    last = (current.float() * coefficients[-1][0] + coefficients[-1][1]).to(dtype)
    expected = (0.5 * anchor.float() + 0.5 * ((1.0 - step) * current.float() + step * last.float())).to(dtype)
    actual, residual = _RKLayer(*stages)(hidden_states=inputs, residual=None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(inputs, original, rtol=0, atol=0)
    assert [index for index, _ in calls] == list(range(steps)) and residual is None


@pytest.mark.parametrize("steps", [0, 1, 3, 5, 7, True])
def test_invalid_stage_count_is_transactional(steps):
    model, config = _model_fixture()
    with pytest.raises(ValueError, match="2, 4 or 6"):
        prepare_rk_loop(model, config, steps=steps)
    assert model.model.rk_loop_forwards is None


@pytest.mark.parametrize("bad", ["kind", "ple", "qsa", "lora"])
def test_invalid_window_is_transactional(bad):
    model, config = _model_fixture()
    if bad == "kind":
        config.layers_block_type[25] = "attention"
    elif bad == "ple":
        model.model.layers[25].ple = nn.Identity()
    elif bad == "qsa":
        model.model.layers[23].is_qsa = False
    else:
        model._qwen_exo_native_mid_lora = None
    with pytest.raises((ValueError, RuntimeError)):
        prepare_rk_loop(model, config)
    assert model.model.rk_loop_forwards is None and model.model.rk_loop_stages == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an authorized isolated CUDA window")
@pytest.mark.parametrize("qsa", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 4, 6])
def test_cuda_stateful_hc_lora_prefix_incremental_and_graph(qsa, depth):
    torch.manual_seed(7)
    physical, logical = (23, 49) if qsa else (22, 48)
    first = _Layer(physical, qsa).to(device="cuda")
    stages = [_second_stage(first, logical + 4 * i) for i in range(depth - 1)]
    execute = first if depth == 1 else _RKLayer(first, *stages)
    inputs = torch.randn(6, 32, device="cuda", dtype=torch.bfloat16)
    full, chunks, replay = (_batch() for _ in range(3))
    for batch in (full, chunks, replay):
        batch.cache, batch.indexer = batch.cache.cuda(), batch.indexer.cuda()
    with torch.no_grad():
        expected, _ = execute(hidden_states=inputs, residual=None, forward_batch=full)
        actual = torch.cat([execute(hidden_states=part, residual=None, forward_batch=chunks)[0]
                            for part in inputs.split([2, 3, 1])])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(chunks.cache, full.cache, rtol=0, atol=0)
        torch.testing.assert_close(chunks.indexer, full.indexer, rtol=0, atol=0)
        # Warm real native adapters, HC and RK kernels before capture.
        execute(hidden_states=inputs, residual=None, forward_batch=replay)
        replay.cache.zero_()
        replay.indexer.zero_()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, _ = execute(hidden_states=inputs, residual=None, forward_batch=replay)
        for _ in range(2):
            replay.cache.zero_()
            replay.indexer.zero_()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(replay.cache, full.cache, rtol=0, atol=0)
            torch.testing.assert_close(replay.indexer, full.indexer, rtol=0, atol=0)
        assert replay.cache[physical].count_nonzero()
        assert bool(replay.cache[logical].count_nonzero()) == (depth > 1)
        for stage in stages:
            assert replay.cache[stage.layer_id].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an authorized isolated CUDA window")
def test_cuda_breakable_qsa_midpoint_lifetime_and_fresh_replay_context():
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import set_tc_piecewise_forward_context

    torch.manual_seed(44)
    first = _BreakableQSA(23, qsa=True).cuda()
    second = _second_stage(first, 49)
    loop = _RKLayer(first, second)
    inputs = torch.randn(3, 32, dtype=torch.bfloat16, device="cuda")
    batch = _batch()
    batch.cache, batch.indexer = batch.cache.cuda(), batch.indexer.cuda()
    def context(value):
        return set_tc_piecewise_forward_context(value, [], None, [], [])
    with torch.no_grad():
        with context(batch):
            loop(hidden_states=inputs, residual=None, forward_batch=batch)
        assert first._qsa_prefill_topk_bridges[0].data_ptr() != second._qsa_prefill_topk_bridges[0].data_ptr()
        batch.cache.zero_()
        batch.indexer.zero_()
        torch.cuda.synchronize()
        graph = BreakableCUDAGraph()
        with context(batch), BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
            output, _ = loop(hidden_states=inputs, residual=None, forward_batch=batch)
        for seed in (45, 46):
            torch.manual_seed(seed)
            inputs.copy_(torch.randn_like(inputs))
            original = inputs.clone()
            expected_batch = _batch()
            expected_batch.cache, expected_batch.indexer = expected_batch.cache.cuda(), expected_batch.indexer.cuda()
            with context(expected_batch):
                expected, _ = loop(hidden_states=inputs, residual=None, forward_batch=expected_batch)
            batch.cache.zero_()
            # Eager breaks must consult the live batch, not retain capture's
            # indexer state or accidentally route logical49 back to physical23.
            batch.indexer = torch.zeros_like(batch.indexer)
            with context(batch):
                graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(batch.cache, expected_batch.cache, rtol=0, atol=0)
            torch.testing.assert_close(batch.indexer, expected_batch.indexer, rtol=0, atol=0)
            torch.testing.assert_close(inputs, original, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an authorized isolated CUDA window")
def test_cuda_breakable_gdn_dispatches_each_logical_layer():
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        BreakableCUDAGraph, BreakableCUDAGraphCapture, enable_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import set_tc_piecewise_forward_context

    class GDN(_GDN):
        def __init__(self):
            super().__init__(8, 22)
            self.attn = RadixLinearAttention(22, 1, 1, 1, 8, 8, 8)

        def forward(self, hidden, batch):
            q, _ = self.in_proj_qkvz(hidden)
            b, _ = self.in_proj_ba(hidden)
            q, b = self._qwen_exo_native_attention_input(hidden, q, b)
            core = self.attn(batch, mixed_qkv=torch.tanh(q + b), a=q[:, :1], b=b[:, :1])
            return self.out_proj(core.reshape(-1, 8))[0]

    class Backend:
        def forward(self, *, layer, forward_batch, mixed_qkv, a, b):
            # Small causal arithmetic, but the production Radix/custom-op/
            # breakable-context dispatch and logical slot selection are real.
            return _CacheAttention.forward_native(layer, mixed_qkv, forward_batch.cache).reshape(1, -1, 1, 8)

    torch.manual_seed(81)
    first = _Layer(22)
    first.linear_attn = GDN()
    first.cuda()
    second = _second_stage(first, 48)
    loop = _RKLayer(first, second)
    layers = [None] * 52
    layers[22], layers[48] = first.linear_attn.attn, second.linear_attn.attn
    inputs = torch.randn(3, 32, device="cuda", dtype=torch.bfloat16)
    batch = _batch()
    batch.cache, batch.indexer = batch.cache.cuda(), batch.indexer.cuda()
    batch.forward_mode = ForwardMode.EXTEND
    batch.num_token_non_padded_cpu = inputs.shape[0]
    batch.out_cache_loc = torch.arange(inputs.shape[0], device="cuda")
    with torch.no_grad(), forward_context(ForwardContext(Backend())), enable_breakable_cuda_graph():
        with set_tc_piecewise_forward_context(batch, layers, None, [], []):
            loop(hidden_states=inputs, residual=None, forward_batch=batch)
            batch.cache.zero_()
            torch.cuda.synchronize()
            graph = BreakableCUDAGraph()
            with BreakableCUDAGraphCapture(graph, stream=torch.cuda.Stream()):
                output, _ = loop(hidden_states=inputs, residual=None, forward_batch=batch)
            for seed in (82, 83):
                torch.manual_seed(seed)
                inputs.copy_(torch.randn_like(inputs))
                batch.cache.zero_()
                expected, _ = loop(hidden_states=inputs, residual=None, forward_batch=batch)
                expected_state = batch.cache.clone()
                batch.cache.zero_()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                torch.testing.assert_close(batch.cache, expected_state, rtol=0, atol=0)
                assert batch.cache[22].count_nonzero() and batch.cache[48].count_nonzero()


class _AffineStage:
    def __init__(self, scale, bias):
        self.scale, self.bias = scale, bias

    def __call__(self, *, hidden_states, **kwargs):
        return (hidden_states.float() * self.scale + self.bias).to(hidden_states.dtype), None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an authorized isolated CUDA window")
@pytest.mark.parametrize("rows", [1, 8, 9, 1024])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_rk_arithmetic_and_graph_replay(rows, dtype):
    torch.manual_seed(9)
    inputs = torch.randn(rows, 10240, device="cuda", dtype=dtype)
    first, second = _AffineStage(0.75, 0.125), _AffineStage(-0.25, 0.375)
    loop = _RKLayer(first, second)
    with torch.no_grad():
        # Compile the actual Triton finish before capture.
        for _ in range(2):
            loop(hidden_states=inputs, residual=None)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, _ = loop(hidden_states=inputs, residual=None)
        for seed in (21, 22):
            torch.manual_seed(seed)
            inputs.copy_(torch.randn_like(inputs))
            before = inputs.clone()
            expected, _, _, _ = _reference(first, second, inputs, None)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(inputs, before, rtol=0, atol=0)
