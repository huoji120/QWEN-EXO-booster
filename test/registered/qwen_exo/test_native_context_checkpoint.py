"""CPU contracts for opt-in attention-GEMM SAC; not full-model admission proof."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import copy

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from qwen_exo_booster.native_context_collectives import ContextLayout
from qwen_exo_booster.native_context_model import (
    SelectiveCheckpointPolicy, _SELECTIVE_CACHE_LIMIT, _SelectiveLayerCheckpoint, _SelectiveReplayTrace,
    _checkpoint_groups, _context_checkpoint_contexts, _selective_checkpoint_execution, _selective_checkpoint_plan,
)
from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation
from qwen_exo_booster.native_ple_training_backend import _checkpoint_contexts, _window_context, _WINDOW


class _CountMM(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            self.calls += 1
        return func(*args, **(kwargs or {}))


class _Layer(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.base = nn.Linear(8, 8, bias=bias, dtype=torch.bfloat16).requires_grad_(False)
        self.expert = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        self.adapter = nn.Parameter(torch.randn(8, 8) / 32)
        self.events = []

    def forward(self, hidden):
        # Sentinels stand for the unconditional collective-bearing part of a
        # layer: both sides must still execute during complete checkpoint replay.
        self.events.append(("before", torch.is_grad_enabled(), _WINDOW.get()[1]))
        result = self.base(hidden)
        result = result + (hidden.float() @ self.adapter).to(hidden.dtype)
        result = self.expert(result).sigmoid() * torch.rand_like(result)
        self.events.append(("after", torch.is_grad_enabled(), _WINDOW.get()[1]))
        return result


def _run(template, inputs, selective):
    layer = copy.deepcopy(template)
    # The fake reference is only the materialized frozen-linear installer host.
    reference = nn.Module()
    reference.layer = layer
    reference.native_checkpoint = SimpleNamespace()
    install_frozen_fp32_accumulation(reference)
    value = inputs.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([layer.adapter], lr=1e-5)
    plan = _SelectiveLayerCheckpoint([("self_attn.o_proj", layer.base)], inputs.shape[1], inputs.shape[1])
    counter = _CountMM()
    torch.manual_seed(2718)
    with plan.install() if selective else nullcontext():
        with counter, _window_context((None, "off", None)), set_checkpoint_early_stop(False):
            output = checkpoint(layer, value, use_reentrant=False, preserve_rng_state=True,
                                context_fn=plan.contexts if selective else _checkpoint_contexts)
        # Checkpoint contexts must restore the captured window, not this one.
        with counter, _window_context((None, "changed", None)):
            loss = output.float().square().sum()
            loss.backward()
    gradients = (value.grad.clone(), layer.adapter.grad.clone())
    optimizer.step()
    state = optimizer.state[layer.adapter]
    return (output.detach(), loss.detach(), gradients, layer.adapter.detach().clone(),
            {key: val.clone() for key, val in state.items()}, torch.get_rng_state(),
            layer.events, counter.calls, plan)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("length", [9, 129])
def test_sac_exact_forward_gradients_adam_rng_and_complete_replay(bias, length):
    torch.manual_seed(18)
    layer = _Layer(bias)
    inputs = torch.randn(1, length, 8, dtype=torch.bfloat16)
    baseline = _run(layer, inputs, False)
    cached = _run(layer, inputs, True)
    for index in (0, 1, 3, 5):
        assert torch.equal(baseline[index], cached[index])
    for original, actual in zip(baseline[2], cached[2]):
        assert torch.equal(original, actual)
    assert baseline[4].keys() == cached[4].keys()
    for name in baseline[4]:
        assert torch.equal(baseline[4][name], cached[4][name])
    assert baseline[6] == cached[6] == [("before", True, "off"), ("after", True, "off")] * 2
    plan = cached[8]
    assert plan.saved_bytes == plan.local_bytes == length * 8 * 4
    assert plan.replay_index == len(plan.trace) == (length + 127) // 128
    assert {row[0] for row in plan.trace} == {"self_attn.o_proj"}
    # Prove actual GEMMs disappeared, not just policy/report selection. Expert,
    # adapter and both backward GEMMs remain on the original execution path.
    assert baseline[7] - cached[7] == len(plan.trace)


@pytest.mark.parametrize('count', [1, 7, 32])
def test_nested_groups_preserve_frozen_input_gradients_adam_rng_and_reduce_boundaries(count):
    torch.manual_seed(19)
    template = nn.ModuleList(_Layer(False) for _ in range(count))
    inputs = torch.randn(1, 129, 8, dtype=torch.bfloat16)

    def run(grouped):
        layers = copy.deepcopy(template)
        optimizer = torch.optim.Adam([layer.adapter for layer in layers], lr=1e-5)
        saved = []

        def record(x):
            if x.numel():
                saved.append(x.numel() * x.element_size())
            return x

        def segment(hidden, start, end):
            for i in range(start, end):
                hidden = checkpoint(layers[i], hidden, use_reentrant=False, context_fn=_checkpoint_contexts)
            return hidden

        torch.manual_seed(2027)
        with _window_context((None, 'forward', None)), set_checkpoint_early_stop(False), \
                torch.autograd.graph.saved_tensors_hooks(record, lambda x: x):
            result = (_checkpoint_groups(inputs, segment, 0, count) if grouped
                      else segment(inputs, 0, count))
        with _window_context((None, 'outside', None)):
            result.float().square().mean().backward()
            assert _WINDOW.get()[1] == 'outside'
        optimizer.step()
        tensors = [result, torch.get_rng_state()]
        for layer in layers:
            assert all(event[1:] == (True, 'forward') for event in layer.events)
            assert layer.events[::2] == [('before', True, 'forward')] * (len(layer.events) // 2)
            assert layer.events[1::2] == [('after', True, 'forward')] * (len(layer.events) // 2)
            tensors.extend([layer.adapter.grad, layer.adapter, *optimizer.state[layer.adapter].values()])
        return tensors, sum(saved)

    ordinary, baseline = run(False)
    nested, retained = run(True)
    for actual, expected in zip(nested, ordinary, strict=True):
        assert torch.equal(actual, expected)
    if count == 32:
        assert 0 < retained <= baseline // 4


def _reference():
    reference = nn.Module()
    reference.model = nn.Module()
    reference.model.layers = nn.ModuleList([nn.Identity() for _ in range(48)])
    for index in (16, 17):
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = nn.Linear(8, 8, dtype=torch.bfloat16).requires_grad_(False)
        reference.model.layers[index] = layer
    return reference


def _policy(length=37, layers=(16, 17), cap=640):
    return SelectiveCheckpointPolicy(length, layers, ("self_attn.o_proj",), cap)


@pytest.mark.parametrize("change", [
    {"sequence_length": True}, {"sequence_length": 0}, {"layers": (15,)},
    {"layers": (48,)}, {"layers": (17, 16)}, {"layers": (16, 16)},
    {"layers": [16]}, {"projections": ("mlp.experts",)},
    {"projections": ("self_attn.indexer",)}, {"projections": ()},
    {"max_cache_bytes": True}, {"max_cache_bytes": 0},
    {"max_cache_bytes": _SELECTIVE_CACHE_LIMIT + 1},
    {"exact_length": 1},
])
def test_invalid_policies_rejected(change):
    with pytest.raises(ValueError, match="policy_invalid"):
        replace(_policy(), **change).validate()


def test_length_bounded_policy_does_not_borrow_another_ranks_spare_memory():
    from qwen_exo_booster.native_pipeline_training import _activation_policy

    assert _activation_policy(256, 4, 0) is None
    assert _activation_policy(229062, 4, 512) is None
    assert _activation_policy(65536, 4, 512) is None
    for length in (1970, 32769, 49152):
        policy = _activation_policy(length, 4, 512)
        policy.validate()
        assert len(policy.layers) * ((length + 3) // 4) * 2560 * 4 <= policy.max_cache_bytes
        assert len(policy.layers) >= 4


def test_static_budget_uses_largest_partition_and_all_layers():
    reference = _reference()
    for rank in range(4):
        layout = ContextLayout.from_total(37, rank, 4)
        plans = _selective_checkpoint_plan(reference, layout, _policy())
        assert sum(p.reserved_bytes for p in plans.values()) == 640
        assert sum(p.local_bytes for p in plans.values()) == layout.local_length * 64
        with pytest.raises(ValueError, match="static_budget_exceeded"):
            _selective_checkpoint_plan(reference, layout, _policy(cap=639))
    with pytest.raises(ValueError, match="length_mismatch"):
        _selective_checkpoint_plan(reference, ContextLayout((38,), 0), _policy())


def test_maximum_length_policy_reserves_envelope_and_allows_shorter_inputs():
    reference = _reference()
    for length in (36, 37):
        for rank in range(4):
            layout = ContextLayout.from_total(length, rank, 4)
            plans = _selective_checkpoint_plan(reference, layout, _policy())
            assert sum(plan.reserved_bytes for plan in plans.values()) == 640
            assert sum(plan.local_bytes for plan in plans.values()) == layout.local_length * 64
    # Even a small current sample cannot admit an oversized declared envelope.
    with pytest.raises(ValueError, match="static_budget_exceeded"):
        _selective_checkpoint_plan(reference, ContextLayout((9, 9, 9, 9), 0), _policy(length=41))
    with pytest.raises(ValueError, match="length_mismatch"):
        _selective_checkpoint_plan(reference, ContextLayout((9, 9, 9, 9), 0),
                                   replace(_policy(), exact_length=True))
    exact = _selective_checkpoint_plan(reference, ContextLayout((10, 9, 9, 9), 0),
                                       replace(_policy(), exact_length=True))
    assert sum(plan.reserved_bytes for plan in exact.values()) == 640


def test_unknown_or_trainable_projection_fails_closed():
    reference = _reference()
    layout = ContextLayout((37,), 0)
    with pytest.raises(ValueError, match="no_selected_projection"):
        _selective_checkpoint_plan(reference, layout, replace(_policy(), layers=(18,)))
    reference.model.layers[16].self_attn.o_proj.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="distinct_frozen_attention_linear"):
        _selective_checkpoint_plan(reference, layout, _policy(cap=4096))


def test_default_disabled_has_no_collective_or_module_side_effects(monkeypatch):
    reference = _reference()
    module = reference.model.layers[16].self_attn.o_proj
    original = module.forward
    monkeypatch.setattr(torch.distributed, "all_gather_object",
                        lambda *a, **kw: pytest.fail("disabled policy performed a collective"))
    with _selective_checkpoint_execution(reference, ContextLayout((10, 9, 9, 9), 0), None) as plans:
        assert plans == {}
        assert module.forward == original


@pytest.mark.parametrize("failure", ["policy", "budget"])
def test_rank_preflight_rejects_mismatch_before_install(monkeypatch, failure):
    reference = _reference()
    module = reference.model.layers[16].self_attn.o_proj
    original = module.forward
    monkeypatch.setattr(ContextLayout, "_check_group", lambda self: None)
    calls = []

    def gather(statuses, status, group=None):
        calls.append(status)
        statuses[:] = [status] * 4
        if failure == "policy":
            statuses[1] = (None, ("different_policy",))

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="rank_policy_mismatch|preflight_failed"):
        with _selective_checkpoint_execution(reference, ContextLayout((10, 9, 9, 9), 0),
                                             _policy(cap=639 if failure == "budget" else 640)):
            pytest.fail("invalid plan entered execution")
    assert len(calls) == 1
    assert module.forward == original


def test_wrappers_restore_on_exception():
    reference = _reference()
    module = reference.model.layers[16].self_attn.o_proj
    original = module.forward
    with pytest.raises(RuntimeError, match="body"):
        with _selective_checkpoint_execution(reference, ContextLayout((37,), 0), _policy(cap=4096)):
            assert module.forward != original
            raise RuntimeError("body")
    assert module.forward == original
    assert "forward" not in module.__dict__


def test_policy_never_saves_unscoped_gemm_or_collective():
    from torch.utils.checkpoint import CheckpointPolicy

    plan = _SelectiveLayerCheckpoint([], 9, 9)
    ctx = SimpleNamespace(is_recompute=False)
    assert plan.policy(ctx, torch.ops.aten.mm.default) == CheckpointPolicy.MUST_RECOMPUTE
    # Even inside a projection scope, unknown/custom operations cannot be saved.
    plan.active = ("self_attn.o_proj", nn.Linear(8, 8))
    assert plan.policy(ctx, object()) == CheckpointPolicy.MUST_RECOMPUTE
    assert not plan.trace


def test_cache_budget_and_replay_signature_are_fail_closed():
    module = nn.Linear(8, 8)
    plan = _SelectiveLayerCheckpoint([("self_attn.o_proj", module)], 9, 9)
    plan.active = ("self_attn.o_proj", module)
    left, right = torch.zeros(9, 8), torch.zeros(8, 8)
    plan.policy(SimpleNamespace(is_recompute=False), torch.ops.aten.mm.default, left, right)
    with pytest.raises(ValueError, match="cache_budget_exceeded"):
        plan.policy(SimpleNamespace(is_recompute=False), torch.ops.aten.mm.default, left, right)
    with pytest.raises(ValueError, match="replay_changed"):
        plan.check_replay(torch.ops.aten.mm.default, (left[:8], right))


def test_replay_coverage_does_not_require_pytorch_policy_callback():
    module = nn.Linear(8, 8)
    plan = _SelectiveLayerCheckpoint([("self_attn.o_proj", module)], 9, 9)
    plan.active = ("self_attn.o_proj", module)
    left, right = torch.zeros(9, 8), torch.zeros(8, 8)
    plan.policy(SimpleNamespace(is_recompute=False), torch.ops.aten.mm.default, left, right)
    # Pinned Torch consumes cached entries without invoking the policy on replay.
    # The observer must validate independently of either implementation version.
    with _SelectiveReplayTrace(plan):
        left.matmul(right)
    assert plan.replay_index == len(plan.trace) == 1
    with pytest.raises(ValueError, match="replay_changed"):
        with _SelectiveReplayTrace(plan):
            left.matmul(right)


def test_qsa_replay_context_composition_restores_window_and_scope_on_error():
    from qwen_exo_booster.native_long_context_qsa import QSASelectionCache, _SELECTION_CONTEXT

    cache = QSASelectionCache(4096)
    with _window_context((None, "original", None)):
        forward, replay = _context_checkpoint_contexts(selection_cache=cache)
    with _window_context((None, "caller", None)):
        with forward:
            assert _WINDOW.get()[1] == "original"
            assert _SELECTION_CONTEXT.get() == (cache, False)
        assert _WINDOW.get()[1] == "caller"
        assert _SELECTION_CONTEXT.get() is None
        with pytest.raises(RuntimeError, match="replay"):
            with replay:
                assert _WINDOW.get()[1] == "original"
                assert _SELECTION_CONTEXT.get() == (cache, True)
                raise RuntimeError("replay")
        assert _WINDOW.get()[1] == "caller"
        assert _SELECTION_CONTEXT.get() is None


def test_selective_and_qsa_contexts_compose_without_replacing_either():
    from qwen_exo_booster.native_long_context_qsa import QSASelectionCache, _SELECTION_CONTEXT

    plan = _SelectiveLayerCheckpoint([], 9, 9)
    cache = QSASelectionCache(4096)
    with _window_context((None, "original", None)):
        forward, replay = _context_checkpoint_contexts(plan, cache)
    with forward:
        assert plan.started and not plan.replaying
        assert _WINDOW.get()[1] == "original"
        assert _SELECTION_CONTEXT.get() == (cache, False)
    with replay:
        assert plan.replaying
        assert _WINDOW.get()[1] == "original"
        assert _SELECTION_CONTEXT.get() == (cache, True)
    assert _SELECTION_CONTEXT.get() is None


def test_selective_checkpoint_refuses_second_forward_in_same_execution():
    plan = _SelectiveLayerCheckpoint([], 9, 9)
    first, _ = plan.contexts()
    with first:
        pass
    second, _ = plan.contexts()
    with pytest.raises(ValueError, match="one_forward_per_execution"):
        with second:
            pass
