"""Replicated native LoRA with token-sharded HC and full-context attention.

Only the sequence is partitioned: every rank owns the original complete adapter
and frozen ordinary weights. Frozen experts retain the native streamed loader.
Gradient reduction, optimizer ownership and checkpoint publication belong to the
caller. Keep ``execution_context`` open until loss.backward() has finished.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils._python_dispatch import TorchDispatchMode

from qwen_exo_booster.native_context_collectives import ContextLayout
from qwen_exo_booster.native_long_context_qsa import (
    _MARKER, QSASelectionCache, qsa_selection_context,
)
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, SharedProjectionLoRA, _SHARED_PROJECTIONS, _targets,
    build_persistent_mid_lora, load_mid_lora_reference,
)
from qwen_exo_booster.native_mid_lora_precision import (
    _forward as _stable_head_forward, install_frozen_fp32_accumulation,
)
from qwen_exo_booster.native_ple_training_backend import (
    _checkpoint_contexts, _window_context,
)
from qwen_exo_booster.native_attention_lora_geometry import (
    ATTENTION_LORA_SCHEMA, attention_projection_shapes,
)
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, ROUTED_BLOCK_WIDTH, routed_block_count, split_routed_target,
)


_SELECTIVE_CACHE_LIMIT = 512 * 1024 * 1024
_SELECTIVE_PROJECTIONS = {
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"),
}


@dataclass(frozen=True)
class SelectiveCheckpointPolicy:
    """Opt-in, length-bounded FP32 GEMM-result retention, never whole layers.

    ``sequence_length`` is the declared maximum; ``exact_length`` optionally pins
    one length. ``projections`` contains owner-qualified names such as
    ``linear_attn.out_proj``. Every selected layer must contain a selected
    projection. The cap covers all retained GEMM tensor payloads, reserved for
    the declared maximum's largest balanced partition or this layout's largest
    partition, whichever is larger (not allocator/Python overhead).
    All ranks must enable the policy together; execution verifies equal plans.
    """

    sequence_length: int
    layers: tuple[int, ...]
    projections: tuple[str, ...]
    max_cache_bytes: int
    exact_length: bool = False

    def validate(self):
        allowed = {f"{owner}.{name}" for owner, names in _SELECTIVE_PROJECTIONS.items()
                   for name in names}
        if (type(self.sequence_length) is not int or self.sequence_length < 9
                or type(self.exact_length) is not bool
                or not isinstance(self.layers, tuple) or not self.layers
                or any(type(i) is not int or not 16 <= i < 48 for i in self.layers)
                or tuple(sorted(set(self.layers))) != self.layers
                or not isinstance(self.projections, tuple) or not self.projections
                or any(not isinstance(name, str) or name not in allowed for name in self.projections)
                or len(set(self.projections)) != len(self.projections)
                or type(self.max_cache_bytes) is not int
                or not 0 < self.max_cache_bytes <= _SELECTIVE_CACHE_LIMIT):
            raise ValueError("context_selective_checkpoint_policy_invalid")

    def to_dict(self):
        self.validate()
        return asdict(self)


class _SelectiveReplayTrace(TorchDispatchMode):
    """Observe above SAC: newer Torch consumes its cache without policy calls."""

    def __init__(self, plan):
        super().__init__()
        self.plan = plan

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        self.plan.check_replay(op, args)
        return op(*args, **(kwargs or {}))


class _SelectiveLayerCheckpoint:
    """SAC only within frozen, materialized attention base linears.

    Streamed experts, their decoded weights and routed activations are excluded.
    QSA/GDN custom autograd and every collective still execute in full on replay.
    No tensor arguments or transient decoded weights are retained by this object.
    """

    def __init__(self, projections, local_length, max_length):
        self.projections = projections
        self.local_length = local_length
        self.local_bytes = sum(local_length * m.out_features * 4 for _, m in projections)
        self.reserved_bytes = sum(max_length * m.out_features * 4 for _, m in projections)
        self.active = None
        self.trace = []
        self.saved_bytes = 0
        self.replay_index = 0
        self.invocations = []
        self.replaying = False
        self.started = False
        self.projection_contexts = {}

    def _gemm_signature(self, op, args):
        if self.active is None or op not in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            return None
        name, module = self.active
        left, right = args[:2] if op == torch.ops.aten.mm.default else args[1:3]
        if (left.ndim != 2 or right.ndim != 2 or left.dtype != torch.float32
                or right.dtype != torch.float32 or not 0 < left.shape[0] <= 128
                or left.shape[1] != module.in_features
                or tuple(right.shape) != (module.in_features, module.out_features)):
            raise ValueError("context_selective_checkpoint_unexpected_gemm")
        return (name, str(op), tuple(left.shape), tuple(right.shape))

    def check_replay(self, op, args):
        signature = self._gemm_signature(op, args)
        if signature is not None:
            if (self.replay_index >= len(self.trace)
                    or self.trace[self.replay_index] != signature):
                raise ValueError("context_selective_checkpoint_replay_changed")
            self.replay_index += 1

    def policy(self, ctx, op, *args, **kwargs):
        from torch.utils.checkpoint import CheckpointPolicy

        # Never retain casts, random operations or custom ops even within the
        # frozen projection. Outside these scopes SAC is not installed at all.
        signature = self._gemm_signature(op, args)
        if signature is None:
            return CheckpointPolicy.MUST_RECOMPUTE
        if not ctx.is_recompute:
            size = signature[2][0] * signature[3][1] * 4
            if self.saved_bytes + size > self.local_bytes:
                raise ValueError("context_selective_checkpoint_cache_budget_exceeded")
            self.saved_bytes += size
            self.trace.append(signature)
        # Replay coverage must NOT depend on this callback: pinned Torch may
        # choose saved/recompute entries without invoking policy_fn a second time.
        return CheckpointPolicy.MUST_SAVE

    @contextmanager
    def install(self):
        originals = []
        try:
            for name, module in self.projections:
                original = module.forward
                originals.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))

                def forward(current, inputs, original=original, name=name):
                    if (self.active is not None or inputs.shape != (1, self.local_length, current.in_features)
                            or inputs.dtype not in (torch.bfloat16, torch.float32)):
                        raise ValueError("context_selective_checkpoint_projection_input_changed")
                    self.invocations.append(name)
                    self.active = (name, current)
                    try:
                        selective = self.projection_contexts[name][int(self.replaying)]
                        with selective, _SelectiveReplayTrace(self) if self.replaying else nullcontext():
                            return original(inputs)
                    finally:
                        self.active = None

                module.forward = MethodType(forward, module)
            yield
        finally:
            for module, owned, original in reversed(originals):
                if owned:
                    module.forward = original
                else:
                    del module.forward

    @contextmanager
    def _phase(self, window, replay):
        if not replay:
            if self.started:
                raise ValueError("context_selective_checkpoint_requires_one_forward_per_execution")
            self.started = True
        elif self.replaying:
            raise ValueError("context_selective_checkpoint_requires_one_backward")
        self.replaying = replay
        self.invocations = []
        with window:
            yield
        if (sorted(self.invocations) != sorted(name for name, _ in self.projections)
                or self.saved_bytes != self.local_bytes
                or (replay and self.replay_index != len(self.trace))):
            raise ValueError(
                "context_selective_checkpoint_incomplete_projection_or_replay: "
                f"replay={replay} invocations={self.invocations} "
                f"expected={[name for name, _ in self.projections]} "
                f"saved_bytes={self.saved_bytes}/{self.local_bytes} "
                f"replayed_ops={self.replay_index}/{len(self.trace)}")

    def contexts(self):
        from torch.utils.checkpoint import create_selective_checkpoint_contexts

        if self.projection_contexts:
            raise ValueError("context_selective_checkpoint_requires_one_forward_per_execution")
        self.projection_contexts = {
            name: create_selective_checkpoint_contexts(self.policy, allow_cache_entry_mutation=False)
            for name, _ in self.projections
        }
        forward_window, replay_window = _checkpoint_contexts()
        return self._phase(forward_window, False), self._phase(replay_window, True)


def _selective_checkpoint_plan(reference, layout, policy):
    policy.validate()
    if (layout.total_length > policy.sequence_length
            or (policy.exact_length and layout.total_length != policy.sequence_length)):
        raise ValueError("context_selective_checkpoint_length_mismatch")
    max_partition = max(max(layout.lengths),
                        (policy.sequence_length + layout.world_size - 1) // layout.world_size)
    plans = {}
    seen = set()
    used = set()
    for index in policy.layers:
        layer = reference.model.layers[index]
        projections = []
        for name in policy.projections:
            owner, projection = name.split(".")
            container = getattr(layer, owner, None)
            if container is None:
                continue
            module = getattr(container, projection, None)
            if isinstance(module, SharedProjectionLoRA):
                module = module.base
            if (type(module) is not nn.Linear or module.weight.requires_grad
                    or (module.bias is not None and module.bias.requires_grad)
                    or id(module) in seen):
                raise ValueError("context_selective_checkpoint_requires_distinct_frozen_attention_linear")
            seen.add(id(module))
            used.add(name)
            projections.append((name, module))
        if not projections:
            raise ValueError("context_selective_checkpoint_layer_has_no_selected_projection")
        plans[index] = _SelectiveLayerCheckpoint(projections, layout.local_length, max_partition)
    if used != set(policy.projections):
        raise ValueError("context_selective_checkpoint_unused_projection")
    if sum(plan.reserved_bytes for plan in plans.values()) > policy.max_cache_bytes:
        raise ValueError("context_selective_checkpoint_static_budget_exceeded")
    return plans


@contextmanager
def _selective_checkpoint_execution(reference, layout, policy):
    if policy is None:
        yield {}
        return
    # Each enabled rank enters the same preflight collective even on a local
    # geometry/budget error. Never fall back on one rank or consult free_memory.
    plans = {}
    try:
        plans = _selective_checkpoint_plan(reference, layout, policy)
        descriptor = (policy.to_dict(), layout.lengths,
                      tuple((index, plan.reserved_bytes,
                             tuple((name, m.in_features, m.out_features, str(m.weight.dtype))
                                   for name, m in plan.projections)) for index, plan in plans.items()))
        status = (None, descriptor)
    except (ValueError, IndexError, AttributeError) as error:
        status = (str(error), None)
    if layout.world_size > 1:
        import torch.distributed as dist

        layout._check_group()
        statuses = [None] * layout.world_size
        dist.all_gather_object(statuses, status, group=layout.group)
    else:
        statuses = [status]
    if any(value[0] is not None for value in statuses):
        raise ValueError(f"context_selective_checkpoint_preflight_failed: {statuses}")
    if any(value != statuses[0] for value in statuses[1:]):
        raise ValueError("context_selective_checkpoint_rank_policy_mismatch")
    with ExitStack() as stack:
        for plan in plans.values():
            stack.enter_context(plan.install())
        yield plans


def _context_checkpoint_contexts(plan=None, selection_cache=None):
    contexts = _checkpoint_contexts() if plan is None else plan.contexts()
    if selection_cache is None:
        return contexts

    @contextmanager
    def composed(original, replay):
        with original, qsa_selection_context(selection_cache, replay=replay):
            yield

    return composed(contexts[0], False), composed(contexts[1], True)


def _checkpoint_groups(hidden, run_layers, start, stop):
    """Keep only group inputs across forward, then rebuild inner checkpoints.

    During reverse traversal each completed group releases a boundary. Spend
    that slot on one more layer in the preceding group. For 32 layers, widths
    8,7,6,5,4,2 bound the distinct live input boundaries to eight per rank.
    The inner single-layer checkpoints still bound activation replay workspace.
    """
    width = 1
    while width * (width + 1) // 2 < stop - start:
        width += 1
    with set_checkpoint_early_stop(False):
        while start < stop:
            end = min(start + width, stop)
            if end == start + 1:
                return run_layers(hidden, start, end)
            hidden = checkpoint(run_layers, hidden, start, end, use_reentrant=False,
                                preserve_rng_state=True, context_fn=_checkpoint_contexts)
            start = end
            width -= 1
    return hidden


class _IndexedContextCE(torch.autograd.Function):
    """Local indexed CE sum divided by the full sequence's supervised count.

    Unlike causal CE on a local slice, the final local position can predict the
    first token of the next rank. No hidden/token padding is needed. Even an
    empty target set retains this autograd node and returns a dense zero hidden
    gradient, so the attention collective graph is traversed on every rank.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, global_count, chunk_size, stable):
        if (hidden.ndim != 3 or targets.shape != hidden.shape[:2]
                or targets.dtype != torch.int64 or weight.requires_grad):
            raise ValueError("context_ce_shape_or_frozen_head_invalid")
        flat = hidden.reshape(-1, hidden.shape[-1])
        source = (targets.reshape(-1) != -100).nonzero().flatten()
        target = targets.reshape(-1)[source]
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, source.numel(), chunk_size):
            selected = flat[source[start:start + chunk_size]]
            logits = (_stable_head_forward(selected, weight) if stable
                      else F.linear(selected, weight)).float()
            total += F.cross_entropy(logits, target[start:start + chunk_size], reduction="sum")
        ctx.save_for_backward(hidden, weight, source, target)
        ctx.global_count = global_count
        ctx.chunk_size = chunk_size
        ctx.stable = stable
        return total / global_count

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, source, target = ctx.saved_tensors
        flat = hidden.reshape(-1, hidden.shape[-1])
        gradient = torch.zeros_like(flat)
        for start in range(0, source.numel(), ctx.chunk_size):
            selected = source[start:start + ctx.chunk_size]
            logits = (_stable_head_forward(flat[selected], weight) if ctx.stable
                      else F.linear(flat[selected], weight)).float()
            derivative = logits.softmax(-1)
            derivative[torch.arange(selected.numel(), device=hidden.device),
                       target[start:start + ctx.chunk_size]] -= 1
            derivative *= grad_output.float() / ctx.global_count
            # Match the existing frozen-head CE's BF16 cast boundary exactly.
            derivative = derivative.to(hidden.dtype)
            gradient[selected] = (derivative.float().matmul(weight.float()).to(hidden.dtype)
                                  if ctx.stable else derivative.matmul(weight))
        return gradient.reshape_as(hidden), None, None, None, None, None


@contextmanager
def _ple_halo_context(reference, layout):
    """Replace only native PLE's short-conv input boundary, not its weights.

    Native PLE normalizes gated values before its kernel4/dilation3 depthwise
    convolution. Exchange those nine preceding activations differentiably;
    only global sequence origin receives zero padding. The native convolution
    and SiLU remain unchanged, and no full HC tensor is gathered.
    """
    restored = []
    missing = object()
    try:
        for layer in reference.model.layers:
            ple = layer.ple
            if ple is None:
                continue
            conv = ple.conv1d
            width = reference.config.hidden_size * reference.config.hc_count
            if (ple.short_conv_state_len != 9 or not isinstance(conv, nn.Conv1d)
                    or conv.kernel_size != (4,) or conv.dilation != (3,)
                    or conv.padding != (0,) or conv.stride != (1,)
                    or conv.groups != width or conv.in_channels != width
                    or conv.out_channels != width or conv.bias is not None
                    or not callable(getattr(ple, "_short_conv", None))):
                raise ValueError("context_ple_native_dilated_convolution_contract_changed")
            previous = ple.__dict__.get("_short_conv", missing)
            restored.append((ple, previous))

            def short_conv(module, hidden_states, past_key_values):
                if (past_key_values is not None or hidden_states.ndim != 3
                        or hidden_states.shape[1:] != (layout.local_length, width)):
                    raise ValueError("context_ple_requires_uncached_local_hc")
                extended = layout.halo(hidden_states, width=9)
                return F.silu(module.conv1d(extended.transpose(1, 2))).transpose(1, 2)

            ple._short_conv = MethodType(short_conv, ple)
        yield
    finally:
        for ple, previous in reversed(restored):
            if previous is missing:
                del ple._short_conv
            else:
                ple._short_conv = previous


def _context_adapter_shapes(config, text):
    """Canonical v6/v7 coverage for explicit four-layer-block recovery ranges."""
    config.validate(48)
    if (config.first_layer != 16 or config.last_layer not in (31, 35, 39, 43, 47)
            or config.rank != 32 or config.alpha != 16.0
            or config.target_modules != _SHARED_PROJECTIONS
            or config.routed_rank not in (4, 8, 16) or config.attention_rank != 16):
        raise ValueError("context_requires_complete_layers16_to_31_35_39_43_47_v6_v7_adapter")
    if (text.get("num_hidden_layers"), text.get("hidden_size"), text.get("hc_count"),
            text.get("num_experts")) != (48, 2560, 4, 512):
        raise ValueError("context_requires_48_layer_2560_hidden_hc4_512_expert_model")
    for key in ("shared_expert_intermediate_size", "moe_intermediate_size"):
        if type(text.get(key)) is not int or text[key] <= 0:
            raise ValueError(f"context_adapter_geometry_invalid: {key}")
    attention = attention_projection_shapes(config, text)
    shapes = OrderedDict()
    for target in _targets(config, text["num_experts"], text["layer_types"]):
        if target in attention:
            outputs, inputs = attention[target]
            rank = config.attention_rank
        else:
            routed_target = split_routed_target(target)
            routed = routed_target is not None
            physical_target = routed_target[0] if routed else target
            width = text["moe_intermediate_size" if routed else "shared_expert_intermediate_size"]
            inputs, outputs = ((width, text["hidden_size"]) if physical_target.endswith(".down_proj")
                               else (text["hidden_size"], width))
            rank = ROUTED_BLOCK_WIDTH if routed else config.rank
        shapes[target + ".lora_A"] = (rank, inputs)
        shapes[target + ".lora_B"] = (outputs, rank)
    layer_count = config.last_layer - config.first_layer + 1
    expected_count = 2 * (layer_count * len(config.target_modules)
                          * (1 + text["num_experts"] * routed_block_count(config.routed_rank))
                          + len(attention))
    if len(shapes) != expected_count or len(attention) != (layer_count // 4) * 19:
        raise ValueError("context_adapter_canonical_shape_count_mismatch")
    return shapes



class NativeContextModel(nn.Module):
    """Full frozen model and full v6/v7 adapter, executing local token partitions."""

    def __init__(self, reference, suffix, layout, *, dtype, query_chunk_size,
                 offload_checkpoints, fp32_linear_accumulation,
                 selective_checkpoint_policy=None, training_qsa_topk=False,
                 training_qsa_cache_bytes=0):
        super().__init__()
        self.reference = reference
        # The suffix borrows exactly these modules; avoid a duplicate module tree.
        object.__setattr__(self, "suffix", suffix)
        self.layout = layout
        self.model_config = reference.config
        self.adapter_config = suffix.config
        self.adapter_metadata = suffix._adapter_metadata()
        self.query_chunk_size = query_chunk_size
        self.offload_checkpoints = offload_checkpoints
        self.long_recompute_above = 0
        self.fp32_linear_accumulation = fp32_linear_accumulation
        if selective_checkpoint_policy is not None:
            if (not isinstance(selective_checkpoint_policy, SelectiveCheckpointPolicy)
                    or dtype != torch.bfloat16 or not fp32_linear_accumulation):
                raise ValueError("context_selective_checkpoint_requires_bf16_fp32_linear_policy")
            selective_checkpoint_policy.validate()
        self.selective_checkpoint_policy = selective_checkpoint_policy
        self._execution_selective_policy = None
        self._selective_checkpoints = {}
        if (type(training_qsa_topk) is not bool or type(training_qsa_cache_bytes) is not int
                or not 0 <= training_qsa_cache_bytes <= _SELECTIVE_CACHE_LIMIT):
            raise ValueError("context_training_qsa_policy_invalid")
        self.training_qsa_topk = training_qsa_topk
        self.training_qsa_cache_bytes = training_qsa_cache_bytes
        self._execution_qsa_policy = None
        self.dtype = dtype
        self.hc_width = reference.config.hidden_size * reference.config.hc_count
        self._adapter_tensors = OrderedDict(suffix._adapter_tensors())
        self._closed = False
        self._executing = False
        self._execution_ids = None
        self._execution_layout = None
        self.qsa_report = None
        expected = _context_adapter_shapes(self.adapter_config, reference.config.to_dict())
        if (list(self._adapter_tensors) != list(expected)
                or len({id(value) for value in self._adapter_tensors.values()}) != len(expected)
                or any(value.dtype != torch.float32 or tuple(value.shape) != expected[name]
                       for name, value in self._adapter_tensors.items())
                or {id(value) for value in self.parameters() if value.requires_grad}
                != {id(value) for value in self._adapter_tensors.values()}):
            raise ValueError("context_requires_exact_complete_fp32_v6_trainable_adapter")
        self.eval()

    def named_adapter_tensors(self):
        """Original full adapter order, including leaves unused on this rank."""
        return OrderedDict(self._adapter_tensors)

    def begin_step(self):
        if self._closed or self._executing:
            raise ValueError("context_begin_step_requires_idle_model")
        self.suffix.begin_adapter_step()

    def active_parameter_names(self):
        """Local route evidence; the caller must union it across all ranks."""
        return self.suffix.active_parameter_names()

    def optional_parameter_names(self):
        return self.suffix.optional_parameter_names()

    def _validate_ids(self, full_input_ids, layout):
        if (not isinstance(layout, ContextLayout) or layout.world_size not in (1, 4)
                or min(layout.lengths) < 9):
            raise ValueError("context_requires_cp4_or_serial_layout_with_nine_token_halos")
        if (full_input_ids.dtype != torch.int64 or full_input_ids.ndim != 2
                or full_input_ids.shape != (1, layout.total_length)
                or not full_input_ids.is_contiguous()
                or full_input_ids.device != self.reference.model.embed_tokens.weight.device):
            raise ValueError("context_requires_contiguous_full_sequence_ids_on_model_device")
        if bool(((full_input_ids < 0) | (full_input_ids >= self.model_config.vocab_size)).any()):
            raise ValueError("context_input_id_outside_vocabulary")

    @contextmanager
    def execution_context(self, full_input_ids):
        """Enclose forward, loss and all backward/checkpoint collective calls.

        Assign a new immutable ``layout`` between executions for a different
        sequence length. Neither the IDs nor the layout may change in-flight.
        """
        from qwen_exo_booster.native_context_attention import context_parallel_attention

        if self._closed or self._executing:
            raise ValueError("context_model_closed_or_execution_overlapping")
        layout = self.layout
        self._validate_ids(full_input_ids, layout)
        if self.selective_checkpoint_policy is not None and not torch.is_grad_enabled():
            raise ValueError("context_selective_checkpoint_requires_grad_enabled_execution")
        self._execution_selective_policy = self.selective_checkpoint_policy
        self._execution_qsa_policy = (self.training_qsa_topk, self.training_qsa_cache_bytes)
        attention_options = {}
        if self.training_qsa_topk:
            attention_options["training_qsa_topk"] = True
        if self.training_qsa_cache_bytes:
            attention_options["training_qsa_cache_bytes"] = self.training_qsa_cache_bytes
        self._executing = True
        self._execution_ids = full_input_ids
        self._execution_ids_version = full_input_ids._version
        self._execution_layout = layout
        history = (None if layout.offset == 0
                   else full_input_ids[:, layout.offset - 2:layout.offset])
        try:
            with _selective_checkpoint_execution(self.reference, layout, self._execution_selective_policy) as plans:
                self._selective_checkpoints = plans
                with _window_context((history, "off", None)), _ple_halo_context(self.reference, layout), \
                        context_parallel_attention(self.reference, layout, full_input_ids,
                                                   query_chunk_size=self.query_chunk_size,
                                                   **attention_options) as report:
                    self.qsa_report = report
                    if self.training_qsa_cache_bytes:
                        qsa_layers = sum(hasattr(layer, "self_attn")
                                         for layer in self.reference.model.layers[16:])
                        report["checkpoint_selection_cache_per_layer_bytes"] = self.training_qsa_cache_bytes
                        report["checkpoint_selection_cache_total_bound_bytes"] = qsa_layers * self.training_qsa_cache_bytes
                    if plans:
                        report["selective_checkpoint"] = {
                            "policy": self._execution_selective_policy.to_dict(),
                            "reserved_tensor_bytes": sum(p.reserved_bytes for p in plans.values()),
                            "local_tensor_bytes": sum(p.local_bytes for p in plans.values()),
                            "whole_layers_saved": False, "collectives_recomputed": True,
                        }
                    yield report
        finally:
            self._executing = False
            self._execution_ids = None
            self._execution_layout = None
            self._execution_selective_policy = None
            self._selective_checkpoints = {}
            self._execution_qsa_policy = None

    def _check_execution(self):
        if self._closed or not self._executing:
            raise ValueError("context_execution_context_required_through_backward")
        if (self.layout is not self._execution_layout
                or self.selective_checkpoint_policy is not self._execution_selective_policy
                or (self.training_qsa_topk, self.training_qsa_cache_bytes) != self._execution_qsa_policy
                or self._execution_ids._version != self._execution_ids_version):
            raise ValueError("context_layout_or_input_ids_changed_during_execution")

    def forward(self, full_input_ids):
        """Return final local HC, before the native final HC mixer/head."""
        self._check_execution()
        if full_input_ids is not self._execution_ids:
            raise ValueError("context_forward_requires_execution_context_input_ids")
        layout = self._execution_layout
        local_ids = full_input_ids[:, layout.offset:layout.offset + layout.local_length]
        with torch.no_grad():
            embeddings = self.reference.model.embed_tokens(local_ids)
            hidden = embeddings.repeat(1, 1, self.model_config.hc_count)
            del embeddings
            positions = torch.arange(layout.total_length, device=hidden.device).view(1, 1, -1).expand(3, 1, -1)
            # Native rotary reads x's dtype/device, not its token extent. Never
            # allocate a dummy full-sequence HC/embedding just to create RoPE.
            rotary = self.reference.model.rotary_emb(hidden[..., :self.model_config.hidden_size], positions)
        kwargs = {"position_embeddings": rotary,
                  "attention_mask": (_MARKER, 1, layout.total_length),
                  "conv_mask": None, "past_key_values": None, "ple_input_ids": local_ids}
        with torch.no_grad():
            for layer in self.reference.model.layers[:16]:
                hidden = layer(hidden, **kwargs)
        stop = len(self.reference.model.layers)
        grouped = (torch.is_grad_enabled() and self.long_recompute_above > 0
                   and layout.total_length > self.long_recompute_above)
        if grouped:
            if self.offload_checkpoints or self._selective_checkpoints:
                raise ValueError("nested checkpoints require device-local, non-selective layer replay")
            self.qsa_report["nested_checkpoint"] = True

            def run_layers(value, start, end):
                return self._run_layers(value, start, end, kwargs)

            hidden = _checkpoint_groups(hidden, run_layers, 16, stop)
        else:
            hidden = self._run_layers(hidden, 16, stop, kwargs)
        if hidden.shape != (1, layout.local_length, self.hc_width) or hidden.dtype != self.dtype:
            raise ValueError("context_native_output_not_complete_local_hc")
        return hidden

    def _run_layers(self, hidden, start, stop, kwargs):
        for index in range(start, stop):
            layer = self.reference.model.layers[index]
            def run_layer(value, layer=layer):
                self._check_execution()
                return layer(value, **kwargs)

            if torch.is_grad_enabled():
                storage = (torch.autograd.graph.save_on_cpu(pin_memory=False)
                           if self.offload_checkpoints else nullcontext())
                # Data-dependent expert routes can otherwise stop recomputation
                # at different operators on different ranks and deadlock A2A.
                plan = self._selective_checkpoints.get(index)
                selection_cache = (QSASelectionCache(self.training_qsa_cache_bytes)
                                   if self.training_qsa_cache_bytes and hasattr(layer, "self_attn") else None)

                def contexts(plan=plan, selection_cache=selection_cache):
                    return _context_checkpoint_contexts(plan, selection_cache)

                with storage, set_checkpoint_early_stop(False):
                    hidden = checkpoint(run_layer, hidden, use_reentrant=False,
                                        preserve_rng_state=True,
                                        context_fn=contexts if plan is not None or selection_cache is not None
                                        else _checkpoint_contexts)
            else:
                hidden = run_layer(hidden)
        return hidden

    def loss(self, local_hidden, full_labels, chunk_size=128):
        """Return local CE sum/global valid count; caller SUMs, never averages.

        Local source position i predicts global label i+1, including the local
        right boundary. Only the final position of the entire sequence has no
        target. Ranks with zero targets must still call backward on this loss.
        """
        self._check_execution()
        layout = self._execution_layout
        if (local_hidden.shape != (1, layout.local_length, self.hc_width)
                or local_hidden.dtype != self.dtype
                or local_hidden.device != self._execution_ids.device
                or full_labels.shape != self._execution_ids.shape
                or full_labels.dtype != torch.int64 or full_labels.device != local_hidden.device
                or type(chunk_size) is not int or chunk_size < 1):
            raise ValueError("context_loss_labels_hidden_or_chunk_invalid")
        if bool(((full_labels != -100) & (full_labels != self._execution_ids)).any()):
            raise ValueError("context_labels_must_be_full_input_tokens_or_ignored")
        global_count = int((full_labels[:, 1:] != -100).sum().item())
        if global_count == 0:
            raise ValueError("context_loss_requires_a_global_supervised_target")
        targets = full_labels.new_full((1, layout.local_length), -100)
        stop = min(layout.offset + layout.local_length, layout.total_length - 1)
        targets[:, :stop - layout.offset] = full_labels[:, layout.offset + 1:stop + 1]
        hidden = self.reference.model.hyper_connection_mixer(local_hidden)
        return _IndexedContextCE.apply(hidden, self.reference.lm_head.weight, targets,
                                       global_count, chunk_size, self.fp32_linear_accumulation)

    def close(self):
        if self._executing:
            raise ValueError("context_cannot_close_during_execution")
        if not self._closed:
            self.suffix.close()
            self.reference.close()
            self._closed = True


def load_context_model(profile, adapter_path, layout, device="cuda:0", *, cfg=None,
                       dtype=torch.bfloat16, query_chunk_size=128,
                       offload_checkpoints=False, fp32_linear_accumulation=True,
                       selective_checkpoint_policy=None, training_qsa_topk=False,
                       training_qsa_cache_bytes=0):
    """Load full original weights/adapters; never load or change optimizer state.

    ``cfg`` may assert the exact saved MidLoraConfig, not rewrite it. Execution
    checkpoints each suffix layer independently, optionally inside larger groups.
    Memory policy is separate from adapter metadata and source/profile identity.
    ``selective_checkpoint_policy`` optionally retains bounded frozen attention
    GEMM outputs while preserving complete layer replay, RNG and collective order.
    QSA selection retention is independently opt-in and bounded per suffix QSA
    layer; the report exposes the aggregate bound across those checkpoints.
    """
    from safetensors import safe_open

    if (not isinstance(layout, ContextLayout) or layout.world_size not in (1, 4)
            or min(layout.lengths) < 9 or dtype not in (torch.bfloat16, torch.float32)
            or type(query_chunk_size) is not int or query_chunk_size < 1
            or type(offload_checkpoints) is not bool or type(fp32_linear_accumulation) is not bool):
        raise ValueError("context_model_execution_options_invalid")
    if (type(training_qsa_topk) is not bool or type(training_qsa_cache_bytes) is not int
            or not 0 <= training_qsa_cache_bytes <= _SELECTIVE_CACHE_LIMIT):
        raise ValueError("context_training_qsa_policy_invalid")
    if selective_checkpoint_policy is not None:
        if (not isinstance(selective_checkpoint_policy, SelectiveCheckpointPolicy)
                or dtype != torch.bfloat16 or not fp32_linear_accumulation):
            raise ValueError("context_selective_checkpoint_requires_bf16_fp32_linear_policy")
        selective_checkpoint_policy.validate()
    text = json.loads((Path(profile) / "config.json").read_text(encoding="utf-8"))["text_config"]
    with safe_open(str(adapter_path), framework="pt", device="cpu") as source:
        metadata = json.loads((source.metadata() or {}).get("native_mid_lora", "null"))
        if not isinstance(metadata, dict) or not isinstance(metadata.get("config"), dict):
            raise ValueError("context_adapter_metadata_missing")
        values = dict(metadata["config"])
        if "target_modules" in values:
            values["target_modules"] = tuple(values["target_modules"])
        config = MidLoraConfig(**values)
        expected = _context_adapter_shapes(config, text)
        targets = [name.removesuffix(".lora_A") for name in expected if name.endswith(".lora_A")]
        expected_schema = ROUTED_BLOCK_SCHEMA if config.routed_rank > 4 else ATTENTION_LORA_SCHEMA
        if (metadata.get("schema") != expected_schema
                or metadata.get("targets") != targets
                or metadata.get("shapes") != {name: list(shape) for name, shape in expected.items()}
                or metadata.get("adapter_dtype") != "torch.float32"
                or set(source.keys()) != set(expected)):
            raise ValueError("context_adapter_canonical_tensor_contract_mismatch")
        for name, shape in expected.items():
            tensor = source.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"context_adapter_tensor_header_invalid: {name}")
        if cfg is not None and (not isinstance(cfg, MidLoraConfig) or cfg != config):
            raise ValueError("context_cfg_must_equal_original_adapter_config")
    reference = None
    suffix = None
    try:
        reference = load_mid_lora_reference(Path(profile).resolve(), device=device, dtype=dtype)
        if (reference.config.num_hidden_layers, reference.config.hidden_size,
                reference.config.hc_count) != (48, 2560, 4):
            raise ValueError("context_requires_48_layer_2560_hidden_hc4_native_model")
        reference.config._attn_implementation = "sdpa"
        if fp32_linear_accumulation:
            install_frozen_fp32_accumulation(reference)
        suffix = build_persistent_mid_lora(reference, config)
        # The existing strict loader checks full metadata, identity, every name,
        # FP32 shape and finiteness before copying any original adapter tensor.
        suffix.load_adapter(adapter_path)
        return NativeContextModel(reference, suffix, layout, dtype=dtype,
                                  query_chunk_size=query_chunk_size,
                                  offload_checkpoints=offload_checkpoints,
                                  fp32_linear_accumulation=fp32_linear_accumulation,
                                  selective_checkpoint_policy=selective_checkpoint_policy,
                                  training_qsa_topk=training_qsa_topk,
                                  training_qsa_cache_bytes=training_qsa_cache_bytes)
    except BaseException:
        if suffix is not None:
            suffix.close()
        if reference is not None:
            reference.close()
        raise
