"""Target-only, two-stage damped RK refinement for the Flash-Next HC stream."""

from copy import copy
import logging
from types import MethodType

import torch
import triton
import triton.language as tl


logger = logging.getLogger(__name__)
_WINDOW = range(22, 26)


@triton.jit
def _rk_finish_kernel(anchor, midpoint, second, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    a = tl.load(anchor + offsets, mask, 0.0).to(tl.float32)
    m = tl.load(midpoint + offsets, mask, 0.0).to(tl.float32)
    b = tl.load(second + offsets, mask, 0.0).to(tl.float32)
    tl.store(second + offsets, 0.5 * a + 0.25 * (m + b), mask)


class _RKLayer:
    """Keep weights, adapters and expert routing on the physical layer."""

    __slots__ = ("first", "second")

    def __init__(self, first, second):
        self.first = first
        self.second = second

    @property
    def _is_layer_to_capture(self):
        return getattr(self.first, "_is_layer_to_capture", False)

    def __call__(self, *, hidden_states, residual, **kwargs):
        if residual is not None:
            raise RuntimeError("Qwen4 RK loop requires the materialized HC stream")
        if kwargs.get("next_hyper_connection") is not None:
            raise RuntimeError("Qwen4 RK loop cannot defer its HC output")
        anchor, first_residual = self.first(hidden_states=hidden_states, residual=None, **kwargs)
        if first_residual is not None:
            raise RuntimeError("Qwen4 RK first stage did not materialize its HC stream")
        # Two half Euler steps with beta=1/2 on the original one-step output.
        # The midpoint is rounded once to the layer's activation dtype.
        midpoint = torch.lerp(hidden_states, anchor, 0.5)
        second, second_residual = self.second(hidden_states=midpoint, residual=None, **kwargs)
        if second_residual is not None:
            raise RuntimeError("Qwen4 RK second stage did not materialize its HC stream")
        # Empty DP ranks must still enter both stages' MoE collectives.
        if not second.numel():
            return second, None
        # The final HC combine returns a fresh tensor. Reuse it for the blend;
        # no additional full-width accumulation buffers or reduction kernels.
        if (
            anchor.is_cuda and anchor.is_contiguous()
            and midpoint.is_contiguous() and second.is_contiguous()
        ):
            size = second.numel()
            _rk_finish_kernel[(triton.cdiv(size, 512),)](
                anchor, midpoint, second, size, BLOCK=512, enable_fp_fusion=False
            )
        else:
            # Match the kernel's single final activation-dtype rounding. Two
            # in-place BF16 lerps would round the intermediate blend as well.
            second.copy_(0.5 * anchor.float() + 0.25 * (midpoint.float() + second.float()))
        return second, None


def _cache_view(module, slot):
    # Views are created only after quantization and native LoRA installation.
    # Physical projections/adapters remain shared, including their installed
    # hooks. The cache-addressed views own their registration/hook containers.
    view = copy(module)
    for name, value in vars(module).items():
        if name in ("_modules", "_parameters", "_buffers", "_non_persistent_buffers_set") or "hook" in name:
            if isinstance(value, (dict, set)):
                setattr(view, name, value.copy())
        # MultiPlatformOp caches bound dispatch methods in the instance. A
        # shallow copy otherwise calls the physical indexer and its cache slot.
        if isinstance(value, MethodType) and value.__self__ is module:
            setattr(view, name, MethodType(value.__func__, view))
    view.layer_id = slot
    return view


def _second_stage(layer, slot):
    if layer.ple is not None:
        raise ValueError("Qwen4 RK loop window cannot include a PLE layer")
    view = _cache_view(layer, slot)
    if hasattr(layer, "linear_attn"):
        # Share the installed QKVZ/BA callback and fused output projection, but
        # address different convolution and recurrent-state rows.
        view.linear_attn = _cache_view(layer.linear_attn, slot)
        view.linear_attn.attn = _cache_view(layer.linear_attn.attn, slot)
    else:
        view.attn = _cache_view(layer.attn, slot)
        view.indexer = _cache_view(layer.indexer, slot)
        view._qsa_prefill_topk_bridges = []
    return view


def _stage_identity(layer, stage):
    """Startup-only evidence: all installed tensors remain physical objects."""
    counts = []
    for method in ("named_parameters", "named_buffers"):
        original = dict(getattr(layer, method)())
        shared = dict(getattr(stage, method)())
        if original.keys() != shared.keys() or any(shared[name] is not tensor for name, tensor in original.items()):
            raise RuntimeError("Qwen4 RK view changed the installed weight/adapter inventory")
        counts.append(len(original))
    pairs = [(layer, stage)]
    if hasattr(layer, "linear_attn"):
        pairs.extend(((layer.linear_attn, stage.linear_attn), (layer.linear_attn.attn, stage.linear_attn.attn)))
    else:
        pairs.extend(((layer.attn, stage.attn), (layer.indexer, stage.indexer)))
    raw_tensors = 0
    for original, view in pairs:
        if original is view or original._modules is view._modules or original._forward_hooks is view._forward_hooks:
            raise RuntimeError("Qwen4 RK cache view shares module bookkeeping")
        for name, value in vars(original).items():
            if isinstance(value, torch.Tensor):
                if getattr(view, name) is not value:
                    raise RuntimeError(f"Qwen4 RK cache view copied tensor {name}")
                raw_tensors += 1
    return (*counts, raw_tensors)


def prepare_rk_loop(model, config):
    """Bind views once and return a cache-only topology, never a weight config."""
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    if not isinstance(model, Qwen4ExpForConditionalGeneration) or config is None:
        raise ValueError("Qwen4 RK loop requires the native Flash-Next target")
    core = model.model
    kinds = config.layers_block_type
    if (core.start_layer, core.end_layer, len(core.layers), len(kinds)) != (0, 48, 48, 48):
        raise ValueError("Qwen4 RK loop requires all 48 physical layers")
    adapter = getattr(model, "_qwen_exo_native_mid_lora", None)
    if hasattr(model._qwen4_original_config, "qwen_exo_native_mid_lora") and adapter is None:
        raise RuntimeError("Qwen4 RK loop cannot bind before native LoRA installation")
    if adapter is not None and not (
        adapter["first_layer"] <= _WINDOW.start and adapter["last_layer"] >= _WINDOW.stop - 1
    ):
        raise ValueError("Native LoRA does not cover the Qwen4 RK loop window")

    expected_kinds = ("linear_attention", "attention", "linear_attention", "linear_attention")
    if tuple(kinds[i] for i in _WINDOW) != expected_kinds:
        raise ValueError("Qwen4 RK loop requires the native GDN/QSA/GDN/GDN window")
    for i in _WINDOW:
        layer = core.layers[i]
        if (
            layer.layer_id != i or layer.ple is not None
            or (kinds[i] == "linear_attention") != hasattr(layer, "linear_attn")
            or (kinds[i] == "attention" and not getattr(layer, "is_qsa", False))
        ):
            raise ValueError(f"Qwen4 RK loop layer type or PLE mismatch at {i}")

    cache = copy(config)
    cache.layer_types = [*kinds, *(kinds[i] for i in _WINDOW)]
    cache.num_hidden_layers = len(cache.layer_types)
    stages = []
    forwards = list(core.layers)
    for slot, i in enumerate(_WINDOW, start=len(kinds)):
        layer = core.layers[i]
        stage = _second_stage(layer, slot)
        parameters, buffers, raw_tensors = _stage_identity(layer, stage)
        logger.info(
            "Qwen4 RK view physical=%s logical=%s shared_parameters=%s shared_buffers=%s "
            "shared_raw_tensors=%s private_cache_modules=3",
            i, slot, parameters, buffers, raw_tensors,
        )
        stages.append(stage)
        forwards[i] = _RKLayer(layer, stage)
    # Plain tuples keep the original state_dict, expert and adapter inventories.
    core.rk_loop_stages = tuple(stages)
    core.rk_loop_forwards = tuple(forwards)
    logger.info(
        "Qwen4 target RK K=2 beta=0.5 physical=%s cache=%s physical_layers=48 logical_states=%s "
        "native_lora=%s adapter=%s adapter_sha256=%s",
        list(_WINDOW), [layer.layer_id for layer in stages], cache.num_hidden_layers,
        adapter["adapter_schema"] if adapter is not None else "off",
        adapter.get("name") if adapter is not None else None,
        adapter.get("adapter_sha256") if adapter is not None else None,
    )
    return cache
