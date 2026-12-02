"""Native shared-MLP LoRA epilogue fusion, not shared-as-routed-expert fusion.

Keep the INT8 gate/up and down projections and all ordered FP32 rank-eight
products unchanged. Only the BF16 residual epilogues, concatenation and SiLU
multiply are replaced. The down projection (including its native LoRA hook)
and the outer shared-expert output gate remain ordinary module calls.
"""
from __future__ import annotations

import torch
from torch.nn.modules import module as module_hooks
from qwen_exo_booster.sm121_dense_profile import sm121_dense_runtime_enabled


FUSED_HOOK_ATTRIBUTE = "_qwen_exo_native_shared_silu"


def shared_lora_silu_reference(base, gate_delta, up_delta, scale):
    """CPU numerical oracle with explicit cast-before-scale BF16 boundaries."""
    width = base.shape[-1] // 2
    gate = base[..., :width] + gate_delta.to(base.dtype) * scale
    up = base[..., width:] + up_delta.to(base.dtype) * scale
    gate32 = gate.float()
    return ((gate32 / (1.0 + torch.exp(-gate32))) * up.float()).to(base.dtype)


def uses_cuda_silu_without_hooks(activation):
    """Only bypass the exact native CUDA dispatch, never BF16-native SiLU.

    MultiPlatformOp can switch dispatch for compile/on-policy execution.
    forward_native rounds SiLU before multiplying and is not equivalent.
    """
    if activation is None:
        return False
    from sglang.srt.layers.activation import SiluAndMul
    if (type(activation) is not SiluAndMul
            or activation._forward_hooks or activation._forward_pre_hooks
            or activation._backward_hooks or activation._backward_pre_hooks):
        return False
    active = getattr(activation, "_forward_method", None)
    forward = activation.forward
    return (getattr(active, "__self__", None) is activation
            and getattr(active, "__func__", None) is SiluAndMul.forward_cuda
            and getattr(forward, "__func__", None) is SiluAndMul.forward)


def native_shared_lora_hook(shared, x):
    """Return a consumable hook, or None without executing any projection.

    Direct forward is safe only with exactly our own gate/up post-hook and no
    observers that it would bypass. Unsupported modules/shapes use the original
    model forward, including all its hooks. Nothing is cached per input/stream.
    """
    projection = shared.gate_up_proj
    hooks = projection._forward_hooks
    if (len(hooks) != 1 or projection._forward_pre_hooks
            or projection._backward_hooks or projection._backward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
            or module_hooks._global_backward_hooks
            or module_hooks._global_backward_pre_hooks):
        return None
    hook = next(iter(hooks.values()))
    fused = getattr(hook, FUSED_HOOK_ATTRIBUTE, None)
    if fused is None or torch.is_grad_enabled():
        return None
    if not uses_cuda_silu_without_hooks(getattr(shared, "act_fn", None)):
        return None
    if (x.device.type != "cuda" or x.dtype != torch.bfloat16
            or x.ndim != 2 or x.shape[1] != 2560 or x.shape[0] == 0
            or not x.is_contiguous() or getattr(projection, "tp_size", None) != 1
            or getattr(projection, "bias", None) is not None
            or ((capability := torch.cuda.get_device_capability(x.device)) != (12, 0)
                and not (capability == (12, 1) and sm121_dense_runtime_enabled()))):
        return None
    from sglang.srt.layers.quantization.sm120_dense import is_sm120_int8_linear
    if (not is_sm120_int8_linear(projection)
            or tuple(projection.weight.shape) != (1280, 2560)
            or projection.weight.device != x.device):
        return None
    return fused


def try_native_shared_lora(shared, x):
    """Return consumed output or None; the caller must not run both paths."""
    fused = native_shared_lora_hook(shared, x)
    if fused is None:
        return None
    projection = shared.gate_up_proj
    # Bypass exactly the hook that fused() consumes below, not quantization or
    # the linear forward's tuple/bias contract. Down hooks still run once.
    projected = projection.forward(x)
    activated = fused(projection, (x,), {}, projected)
    return shared.down_proj(activated)[0]
