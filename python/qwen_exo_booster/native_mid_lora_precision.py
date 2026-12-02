"""Offline frozen-linear FP32 accumulation with original activation/storage dtype.

The arithmetic policy is explicit and model-local. It does not rewrite checkpoint
weights, install serving hooks or round a trainable adapter into the base.
"""
from __future__ import annotations
import types
import torch
from torch import nn
from torch.nn import functional as F
from .native_mid_lora_frozen_tensorcore import current_admission, try_projection


def _frozen_input_workspace(flat, weight, bias=None):
    """Invocation-owned CUDA cast buffer; None preserves the original path."""
    if (flat.device.type != "cuda" or flat.dtype != torch.bfloat16
            or torch.is_grad_enabled() or not flat.is_contiguous()
            or weight.requires_grad or (bias is not None and bias.requires_grad)
            or not flat.shape[0]):
        return None
    # Reuse only the input cast: F.linear has no public out= contract, and an
    # addmm/mm substitution could change dispatch and accumulation. Keep its
    # FP32 result allocation. A contiguous BF16 slice's float() has this layout.
    # Grad-enabled calls (including higher-order backward) retain fresh casts.
    return torch.empty((min(128, flat.shape[0]), flat.shape[1]),
                       device=flat.device, dtype=torch.float32)


def _forward(inputs, weight, bias=None, *, admission=None):
    if inputs.dtype != torch.bfloat16:
        return F.linear(inputs, weight, bias)
    if admission is not None:
        candidate = try_projection(inputs, weight, bias, admission=admission)
        if candidate is not None:
            return candidate
    flat = inputs.reshape(-1, inputs.shape[-1])
    result = torch.empty((flat.shape[0], weight.shape[0]), device=inputs.device, dtype=inputs.dtype)
    # Bound FP32 input/output workspace, including the large vocabulary head.
    w = weight.float()
    b = None if bias is None else bias.float()
    workspace = _frozen_input_workspace(flat, weight, bias)
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        for start in range(0, flat.shape[0], 128):
            stop = min(start + 128, flat.shape[0])
            if workspace is None:
                result[start:stop] = F.linear(flat[start:stop].float(), w, b).to(inputs.dtype)
            else:
                chunk = workspace[:stop - start]
                chunk.copy_(flat[start:stop])
                # One FP32->BF16 cast into the final buffer, no BF16 temporary.
                result[start:stop].copy_(F.linear(chunk, w, b))
    return result.reshape(*inputs.shape[:-1], weight.shape[0])


class _FrozenAccumulation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, bias):
        if weight.requires_grad or (bias is not None and bias.requires_grad):
            raise ValueError('stable_frozen_linear_cannot_train_base')
        ctx.save_for_backward(weight)
        ctx.input_dtype = inputs.dtype
        ctx.admission = current_admission()
        return _forward(inputs, weight, bias, admission=ctx.admission)

    @staticmethod
    def backward(ctx, gradient):
        (weight,) = ctx.saved_tensors
        if ctx.admission is not None and ctx.input_dtype == torch.bfloat16:
            candidate = try_projection(gradient, weight, backward=True, admission=ctx.admission)
            if candidate is not None:
                return candidate, None, None
        flat = gradient.reshape(-1, gradient.shape[-1])
        result = torch.empty((flat.shape[0], weight.shape[1]), device=gradient.device, dtype=ctx.input_dtype)
        w = weight.float()
        workspace = _frozen_input_workspace(flat, weight)
        with torch.autocast(device_type=gradient.device.type, enabled=False):
            for start in range(0, flat.shape[0], 128):
                stop = min(start + 128, flat.shape[0])
                if workspace is None:
                    result[start:stop] = flat[start:stop].float().matmul(w).to(ctx.input_dtype)
                else:
                    chunk = workspace[:stop - start]
                    chunk.copy_(flat[start:stop])
                    result[start:stop].copy_(chunk.matmul(w))
        return result.reshape(*gradient.shape[:-1], weight.shape[1]), None, None


def frozen_linear_fp32(inputs, weight, bias=None):
    if inputs.requires_grad and torch.is_grad_enabled():
        return _FrozenAccumulation.apply(inputs, weight, bias)
    return _forward(inputs, weight, bias, admission=current_admission())


def install_frozen_fp32_accumulation(reference):
    """Use FP32 accumulation for frozen materialized linears and streamed experts."""
    count = 0
    activation_dtype = None
    def forward(module, inputs):
        return frozen_linear_fp32(inputs, module.weight, module.bias)
    for module in reference.modules():
        if isinstance(module, nn.Linear):
            if module.weight.requires_grad:
                raise ValueError('install stable accumulation before adapters')
            module.forward = types.MethodType(forward, module)
            count += 1
            activation_dtype = module.weight.dtype
    reference.native_checkpoint.fp32_accumulation = True
    reference._mid_lora_fp32_accumulation = True
    return {'linear_accumulation':'fp32','activation_dtype':str(activation_dtype),
            'materialized_linears':count,'streamed_experts':True,'checkpoint_bytes_changed':False}


class _StableHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size):
        if labels.shape != hidden.shape[:2] or weight.requires_grad or labels.dtype != torch.int64:
            raise ValueError('stable_head_ce_contract_invalid')
        shifted = labels[:, 1:]
        positions = (shifted.reshape(-1) != -100).nonzero().flatten()
        if not positions.numel():
            raise ValueError('stable_head_ce_no_targets')
        length = hidden.shape[1]
        source = positions // (length - 1) * length + positions % (length - 1)
        target = shifted.reshape(-1)[positions]
        flat = hidden.reshape(-1, hidden.shape[-1])
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, source.numel(), chunk_size):
            selected = source[start:start + chunk_size]
            logits = _forward(flat[selected], weight).float()
            total += F.cross_entropy(logits, target[start:start + chunk_size], reduction='sum')
        ctx.save_for_backward(hidden, weight, source, target)
        ctx.chunk_size = chunk_size
        return total / source.numel()

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, source, target = ctx.saved_tensors
        flat = hidden.reshape(-1, hidden.shape[-1])
        gradient = torch.zeros_like(flat)
        for start in range(0, source.numel(), ctx.chunk_size):
            selected = source[start:start + ctx.chunk_size]
            logits = _forward(flat[selected], weight).float()
            derivative = logits.softmax(-1)
            derivative[torch.arange(selected.numel(), device=hidden.device), target[start:start + ctx.chunk_size]] -= 1
            derivative *= grad_output.float() / source.numel()
            # Forward casts its FP32 accumulation to native activation dtype;
            # backward crosses the same cast before the FP32 input-gradient GEMM.
            gradient[selected] = derivative.to(hidden.dtype).float().matmul(weight.float()).to(hidden.dtype)
        return gradient.reshape_as(hidden), None, None, None


def stable_chunked_causal_cross_entropy(hidden, weight, labels, chunk_size=128):
    return _StableHeadCE.apply(hidden, weight, labels, chunk_size)
