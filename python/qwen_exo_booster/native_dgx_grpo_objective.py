"""Bounded frozen-head GRPO loss for complete native agent action tokens.

The k3 term is a sampled KL surrogate, not exact distribution KL under the old
policy. Only hidden states receive gradients; actor/reference observations and
trajectory advantages are immutable. No full sequence-by-vocabulary tensor is
retained for backward.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch.autograd.function import once_differentiable

from .native_mid_lora_precision import _forward


_DTYPES = (torch.float32, torch.float64, torch.bfloat16)


def _finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _settings(clip_epsilon, beta):
    for value, name in ((clip_epsilon, "clip_epsilon"), (beta, "beta")):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 <= clip_epsilon < 1:
        raise ValueError("clip_epsilon must be in [0, 1)")
    if beta < 0:
        raise ValueError("beta must be nonnegative")


def _observations(new_logprobs, old_logprobs, ref_logprobs, advantage):
    if not isinstance(new_logprobs, torch.Tensor) or new_logprobs.ndim != 1 or not new_logprobs.numel():
        raise ValueError("new_logprobs must be a nonempty 1-D tensor")
    for value, name in ((new_logprobs, "new_logprobs"), (old_logprobs, "old_logprobs"), (ref_logprobs, "ref_logprobs")):
        if not isinstance(value, torch.Tensor) or value.shape != new_logprobs.shape or not value.is_floating_point():
            raise ValueError(f"{name} must be a matching floating 1-D tensor")
        if value.device != new_logprobs.device:
            raise ValueError(f"{name} device mismatch")
        if name != "new_logprobs" and value.requires_grad:
            raise ValueError(f"{name} must be fixed")
        _finite(value, name)
        if bool((value > 0).any()):
            raise ValueError(f"{name} must be nonpositive")
    if isinstance(advantage, torch.Tensor):
        if not advantage.is_floating_point() or advantage.device != new_logprobs.device:
            raise ValueError("advantage must be floating on the logprob device")
        if advantage.ndim != 0 and advantage.shape != new_logprobs.shape:
            raise ValueError("advantage must be scalar or match logprobs")
        if advantage.requires_grad:
            raise ValueError("advantage must be fixed")
        _finite(advantage, "advantage")
        advantage = advantage.to(new_logprobs.dtype)
    elif isinstance(advantage, bool) or not isinstance(advantage, Real) or not math.isfinite(advantage):
        raise ValueError("advantage must be a finite scalar or tensor")
    else:
        advantage = new_logprobs.new_tensor(advantage)
    old = old_logprobs.to(new_logprobs.dtype)
    ref = ref_logprobs.to(new_logprobs.dtype)
    _finite(old, "converted old_logprobs")
    _finite(ref, "converted ref_logprobs")
    _finite(advantage, "converted advantage")
    return old, ref, advantage


def _terms(new, old, ref, advantage, clip_epsilon, beta):
    ratio = (new - old).exp()
    ref_ratio = (ref - new).exp()
    _finite(ratio, "policy ratio")
    _finite(ref_ratio, "reference ratio")
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    kl = ref_ratio - (ref - new) - 1
    loss = -torch.minimum(ratio * advantage, clipped * advantage) + beta * kl
    _finite(kl, "sampled KL")
    _finite(loss, "token loss")
    # This reports ratios outside the interval, not only the loss-active branch.
    indicator = (ratio < 1 - clip_epsilon) | (ratio > 1 + clip_epsilon)
    return loss, kl, indicator, ratio, ref_ratio


def grpo_token_terms(new_logprobs, old_logprobs, ref_logprobs, advantage, *, clip_epsilon=.2, beta=.02):
    """Return per-token loss, sampled k3 KL and boolean out-of-range indicator.

    ``advantage`` is one trajectory scalar, or a same-length vector for explicit
    token-level reference calculations. Log ratios are never silently clamped.
    """
    _settings(clip_epsilon, beta)
    old, ref, advantage = _observations(new_logprobs, old_logprobs, ref_logprobs, advantage)
    return _terms(new_logprobs, old, ref, advantage, clip_epsilon, beta)[:3]


def _head_contract(hidden, weight, labels, chunk_size):
    _positive_integer(chunk_size, "chunk_size")
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.dtype not in _DTYPES:
        raise ValueError("hidden must be float32, float64 or BF16 [B,T,H]")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != hidden.dtype:
        raise ValueError("weight must be [V,H] with hidden dtype")
    if weight.requires_grad:
        raise ValueError("head weight must be frozen")
    if weight.device != hidden.device or weight.shape[1] != hidden.shape[2] or not weight.shape[0] or not weight.shape[1]:
        raise ValueError("head weight shape or device mismatch")
    if not isinstance(labels, torch.Tensor) or labels.dtype != torch.int64 or labels.shape != hidden.shape[:2] or labels.device != hidden.device:
        raise ValueError("labels must be int64 [B,T] on the hidden device")
    if hidden.shape[1] < 2:
        raise ValueError("causal loss requires at least two positions")
    _finite(hidden, "hidden")
    _finite(weight, "weight")
    if bool(((labels != -100) & ((labels < 0) | (labels >= weight.shape[0]))).any()):
        raise ValueError("labels must be -100 or valid vocabulary indices")
    shifted = labels[:, 1:].reshape(-1)
    positions = (shifted != -100).nonzero().flatten()
    if not positions.numel():
        raise ValueError("causal loss has no action tokens")
    length = hidden.shape[1]
    source = positions // (length - 1) * length + positions % (length - 1)
    return source, shifted[positions]


def _logits(hidden, weight):
    # Exactly the native BF16 forward rounding; double precision stays double.
    logits = _forward(hidden, weight)
    if logits.dtype == torch.bfloat16:
        logits = logits.float()
    _finite(logits, "head logits")
    return logits


def _selected(logits, targets):
    value = logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    _finite(value, "selected logprobs")
    return value


@torch.no_grad()
def selected_logprobs(hidden, weight, labels, *, chunk_size=128):
    """Score selected causal tokens in row-major order without retaining a graph."""
    source, target = _head_contract(hidden, weight, labels, chunk_size)
    flat = hidden.reshape(-1, hidden.shape[-1])
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    result = torch.empty(source.numel(), device=hidden.device, dtype=dtype)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, source.numel(), chunk_size):
            stop = start + chunk_size
            result[start:stop] = _selected(_logits(flat[source[start:stop]], weight), target[start:stop])
    return result


class _ChunkedGRPO(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, source, target, old, ref, advantage, normalizer, clip_epsilon, beta, chunk_size):
        flat = hidden.reshape(-1, hidden.shape[-1])
        total = old.new_zeros(())
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, source.numel(), chunk_size):
                stop = start + chunk_size
                new = _selected(_logits(flat[source[start:stop]], weight), target[start:stop])
                adv = advantage if advantage.ndim == 0 else advantage[start:stop]
                loss = _terms(new, old[start:stop], ref[start:stop], adv, clip_epsilon, beta)[0]
                total += loss.sum() / normalizer
        _finite(total, "GRPO loss")
        ctx.save_for_backward(hidden, weight, source, target, old, ref, advantage)
        ctx.normalizer = normalizer
        ctx.clip_epsilon = clip_epsilon
        ctx.beta = beta
        ctx.chunk_size = chunk_size
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        _finite(grad_output, "upstream gradient")
        hidden, weight, source, target, old, ref, advantage = ctx.saved_tensors
        flat = hidden.reshape(-1, hidden.shape[-1])
        gradient = torch.zeros_like(flat)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            for start in range(0, source.numel(), ctx.chunk_size):
                stop = start + ctx.chunk_size
                selected = source[start:stop]
                logits = _logits(flat[selected], weight)
                new = _selected(logits, target[start:stop])
                adv = advantage if advantage.ndim == 0 else advantage[start:stop]
                terms = _terms(new, old[start:stop], ref[start:stop], adv, ctx.clip_epsilon, ctx.beta)
                ratio, ref_ratio = terms[3:]
                active = torch.where(adv >= 0, ratio <= 1 + ctx.clip_epsilon, ratio >= 1 - ctx.clip_epsilon)
                dnew = -torch.where(active, ratio * adv, 0) + ctx.beta * (1 - ref_ratio)
                dnew *= grad_output.to(dnew.dtype) / ctx.normalizer
                derivative = -logits.softmax(-1)
                derivative[torch.arange(selected.numel(), device=hidden.device), target[start:stop]] += 1
                derivative *= dnew[:, None]
                _finite(derivative, "logit gradient")
                # Match _StableHeadCE's BF16 cast before its FP32 gradient GEMM.
                if hidden.dtype == torch.bfloat16:
                    chunk_gradient = derivative.to(hidden.dtype).float().matmul(weight.float()).to(hidden.dtype)
                else:
                    chunk_gradient = derivative.matmul(weight)
                _finite(chunk_gradient, "hidden gradient")
                gradient[selected] = chunk_gradient
        return gradient.reshape_as(hidden), None, None, None, None, None, None, None, None, None, None


def chunked_grpo_loss(hidden, weight, labels, old_logprobs, ref_logprobs, advantage, *, normalizer, clip_epsilon=.2, beta=.02, chunk_size=128):
    """Return the selected-token loss sum divided by a caller-owned normalizer.

    Labels ``[:, 1:]`` select predictions from the preceding hidden position;
    -100 masks context. Pass ``groups * group_size * trajectory_action_tokens``
    to give each trajectory equal weight across all its turns. Vocabulary logits
    are recomputed per chunk in backward. Higher-order gradients are unsupported.
    """
    _positive_integer(normalizer, "normalizer")
    _settings(clip_epsilon, beta)
    source, target = _head_contract(hidden, weight, labels, chunk_size)
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    shape_only = torch.zeros(source.numel(), device=hidden.device, dtype=dtype)
    old, ref, advantage = _observations(shape_only, old_logprobs, ref_logprobs, advantage)
    return _ChunkedGRPO.apply(hidden, weight, source, target, old, ref, advantage, normalizer, clip_epsilon, beta, chunk_size)


def context_action_indices(labels, layout):
    """Map global target labels to their preceding-token CP owner and action index."""
    if labels.dtype != torch.int64 or labels.shape != (1, layout.total_length):
        raise ValueError("grpo_context_labels_invalid")
    targets = (labels[0, 1:] != -100).nonzero().flatten() + 1
    owners = (targets - 1 >= layout.offset) & (targets - 1 < layout.offset + layout.local_length)
    action = owners.nonzero().flatten()
    return targets[owners] - 1 - layout.offset, labels[0, targets[owners]], action


def _context_head_contract(hidden, weight, labels, layout, chunk_size):
    _positive_integer(chunk_size, "chunk_size")
    if (hidden.ndim != 3 or hidden.shape[:2] != (1, layout.local_length)
            or hidden.dtype not in _DTYPES or weight.ndim != 2
            or weight.shape[1] != hidden.shape[-1] or weight.dtype != hidden.dtype
            or weight.device != hidden.device or weight.requires_grad
            or labels.device != hidden.device):
        raise ValueError("grpo_context_head_invalid")
    source, target, action = context_action_indices(labels, layout)
    if bool(((target < 0) | (target >= weight.shape[0])).any()):
        raise ValueError("grpo_context_target_invalid")
    _finite(hidden, "hidden")
    return source, target, action


@torch.no_grad()
def context_selected_logprobs(hidden, weight, labels, layout, *, chunk_size=128):
    """Return local action positions and probabilities; zero-action ranks are legal."""
    source, target, action = _context_head_contract(hidden, weight, labels, layout, chunk_size)
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    result = torch.empty(source.numel(), dtype=dtype, device=hidden.device)
    flat = hidden.reshape(-1, hidden.shape[-1])
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, source.numel(), chunk_size):
            stop = start + chunk_size
            result[start:stop] = _selected(_logits(flat[source[start:stop]], weight), target[start:stop])
    return action, result


def context_grpo_loss(hidden, weight, labels, layout, old_logprobs, ref_logprobs,
                      advantage, *, normalizer, clip_epsilon=.2, beta=.02, chunk_size=128):
    """Local loss/global trajectory denominator; backward includes zero-action owners."""
    _positive_integer(normalizer, "normalizer")
    _settings(clip_epsilon, beta)
    source, target, action = _context_head_contract(hidden, weight, labels, layout, chunk_size)
    count = int((labels[:, 1:] != -100).sum())
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    old, ref, adv = _observations(torch.zeros(count, dtype=dtype, device=hidden.device),
                                  old_logprobs, ref_logprobs, advantage)
    if adv.ndim:
        adv = adv[action]
    return _ChunkedGRPO.apply(hidden, weight, source, target, old[action], ref[action],
                              adv, normalizer, clip_epsilon, beta, chunk_size)
