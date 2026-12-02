"""Shape-matched serial reference for native Ulysses context parallelism.

Attention, GDN, PLE convolution and their state remain full-sequence operations.
Only token-local projection/MLP calls use the declared sequence partitions, so
GEMM row counts match CP without changing weights, labels or causal boundaries.
This is a distinct numerical baseline, not bitwise equivalence to an older
unpartitioned serial GEMM schedule. Keep the context open through backward and
checkpoint recomputation; do not overwrite the unpartitioned baseline receipt.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn


def _token_axis(inputs, total):
    if not isinstance(inputs, torch.Tensor):
        raise ValueError("token_partition_reference_requires_tensor_input")
    if inputs.ndim == 2 and inputs.shape[0] == total:
        return 0
    if inputs.ndim == 3 and inputs.shape[:2] == (1, total):
        return 1
    raise ValueError("token_partition_reference_requires_NF_or_batch_one_BNF")


@contextmanager
def token_partition_reference(reference, lengths):
    """Partition token-local calls by exact positive lengths, without padding.

    ``reference`` is the full native model returned by
    ``load_mid_lora_reference`` (after optional persistent adapter attachment).
    A layer's entire MLP runs once per partition: routing, gathered expert rows,
    shared experts and residual weighting therefore use that partition's native
    ordering. All materialized Linear/SharedProjectionLoRA modules outside MLPs
    are partitioned independently. Descendants of a selected MLP or LoRA module
    are not wrapped again. Inputs retain their original rank and feature shape;
    only axis 0 of [N,F] or axis 1 of [1,N,F] is sliced.

    Concatenation retains the complete input/parameter autograd graph. The
    context does not change dtype, determinism flags, parameters, optimizer state
    or attention kernels. It supports the native batch-one fresh-sequence path,
    not decoding or arbitrary tensors with an ambiguous flattened token axis.
    """
    from qwen_exo_booster.native_mid_lora import SharedProjectionLoRA

    if (not isinstance(lengths, (tuple, list)) or not lengths
            or any(type(length) is not int or length < 1 for length in lengths)):
        raise ValueError("token_partition_reference_requires_positive_integer_lengths")
    lengths = tuple(lengths)
    total = sum(lengths)
    if getattr(reference, "_token_partition_reference_active", False):
        raise ValueError("token_partition_reference_cannot_overlap")
    if not hasattr(reference, "model") or not hasattr(reference.model, "layers"):
        raise ValueError("token_partition_reference_requires_complete_native_model")

    mlps = {id(layer.mlp) for layer in reference.model.layers}
    targets = []
    excluded_prefixes = []
    found_mlps = set()
    for name, module in reference.named_modules():
        if any(name.startswith(prefix) for prefix in excluded_prefixes):
            continue
        is_mlp = id(module) in mlps
        if is_mlp or isinstance(module, (nn.Linear, SharedProjectionLoRA)):
            targets.append((name, module))
            excluded_prefixes.append(name + ".")
            if is_mlp:
                found_mlps.add(id(module))
    if found_mlps != mlps:
        raise ValueError("token_partition_reference_mlp_not_in_reference_tree")

    patched = []
    marker_existed = "_token_partition_reference_active" in reference.__dict__
    old_marker = reference.__dict__.get("_token_partition_reference_active")
    report = {"lengths": lengths, "total_tokens": total,
              "target_names": tuple(name for name, _ in targets),
              "mlp_modules": len(mlps), "full_sequence_attention": True}
    cached_source, cached_parts, cached_grad = None, (), None
    reference._token_partition_reference_active = True
    try:
        for name, module in targets:
            original = module.forward
            patched.append((module, "forward" in module.__dict__, module.__dict__.get("forward")))

            def partitioned(module, inputs, *args, _original=original, **kwargs):
                nonlocal cached_source, cached_parts, cached_grad
                axis = _token_axis(inputs, total)
                if len(lengths) == 1:
                    return _original(inputs, *args, **kwargs)
                grad_enabled = torch.is_grad_enabled()
                if inputs is not cached_source or grad_enabled != cached_grad:
                    # Reuse the same local input objects across projections.
                    # Separate SliceBackward nodes would round base/LoRA input
                    # gradients per projection before merging, unlike CP's
                    # shared local tensor. Retain only the current source.
                    # Frozen indexer calls must not supply disconnected views
                    # to later grad-enabled projections of the same hidden.
                    parts, offset = [], 0
                    for length in lengths:
                        parts.append(inputs.narrow(axis, offset, length).contiguous())
                        offset += length
                    cached_source, cached_parts, cached_grad = inputs, tuple(parts), grad_enabled
                return torch.cat([_original(local, *args, **kwargs) for local in cached_parts], dim=axis)

            module.forward = MethodType(partitioned, module)
        yield report
    finally:
        for module, existed, original in reversed(patched):
            if existed:
                module.forward = original
            else:
                del module.forward
        if marker_existed:
            reference._token_partition_reference_active = old_marker
        else:
            del reference._token_partition_reference_active


def verify_token_partition_reference_cpu():
    """Real float64 Linear/causal-attention/MLP forward and backward check.

    This explicitly invoked CPU check uses no native checkpoint or GPU. It
    compares outputs, input gradients and every trainable weight/bias gradient
    against the same unpartitioned computation, including uneven partitions,
    both supported token-axis forms, and restoration after an exception.
    """
    import copy

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(5, 5)
            self.k = nn.Linear(5, 5)
            self.v = nn.Linear(5, 5)
            self.out = nn.Linear(5, 5)
            self.seen_lengths = []

        def forward(self, inputs):
            self.seen_lengths.append(inputs.shape[1])
            q, k, v = self.q(inputs), self.k(inputs), self.v(inputs)
            score = q @ k.transpose(-1, -2) / 5 ** 0.5
            mask = torch.ones(score.shape[-2:], dtype=torch.bool, device=score.device).triu(1)
            return self.out(score.masked_fill(mask, float("-inf")).softmax(-1) @ v)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(5, 9)
            self.gate = nn.Linear(5, 9)
            self.down = nn.Linear(9, 5)
            self.seen_lengths = []

        def forward(self, inputs):
            self.seen_lengths.append(inputs.shape[1])
            shape = inputs.shape
            flat = inputs.reshape(-1, shape[-1])
            values = torch.nn.functional.silu(self.gate(flat)) * self.up(flat)
            return self.down(values).reshape(shape)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.hc = nn.Linear(5, 5)
            self.attention = Attention()
            self.mlp = MLP()

        def forward(self, inputs):
            hidden = inputs + self.attention(self.hc(inputs))
            return hidden + self.mlp(hidden)

    class Reference(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer(), Layer()])
            self.head = nn.Linear(5, 3)

        def forward(self, inputs):
            for layer in self.model.layers:
                inputs = layer(inputs)
            # Exercise the independent [N,F] token axis as well as [1,N,F].
            return self.head(inputs.reshape(-1, 5))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7419)
        baseline = Reference().to(device="cpu", dtype=torch.float64)
        candidate = copy.deepcopy(baseline)
        x = torch.randn(1, 11, 5, dtype=torch.float64, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        direction = torch.randn(11, 3, dtype=torch.float64)
        expected = baseline(x)
        (expected.mul(direction).sum() + expected.square().sum() / 32).backward()
        lengths = (2, 4, 1, 4)
        with token_partition_reference(candidate, lengths) as report:
            actual = candidate(y)
            (actual.mul(direction).sum() + actual.square().sum() / 32).backward()
        comparisons = [("output", expected, actual), ("input_gradient", x.grad, y.grad)]
        expected_parameters = dict(baseline.named_parameters())
        for name, parameter in candidate.named_parameters():
            expected_parameter = expected_parameters[name]
            if parameter.grad is None or expected_parameter.grad is None:
                raise AssertionError("Missing real parameter gradient: " + name)
            torch.testing.assert_close(parameter, expected_parameter, rtol=0, atol=0)
            comparisons.append((name + ".grad", expected_parameter.grad, parameter.grad))
        maxima = {}
        for name, expected_value, actual_value in comparisons:
            torch.testing.assert_close(actual_value, expected_value, rtol=1e-11, atol=1e-12)
            maxima[name] = (actual_value - expected_value).abs().max().item()
        for layer in candidate.model.layers:
            if layer.attention.seen_lengths != [11] or layer.mlp.seen_lengths != list(lengths):
                raise AssertionError("Full attention or exact uneven MLP partitions were lost")
        for module in candidate.modules():
            if "forward" in module.__dict__:
                raise AssertionError("Instance forward override was not restored")
        class ExpectedException(Exception):
            pass
        try:
            with token_partition_reference(candidate, (11,)):
                raise ExpectedException()
        except ExpectedException:
            pass
        if hasattr(candidate, "_token_partition_reference_active") or any(
                "forward" in module.__dict__ for module in candidate.modules()):
            raise AssertionError("Exception path did not restore the reference")
        return {"passed": True, "device": "cpu", "dtype": "float64", "lengths": lengths,
                "target_count": len(report["target_names"]), "parameter_gradients": len(expected_parameters),
                "output_max_abs": maxima["output"], "input_gradient_max_abs": maxima["input_gradient"],
                "parameter_gradient_max_abs": max(value for name, value in maxima.items()
                                                  if name.endswith(".grad")),
                "full_attention_lengths": [11, 11], "restoration_verified": True}
