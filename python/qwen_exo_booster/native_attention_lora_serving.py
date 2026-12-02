"""Startup-only v6 projection residuals for TP1 Qwen4 Attention/GDN.

GDN input adapters run after every fused/unfused GEMM, before split/activation.
GDN output fusion retains the ordinary norm/base projection and ordered FP32
rank8 B products. Validated SM120 row counts and opt-in SM121 candidates share
one A projection; other shapes retain separate A products. No training-model
or SGLang import is required.
"""
from __future__ import annotations

import logging

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from qwen_exo_booster.native_attention_lora_geometry import attention_projection_shapes
from qwen_exo_booster.sm121_candidates import (
    sm121_kernel_candidates_enabled, sm121_joint_a_prefill_enabled,
)

_INPUT = "_qwen_exo_native_attention_input"
_RESIDUAL = "_qwen_exo_native_attention_residual"
_LOGGER = logging.getLogger(__name__)


class ProjectionResidual(nn.Module):
    """One canonical projection, two ordered FP32 rank8 blocks, BF16 then scale."""

    # Kernel dispatch may bypass the Linear hook only with this input contract.
    fused_gdn_output_contract = 1

    def __init__(self, a, b, scale, target, identity):
        super().__init__()
        if (a.dtype != torch.float32 or b.dtype != torch.float32
                or a.ndim != 2 or b.ndim != 2 or a.shape[0] != 16
                or b.shape[1] != 16 or a.device != b.device):
            raise ValueError(f"native_attention_lora_tensor_invalid: {target}")
        self.register_buffer("a", a, persistent=False)
        self.register_buffer("b_blocks", b.reshape(b.shape[0], 2, 8).permute(1, 0, 2).contiguous(), persistent=False)
        self.scale, self.target, self.identity = scale, target, identity
        self.observed = False
        self._joint_a_device = None
        self._joint_a_prefill = False
        self._joint_a_prefill_min_rows = 1024
        if a.device.type == "cuda" and a.is_contiguous() and torch.cuda.is_available():
            capability = torch.cuda.get_device_capability(a.device)
            if capability == (12, 0) or (
                    capability == (12, 1) and sm121_kernel_candidates_enabled()):
                self._joint_a_device = a.device
                self._joint_a_prefill = (
                    capability == (12, 0) or sm121_joint_a_prefill_enabled()
                )
                if capability == (12, 1) and self._joint_a_prefill:
                    self._joint_a_prefill_min_rows = 128

    def allows_fused_gdn_output(self, norm, projection):
        """Only bypass the exact installed native hook, never user/global hooks."""
        for name in ("_global_forward_pre_hooks", "_global_forward_hooks",
                     "_global_backward_pre_hooks", "_global_backward_hooks"):
            if getattr(module_hooks, name, None):
                return False
        for module in (norm, projection, self):
            for name in ("_forward_pre_hooks", "_backward_pre_hooks", "_backward_hooks"):
                if getattr(module, name, None):
                    return False
        if getattr(norm, "_forward_hooks", None) or self._forward_hooks:
            return False
        hooks = getattr(projection, "_forward_hooks", {})
        if len(hooks) != 1 or getattr(projection, _RESIDUAL, None) is not self:
            return False
        key, hook = next(iter(hooks.items()))
        return (hook is _linear_hook
                and bool(getattr(projection, "_forward_hooks_with_kwargs", {}).get(key)))

    def _block_deltas(self, inputs, base, *, _fp32_inputs=None):
        if (inputs.dtype != torch.bfloat16 or base.dtype != torch.bfloat16
                or inputs.device != self.a.device or base.device != self.a.device
                or inputs.shape[-1] != self.a.shape[1]
                or base.shape[-1] != self.b_blocks.shape[1]
                or inputs.shape[:-1] != base.shape[:-1]):
            raise RuntimeError(f"native_attention_lora_activation_contract_changed: {self.target}")
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x = inputs.float() if _fp32_inputs is None else _fp32_inputs
            if (x.dtype != torch.float32 or x.device != inputs.device
                    or x.shape != inputs.shape):
                raise RuntimeError("native_attention_lora_shared_input_contract_changed")
            # SM121 large-row GEMMs require separate non-bitwise acceptance;
            # B products, addition order and BF16 boundaries remain unchanged.
            if (inputs.device == self._joint_a_device and inputs.ndim == 2
                    and inputs.is_contiguous() and not torch.is_grad_enabled()
                    and not torch.backends.cuda.matmul.allow_tf32
                    and (1 <= inputs.shape[0] <= 8
                         or (self._joint_a_prefill
                             and self._joint_a_prefill_min_rows <= inputs.shape[0] <= 1024))):
                projected = F.linear(x, self.a)
                return (F.linear(projected[:, :8], self.b_blocks[0]),
                        F.linear(projected[:, 8:], self.b_blocks[1]))
            first = F.linear(F.linear(x, self.a[:8]), self.b_blocks[0])
            second = F.linear(F.linear(x, self.a[8:]), self.b_blocks[1])
        return first, second

    def _observe(self, first, second=None):
        if not self.observed and first.numel() and (
                first.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()):
            delta = first if second is None else first + second
            _LOGGER.info("Native attention LoRA first eager application name=%s sha256=%s target=%s fp32_delta_l1=%s",
                         *self.identity, self.target, float(delta.detach().abs().sum().item()))
            self.observed = True

    def forward(self, inputs, base, *, _fp32_inputs=None):
        first, second = self._block_deltas(inputs, base, _fp32_inputs=_fp32_inputs)
        delta = first + second
        self._observe(delta)
        return base + delta.to(base.dtype) * self.scale

    def forward_fused_gdn_output(self, inputs, base):
        from sglang.jit_kernel.native_gdn_lora import gdn_lora_epilogue

        first, second = self._block_deltas(inputs, base)
        self._observe(first, second)
        return gdn_lora_epilogue(base, first, second, self.scale)


class FusedProjectionResidual(nn.Module):
    """Logical contiguous output slices; Q includes its per-head output gate."""

    def __init__(self, residuals):
        super().__init__()
        self.residuals = nn.ModuleList(residuals)
        self.widths = tuple(residual.b_blocks.shape[1] for residual in residuals)

    def forward(self, inputs, base):
        if base.shape[-1] != sum(self.widths):
            raise RuntimeError("native_attention_lora_fused_width_mismatch")
        # One call-owned conversion for Q/K/V or a paired GDN projection.
        # Custom hooks can mutate inputs between children, so preserve their
        # original call signatures and per-child conversion behavior instead.
        share = (not torch.is_grad_enabled() and inputs.device.type == "cuda"
                 and inputs.dtype == torch.bfloat16 and inputs.ndim == 2
                 and inputs.is_contiguous() and len(self.residuals) > 1)
        if share:
            share = not any(getattr(module_hooks, name, None) for name in (
                "_global_forward_pre_hooks", "_global_forward_hooks",
                "_global_backward_pre_hooks", "_global_backward_hooks"))
        if share:
            share = all(
                type(residual) is ProjectionResidual
                and getattr(residual.forward, "__func__", None) is ProjectionResidual.forward
                and not any(getattr(residual, name, None) for name in (
                    "_forward_pre_hooks", "_forward_hooks",
                    "_backward_pre_hooks", "_backward_hooks"))
                for residual in self.residuals)
        if share:
            fp32_inputs = inputs.float()
            return torch.cat(tuple(
                residual(inputs, part, _fp32_inputs=fp32_inputs)
                for residual, part in zip(self.residuals, base.split(self.widths, dim=-1))), dim=-1)
        return torch.cat(tuple(residual(inputs, part) for residual, part in
                               zip(self.residuals, base.split(self.widths, dim=-1))), dim=-1)


class GdnInputResidual(nn.Module):
    def __init__(self, qkvz, ba):
        super().__init__()
        self.qkvz, self.ba = qkvz, ba

    def forward(self, hidden, qkvz, ba):
        return self.qkvz(hidden, qkvz), self.ba(hidden, ba)


def _linear_hook(module, args, kwargs, output):
    if not isinstance(output, tuple) or len(output) != 2:
        raise RuntimeError("native_attention_lora_projection_output_contract_changed")
    hidden = args[0] if args else kwargs["input_"]
    return getattr(module, _RESIDUAL)(hidden, output[0]), output[1]


def _projection(module, inputs, outputs, kind, name, seen, splits=None):
    if (not isinstance(module, nn.Module)
            or type(module).__module__ != "sglang.srt.layers.linear"
            or type(module).__name__ != kind
            or getattr(module, "tp_size", None) != 1
            or getattr(module, "tp_rank", None) != 0
            or getattr(module, "input_size", None) != inputs
            or getattr(module, "output_size", None) != outputs
            or getattr(module, "bias", None) is not None
            or getattr(module, "skip_bias_add", False)
            or id(module) in seen):
        raise ValueError(f"native_attention_lora_projection_geometry_invalid: {name}")
    if kind == "RowParallelLinear" and getattr(module, "input_size_per_partition", None) != inputs:
        raise ValueError(f"native_attention_lora_projection_partition_invalid: {name}")
    if splits is not None and (getattr(module, "output_sizes", None) != splits
            or getattr(module, "output_partition_sizes", None) != splits):
        raise ValueError(f"native_attention_lora_projection_partition_invalid: {name}")
    if hasattr(module, _RESIDUAL):
        raise RuntimeError(f"native_attention_lora_already_installed: {name}")
    weight = getattr(module, "weight", None)
    if (not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16
            or weight.device.type not in {"cpu", "cuda"} or tuple(weight.shape) != (outputs, inputs)):
        # Installation is before quantizer postprocessing, never into opaque
        # already-packed storage. The resident residual survives INT8 conversion.
        raise ValueError(f"native_attention_lora_projection_weight_invalid: {name}")
    method = getattr(module, "quant_method", None)
    if (type(method).__name__, type(method).__module__) not in {
            ("UnquantizedLinearMethod", "sglang.srt.layers.quantization.unquant"),
            ("Sm120Int8LinearMethod", "sglang.srt.layers.quantization.sm120_dense")}:
        raise ValueError(f"native_attention_lora_projection_quantizer_unsupported: {name}")
    seen.add(id(module))
    return weight.device


def install_attention_lora(layers, text, manifest):
    """Validate the manifest's complete layer range, attach transactionally, return undo.

    No per-projection hooks on GDN inputs: SM120 INT8, BF16 fused, CPU fused and
    ordinary paths all converge at the explicit Qwen3_5GatedDeltaNet boundary.
    """
    first, last = manifest.first_layer, manifest.last_layer
    if (type(first) is not int or type(last) is not int
            or first != 16 or last not in (31, 35, 39, 43, 47)):
        raise ValueError("native_attention_lora_unsupported_layer_range")
    if len(layers) <= last:
        raise ValueError("native_attention_lora_runtime_layer_range_mismatch")
    config = dict(first_layer=first, last_layer=last, attention_rank=manifest.attention_rank,
                  attention_alpha=manifest.attention_alpha)
    if manifest.attention_rank != 16 or manifest.attention_alpha != 16.0:
        raise ValueError("native_attention_lora_unsupported_rank_or_alpha")
    shapes = attention_projection_shapes(config, text)
    declared = tuple(name for name in manifest.targets if ".mlp." not in name)
    if declared != tuple(shapes):
        raise ValueError("native_attention_lora_target_inventory_mismatch")
    staged, seen = [], set()
    identity = (manifest.name, manifest.adapter_sha256)

    def residual(target, device):
        outputs, inputs = shapes[target]
        a, b = (manifest._tensors[target + ".lora_" + suffix] for suffix in ("A", "B"))
        if tuple(a.shape) != (16, inputs) or tuple(b.shape) != (outputs, 16):
            raise ValueError(f"native_attention_lora_tensor_shape_invalid: {target}")
        return ProjectionResidual(a.to(device=device, copy=True), b.to(device=device, copy=True),
                                  manifest.attention_alpha / manifest.attention_rank, target, identity)

    for layer_id in range(first, last + 1):
        layer = layers[layer_id]
        prefix = f"model.layers.{layer_id}"
        if getattr(layer, "is_nextn", False) or getattr(getattr(layer, "linear_attn", layer), "attn_tp_size", None) != 1:
            raise ValueError(f"native_attention_lora_sharded_or_draft_layer: {layer_id}")
        attention = prefix + ".self_attn."
        if attention + "q_proj" in shapes:
            if (type(layer).__name__ != "Qwen4ExpAttentionDecoderLayer"
                    or type(layer).__module__ != "sglang.srt.models.qwen4_exp"):
                raise ValueError(f"native_attention_lora_attention_layer_unsupported: {layer_id}")
            names = tuple(attention + part + "_proj" for part in ("q", "k", "v"))
            widths = [shapes[name][0] for name in names]
            device = _projection(layer.qkv_proj, text["hidden_size"], sum(widths),
                                 "QKVParallelLinear", attention + "qkv_proj", seen)
            q_size = text["num_attention_heads"] * text["head_dim"]
            if (getattr(layer, "q_size", None) != q_size
                    or getattr(layer, "kv_size", None) != widths[1]
                    or getattr(layer, "attn_output_gate", None) != text.get("attn_output_gate", True)):
                raise ValueError(f"native_attention_lora_qkv_ordering_unsupported: {layer_id}")
            staged.append((layer.qkv_proj, _RESIDUAL,
                           FusedProjectionResidual([residual(name, device) for name in names]), True))
            name = attention + "o_proj"
            outputs, inputs = shapes[name]
            device = _projection(layer.o_proj, inputs, outputs, "RowParallelLinear", name, seen)
            staged.append((layer.o_proj, _RESIDUAL, residual(name, device), True))
        else:
            if (type(layer).__name__ != "Qwen4ExpLinearDecoderLayer"
                    or type(layer).__module__ != "sglang.srt.models.qwen4_exp"):
                raise ValueError(f"native_attention_lora_gdn_layer_unsupported: {layer_id}")
            gdn = getattr(layer, "linear_attn", None)
            if (not isinstance(gdn, nn.Module) or type(gdn).__name__ != "Qwen3_5GatedDeltaNet"
                    or type(gdn).__module__ != "sglang.srt.models.qwen3_5"
                    or getattr(gdn, "_qwen_exo_native_attention_input_contract", None) != 1
                    or getattr(gdn, "attn_tp_size", None) != 1
                    or getattr(gdn, "attn_tp_rank", None) != 0 or hasattr(gdn, _INPUT)):
                raise ValueError(f"native_attention_lora_gdn_boundary_unsupported: {layer_id}")
            prefix += ".linear_attn."
            key = text["linear_num_key_heads"] * text["linear_key_head_dim"]
            value = text["linear_num_value_heads"] * text["linear_value_head_dim"]
            heads = text["linear_num_value_heads"]
            if any(getattr(gdn, attr, None) != expected for attr, expected in (
                    ("key_dim", key), ("value_dim", value), ("num_v_heads", heads),
                    ("num_k_heads", text["linear_num_key_heads"]),
                    ("head_k_dim", text["linear_key_head_dim"]),
                    ("head_v_dim", text["linear_value_head_dim"]))):
                raise ValueError(f"native_attention_lora_gdn_geometry_invalid: {layer_id}")
            q_device = _projection(gdn.in_proj_qkvz, text["hidden_size"], 2 * key + 2 * value,
                                   "MergedColumnParallelLinear", prefix + "in_proj_qkvz", seen,
                                   [key, key, value, value])
            b_device = _projection(gdn.in_proj_ba, text["hidden_size"], 2 * heads,
                                   "MergedColumnParallelLinear", prefix + "in_proj_ba", seen, [heads, heads])
            if q_device != b_device:
                raise ValueError("native_attention_lora_gdn_projection_device_mismatch")
            qkvz = FusedProjectionResidual([residual(prefix + name, q_device) for name in ("in_proj_qkv", "in_proj_z")])
            # Checkpoint and SGLang fusion order is b THEN a, not metadata order.
            ba = FusedProjectionResidual([residual(prefix + name, b_device) for name in ("in_proj_b", "in_proj_a")])
            staged.append((gdn, _INPUT, GdnInputResidual(qkvz, ba), False))
            name = prefix + "out_proj"
            outputs, inputs = shapes[name]
            device = _projection(gdn.out_proj, inputs, outputs, "RowParallelLinear", name, seen)
            staged.append((gdn.out_proj, _RESIDUAL, residual(name, device), True))

    attached, handles = [], []

    def rollback():
        for handle in reversed(handles):
            handle.remove()
        handles.clear()
        for module, name in reversed(attached):
            delattr(module, name)
        attached.clear()

    try:
        for module, name, adapter, hook in staged:
            module.add_module(name, adapter)
            attached.append((module, name))
            if hook:
                handles.append(module.register_forward_hook(_linear_hook, with_kwargs=True))
    except BaseException:
        rollback()
        raise
    return rollback
