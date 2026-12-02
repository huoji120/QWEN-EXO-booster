# SPDX-License-Identifier: Apache-2.0
"""Ordered native GDN LoRA BF16 epilogue; no norm/GEMM replacement."""
from __future__ import annotations

import math

import torch

from qwen_exo_booster.sm121_candidates import sm121_kernel_candidates_enabled

from sglang.jit_kernel.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "native_gdn_lora_epilogue_v1",
        cuda_files=["elementwise/native_gdn_lora.cuh"],
        cuda_wrappers=[("run", "native_gdn_lora_epilogue")],
        extra_cuda_cflags=["-O3"],
    )


@cache_once
def is_sm121_gdn_lora_candidate(device: torch.device) -> bool:
    """Opt in only the native residual epilogue, never norm/base projection."""
    return (device.type == "cuda" and sm121_kernel_candidates_enabled()
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability(device) == (12, 1))


def gdn_lora_epilogue(base, first, second, scale):
    """Sum two FP32 rank8 outputs, then BF16 cast, scale and base addition."""
    if (not base.is_cuda or base.dtype != torch.bfloat16 or base.ndim != 2
            or base.shape[1] != 2560 or not base.is_contiguous()
            or base.shape[0] < 1):
        raise ValueError("GDN LoRA epilogue requires contiguous CUDA BF16 [M>0,2560]")
    for block in (first, second):
        if (block.dtype != torch.float32 or block.device != base.device
                or block.shape != base.shape or not block.is_contiguous()):
            raise ValueError("GDN LoRA epilogue requires matching contiguous FP32 blocks")
    if not math.isfinite(scale):
        raise ValueError("GDN LoRA scale must be finite")
    if (torch.cuda.get_device_capability(base.device) != (12, 0)
            and not is_sm121_gdn_lora_candidate(base.device)):
        raise ValueError("GDN LoRA epilogue requires SM120 or opt-in SM121")
    out = torch.empty_like(base)
    _module().run(out, base, first, second, scale)
    return out
