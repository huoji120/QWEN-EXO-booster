# SPDX-License-Identifier: Apache-2.0
"""Exact BF16 shared-LoRA residual/SwiGLU epilogue; no import-time GPU work."""
from __future__ import annotations

import torch

from sglang.jit_kernel.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "native_shared_lora_silu_v1",
        cuda_files=["elementwise/native_shared_lora.cuh"],
        cuda_wrappers=[("run", "native_shared_lora_silu")],
        extra_cuda_cflags=["-O3"],
    )


def shared_lora_silu(base, gate_delta, up_delta, scale):
    if (not base.is_cuda or base.dtype != torch.bfloat16 or base.ndim != 2
            or base.shape[1] != 1280 or not base.is_contiguous()):
        raise ValueError("shared LoRA epilogue requires contiguous CUDA BF16 [M,1280]")
    for delta in (gate_delta, up_delta):
        if (delta.dtype != torch.float32 or delta.device != base.device
                or delta.shape != (base.shape[0], 640) or not delta.is_contiguous()):
            raise ValueError("shared LoRA epilogue requires contiguous CUDA FP32 [M,640] deltas")
    if scale != 0.5:
        raise ValueError("native shared LoRA epilogue requires rank32 alpha16")
    out = base.new_empty((base.shape[0], 640))
    if base.shape[0]:
        _module().run(out, base, gate_delta, up_delta, scale)
    return out
