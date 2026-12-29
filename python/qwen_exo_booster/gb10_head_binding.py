# SPDX-License-Identifier: Apache-2.0
"""Opt-in, target-processor-owned binding for the isolated GB10 head peer."""

from __future__ import annotations

import atexit
import math
import os
from pathlib import Path

import torch

_ENV = "QWEN_EXO_GB10_HEAD_TP_"


def configure_target_head_tp(processor, config) -> None:
    """Mark only the Qwen4 target processor, never its draft-shared head."""
    names = ("ADDR", "PORT", "TIMEOUT", "SESSION_ID", "RANK0_NODE", "RANK1_NODE")
    values = {name: os.environ.get(_ENV + name, "").strip() for name in names}
    directory = os.environ.get("QWEN_EXO_GB10_GRAPH_HEAD_DIR", "").strip()
    if not directory and not any(values.values()):
        return
    if directory and any(values.values()):
        raise ValueError("Choose either the GB10 graph head or eager head TP")
    if not directory:
        for name in ("ADDR", "PORT", "SESSION_ID", "RANK0_NODE", "RANK1_NODE"):
            if not values[name]:
                raise ValueError(f"GB10 head TP requires {_ENV + name}")
        port = int(values["PORT"])
        timeout_s = float(values["TIMEOUT"] or "120")
        if not 1 <= port <= 65535 or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("GB10 head TP requires a valid port and positive finite timeout")

    from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
    from sglang.srt.runtime_context import get_parallel, get_server_args

    from qwen_exo_booster.sm121_dense_profile import sm121_dense_profile_enabled

    args = get_server_args()
    parallel = get_parallel()
    if not sm121_dense_profile_enabled(config):
        raise ValueError("GB10 head TP requires the marked SM121 G128 INT8 profile")
    if directory:
        from sglang.srt.model_executor.cuda_graph_config import Backend

        if (not args.qwen_exo_sm121_dense_int8
                or args.cuda_graph_config.decode.backend != Backend.FULL
                or args.cuda_graph_config.prefill.backend != Backend.DISABLED
                or args.speculative_num_steps != 3 or args.speculative_eagle_topk != 1
                or args.speculative_num_draft_tokens != 4 or args.speculative_adaptive
                or args.enable_torch_compile):
            raise ValueError("GB10 graph head requires full decode, eager prefill and fixed EAGLE 3/1/4")
    elif not cuda_graph_fully_disabled() or getattr(args, "enable_torch_compile", False):
        raise ValueError("GB10 head TP requires eager prefill and decode, without torch.compile")
    for name in ("tp_size", "pp_size", "dp_size", "ep_size", "moe_dp_size", "attn_cp_size", "dcp_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"GB10 head TP requires SGLang {name}=1")
    if parallel.attn_tp_size != 1 or parallel.attn_dp_size != 1:
        raise ValueError("GB10 head TP requires unsharded SGLang attention")
    for name in ("enable_lora", "is_embedding", "enable_mis", "dllm_algorithm",
                 "enable_torch_compile_debug_mode", "qwen4_experimental_breakable_prefill"):
        if getattr(args, name, False):
            raise ValueError(f"GB10 head TP does not support {name}")
    if (processor.vocab_size != 248320 or processor.config.hidden_size != 2560
            or processor.use_attn_tp_group or processor.use_fp32_lm_head
            or processor.do_tensor_parallel_all_gather
            or processor.do_tensor_parallel_all_gather_dp_attn
            or processor.logit_scale is not None or processor.final_logit_softcapping
            or processor.rl_on_policy_target is not None or processor.return_full_logits):
        raise ValueError("GB10 head TP requires the ordinary full-vocabulary BF16-output INT8 head")
    if directory:
        from .gb10_verify_owner import GraphHead

        processor._gb10_graph_head = GraphHead(Path(directory), Path(args.model_path))
    else:
        processor._gb10_head_tp_binding = TargetHeadTPBinding(values, port, timeout_s)


class TargetHeadTPBinding:
    """Lazy post-quantization peer setup; errors never select a local fallback."""

    def __init__(self, values, port, timeout_s):
        self._values = values
        self._port = port
        self._timeout_s = timeout_s
        self._peer = None
        self._weight = None
        self._scale = None
        self._weight_ptr = None
        self._scale_ptr = None
        self._weight_version = None
        self._scale_version = None
        self._failed = False

    @staticmethod
    def _version(tensor):
        try:
            return tensor._version
        except RuntimeError:
            # Inference tensors have no version counter. The serving weight
            # updater must reject mutations for this immutable peer snapshot.
            return None

    def project(self, hidden_states, lm_head, embedding_bias=None):
        from sglang.srt.layers.quantization.sm120_dense import (
            apply_sm120_int8_linear,
            is_sm120_int8_linear,
        )

        if self._failed:
            raise RuntimeError("GB10 head TP failed; restart both isolated processes")
        if embedding_bias is not None or getattr(lm_head, "bias", None) is not None:
            raise ValueError("GB10 head TP does not support head bias")
        if hasattr(lm_head, "set_lora") or hasattr(lm_head, "apply_lora"):
            raise ValueError("GB10 head TP does not support a LoRA-wrapped LM head")
        if not is_sm120_int8_linear(lm_head) or tuple(lm_head.weight.shape) != (248320, 2560):
            raise ValueError("GB10 head TP requires the complete resident G128 INT8 target head")
        if (hidden_states.ndim != 2 or hidden_states.shape[1] != 2560
                or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
                or hidden_states.device != lm_head.weight.device
                or not hidden_states.is_contiguous() or hidden_states.data_ptr() % 16):
            raise ValueError("GB10 head TP requires aligned contiguous CUDA BF16 [M,2560] activations")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GB10 head TP cannot run inside CUDA graph capture")
        if self._peer is None:
            from qwen_exo_booster.gb10_head_peer import HeadTP, HeadTPConfig

            peer_config = HeadTPConfig(
                address=self._values["ADDR"], port=self._port,
                session_id=self._values["SESSION_ID"],
                rank0_node=self._values["RANK0_NODE"], rank1_node=self._values["RANK1_NODE"],
                device_index=hidden_states.device.index, timeout_s=self._timeout_s,
            )
            try:
                self._peer = HeadTP(peer_config, lm_head.weight, lm_head.sm120_weight_scale)
            except Exception:
                self._failed = True
                raise
            self._weight = lm_head.weight
            self._scale = lm_head.sm120_weight_scale
            self._weight_ptr = self._weight.data_ptr()
            self._scale_ptr = self._scale.data_ptr()
            self._weight_version = self._version(self._weight)
            self._scale_version = self._version(self._scale)
            atexit.register(self._peer.close)
        if (lm_head.weight is not self._weight or lm_head.sm120_weight_scale is not self._scale
                or self._weight.data_ptr() != self._weight_ptr
                or self._scale.data_ptr() != self._scale_ptr
                or self._version(self._weight) != self._weight_version
                or self._version(self._scale) != self._scale_version):
            self._failed = True
            raise RuntimeError("GB10 head TP source changed; restart both isolated processes")
        rows = hidden_states.shape[0]
        if rows == 0 or rows > 32:
            # Keep the original full-head cuBLAS chunk boundaries for large M;
            # splitting output rows can otherwise change its arithmetic.
            return apply_sm120_int8_linear(lm_head, hidden_states)
        try:
            return self._peer.project(hidden_states)
        except Exception:
            self._failed = True
            raise
