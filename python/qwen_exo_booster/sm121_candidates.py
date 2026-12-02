"""Explicit opt-in for unvalidated GB10 kernel candidates; no device work."""
from functools import lru_cache
import os


@lru_cache(maxsize=1)
def sm121_kernel_candidates_enabled() -> bool:
    value = os.environ.get("QWEN_EXO_SM121_KERNEL_CANDIDATES", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_SM121_KERNEL_CANDIDATES must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def sm121_persistent_moe_enabled() -> bool:
    value = os.environ.get("QWEN_EXO_SM121_PERSISTENT_MOE", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_SM121_PERSISTENT_MOE must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def native_routed_finish_fusion_enabled() -> bool:
    value = os.environ.get("QWEN_EXO_ROUTED_FINISH_FUSION", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_ROUTED_FINISH_FUSION must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def sm121_joint_a_prefill_enabled() -> bool:
    """Allow separately accepted, non-bitwise 128..1024-row FP32 A projection."""
    value = os.environ.get("QWEN_EXO_SM121_JOINT_A_PREFILL", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_SM121_JOINT_A_PREFILL must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def native_routed_input_reuse_enabled() -> bool:
    value = os.environ.get("QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_NATIVE_ROUTED_INPUT_REUSE must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def native_routed_tensorcore_enabled() -> bool:
    """Separate numerical experiment; never enabled by the exact reuse flag."""
    value = os.environ.get("QWEN_EXO_NATIVE_ROUTED_TENSORCORE", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_NATIVE_ROUTED_TENSORCORE must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=1)
def native_routed_grouped_gemm_enabled() -> bool:
    """Same-expert multi-route MMA experiment; independent of exact candidates."""
    value = os.environ.get("QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM", "0")
    if value not in ("0", "1"):
        raise ValueError("QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM must be 0 or 1")
    return value == "1"
