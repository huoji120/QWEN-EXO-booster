"""Independent SM121 main dense/head INT8 execution contract (no HC preset)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from qwen_exo_booster.sm120_profile import (
    SM120_PROFILE_KEY, _argument_value, _replace_argument, _value,
)

SM121_DENSE_PROFILE_KEY = "qwen_exo_sm121_dense_int8"
SM121_DENSE_PROFILE_MARKER = {
    "schema": 1, "precision": "g128-int8", "scope": "main-dense-and-head",
}


def _present(config: Any, key: str) -> bool:
    return key in config if isinstance(config, dict) else hasattr(config, key)


def sm121_dense_profile_enabled(config: Any) -> bool:
    text = _value(config, "text_config")
    locations = (config, text) if text is not None else (config,)
    markers = [_value(item, SM121_DENSE_PROFILE_KEY) for item in locations
               if _present(item, SM121_DENSE_PROFILE_KEY)]
    if not markers:
        return False
    for marker in markers:
        if (not isinstance(marker, dict) or marker != SM121_DENSE_PROFILE_MARKER
                or type(marker.get("schema")) is not int):
            raise ValueError("Unsupported qwen_exo_sm121_dense_int8 profile marker")
    if any(_present(item, SM120_PROFILE_KEY) for item in locations):
        raise ValueError("SM121 dense profile conflicts with the SM120 fast marker")
    return True


def sm121_dense_runtime_enabled() -> bool:
    from sglang.srt.runtime_context import get_server_args

    try:
        args = get_server_args()
    except ValueError as exc:
        if str(exc) != "Global server args is not set yet!":
            raise
        return False
    return getattr(args, "qwen_exo_sm121_dense_int8", False) is True


def validate_sm121_dense_profile_config(config: Any) -> None:
    from qwen_exo_booster.fingerprint import validate_qwen_exo_config

    validate_qwen_exo_config(config)
    if _value(config, "architectures") != ["Qwen4ExpForConditionalGeneration"]:
        raise ValueError("SM121 dense profile requires native Qwen4Exp Flash-Next")
    text = _value(config, "text_config", config)
    for item in (config, text):
        if _value(item, "tie_word_embeddings", False):
            raise ValueError("SM121 INT8 head requires untied embeddings")
        if _present(item, "qwen_exo_runtime_lora"):
            raise ValueError("SM121 dense profile forbids dynamic runtime LoRA")
        for field in ("dtype", "torch_dtype"):
            dtype = _value(item, field)
            if dtype is not None and str(dtype) not in {"bfloat16", "torch.bfloat16"}:
                raise ValueError("SM121 dense profile requires BF16 checkpoint activations")
    quant = _value(config, "quantization_config", {})
    method = _value(quant, "quant_method")
    # ModelConfig normalizes the HF object to modelopt_mixed after reading the
    # original ModelOpt JSON. Raw profile files must retain the original format.
    method_valid = method == "modelopt" or (
        not isinstance(config, dict) and method == "modelopt_mixed"
    )
    if (not method_valid or _value(quant, "quant_algo") != "MIXED_PRECISION"):
        raise ValueError("SM121 dense profile requires native ModelOpt mixed weights")


def validate_sm121_mtp(steps: int, topk: int, width: int, config: Any = None) -> None:
    """Keep serial EAGLE proposals within the actual QSA candidate ring."""
    if (type(steps) is not int or steps not in (1, 2, 3)
            or type(topk) is not int or topk != 1
            or type(width) is not int or width != steps + 1):
        raise ValueError("SM121 dense profile requires EAGLE steps=1..3, topk=1, verify width=steps+1")
    if config is not None:
        ratio = _value(_value(config, "text_config", config), "indexer_compress_ratio")
        if type(ratio) is not int or ratio < 2 or width > ratio:
            raise ValueError("MTP verify width exceeds the actual QSA indexer_compress_ratio")


def validate_sm121_dense_profile_args(args: Any, config: Any = None) -> None:
    if not getattr(args, "qwen_exo_sm121_dense_int8", False):
        return
    if getattr(args, "qwen_exo_sm120_fast", False):
        raise ValueError("SM121 dense profile conflicts with the SM120 fast flag")
    if not getattr(args, "enable_qwen_exo", False):
        raise ValueError("SM121 dense profile requires QWEN-EXO state isolation")
    for name in ("tp_size", "pp_size", "dp_size", "ep_size", "moe_dp_size", "attn_cp_size", "dcp_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"SM121 dense profile requires {name}=1")
    if (getattr(args, "quantization", None) != "modelopt_mixed"
            or getattr(args, "dtype", None) != "bfloat16"):
        raise ValueError("SM121 dense profile requires ModelOpt mixed weights and BF16 activations")
    if getattr(args, "moe_runner_backend", None) != "marlin":
        raise ValueError("SM121 dense profile preserves the Marlin expert backend")
    if str(getattr(args, "speculative_algorithm", None)).upper() != "EAGLE":
        raise ValueError("SM121 dense profile requires EAGLE")
    validate_sm121_mtp(*(getattr(args, key, None) for key in (
        "speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens")),
        config=config)
    if (not getattr(args, "speculative_use_rejection_sampling", False)
            or getattr(args, "speculative_accept_threshold_single", None) != 1.0
            or getattr(args, "speculative_accept_threshold_acc", None) != 1.0):
        raise ValueError("SM121 dense profile requires classic p/q rejection sampling and thresholds=1")
    draft_path = getattr(args, "speculative_draft_model_path", None)
    if draft_path is not None:
        model_path = getattr(args, "model_path", None)
        if model_path is None or Path(draft_path).resolve() != Path(model_path).resolve():
            raise ValueError("SM121 dense profile requires the same target/draft model path")
    if getattr(args, "speculative_draft_model_quantization", None) not in {None, "modelopt_mixed"}:
        raise ValueError("SM121 dense profile preserves ModelOpt mixed draft weights")
    if getattr(args, "speculative_moe_runner_backend", None) not in {None, "triton"}:
        raise ValueError("SM121 dense profile preserves the Triton draft expert backend")
    for name in ("enable_dp_lm_head", "enable_fp32_lm_head", "enable_lora",
                 "qwen_exo_moe_cpu_offload", "enable_unified_memory", "qwen4_host_kv_cache"):
        if getattr(args, name, False):
            raise ValueError(f"SM121 dense profile does not support {name}")
    for name in ("cpu_offload_gb", "offload_group_size"):
        if getattr(args, name, 0) > 0:
            raise ValueError(f"SM121 dense profile does not support {name}")


def enforce_sm121_dense_profile_runtime(config: Any) -> bool:
    from sglang.srt.runtime_context import get_server_args

    enabled = sm121_dense_profile_enabled(config)
    args = get_server_args()
    if enabled != bool(getattr(args, "qwen_exo_sm121_dense_int8", False)):
        raise ValueError("SM121 dense model marker and launch flag disagree")
    if not enabled:
        return False
    validate_sm121_dense_profile_config(config)
    validate_sm121_dense_profile_args(args, config)
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("SM121 dense profile requires a CUDA SM121 GPU")
    return True


def configure_sm121_dense_profile_arguments(arguments: list[str]) -> list[str]:
    """Bind a marked model without silently replacing an explicit sampler choice."""
    flag = "--qwen-exo-sm121-dense-int8"
    model_path = _argument_value(arguments, "--model-path")
    requested = any(arg.split("=", 1)[0] == flag for arg in arguments)
    if model_path is None:
        if requested:
            raise ValueError("SM121 dense profile requires a marked --model-path")
        return arguments
    config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    if not sm121_dense_profile_enabled(config):
        if requested:
            raise ValueError("SM121 dense flag requires an independent marked model profile")
        return arguments
    validate_sm121_dense_profile_config(config)
    steps = int(_argument_value(arguments, "--speculative-num-steps") or "3")
    topk = int(_argument_value(arguments, "--speculative-eagle-topk") or "1")
    width = int(_argument_value(arguments, "--speculative-num-draft-tokens") or str(steps + 1))
    validate_sm121_mtp(steps, topk, width, config)
    values = {
        "--quantization": "modelopt_mixed", "--dtype": "bfloat16",
        "--moe-runner-backend": "marlin", "--speculative-algorithm": "EAGLE",
        "--speculative-num-steps": str(steps), "--speculative-eagle-topk": "1",
        "--speculative-num-draft-tokens": str(width),
        "--speculative-accept-threshold-single": "1.0",
        "--speculative-accept-threshold-acc": "1.0",
    }
    result = list(arguments)
    for option, expected in values.items():
        actual = _argument_value(arguments, option)
        same = actual == expected
        if actual is not None and option.startswith("--speculative-accept-threshold-"):
            same = float(actual) == 1.0
        if actual is not None and not same:
            raise ValueError(f"SM121 dense profile requires {option}={expected}, got {actual}")
        if actual is None:
            result = _replace_argument(result, option, expected)
    if flag not in result:
        result.append(flag)
    if "--speculative-use-rejection-sampling" not in result:
        result.append("--speculative-use-rejection-sampling")
    fields = {option[2:].replace("-", "_"): value for option, value in values.items()}
    for key in ("speculative_num_steps", "speculative_eagle_topk", "speculative_num_draft_tokens"):
        fields[key] = int(fields[key])
    for key in ("speculative_accept_threshold_single", "speculative_accept_threshold_acc"):
        fields[key] = float(fields[key])
    fields.update(qwen_exo_sm121_dense_int8=True, speculative_use_rejection_sampling=True)
    for arg in arguments:
        if arg.startswith("--") and "=" not in arg:
            fields.setdefault(arg[2:].replace("-", "_"), True)
    fields["model_path"] = model_path
    for option in ("--speculative-draft-model-path", "--speculative-draft-model-quantization",
                   "--speculative-moe-runner-backend"):
        value = _argument_value(arguments, option)
        if value is not None:
            fields[option[2:].replace("-", "_")] = value
    for option, name in (("--tp-size", "tp_size"), ("--tensor-parallel-size", "tp_size"),
                         ("--pp-size", "pp_size"), ("--pipeline-parallel-size", "pp_size"),
                         ("--dp-size", "dp_size"), ("--data-parallel-size", "dp_size"),
                         ("--ep-size", "ep_size"), ("--ep", "ep_size"),
                         ("--expert-parallel-size", "ep_size"),
                         ("--moe-dp-size", "moe_dp_size"), ("--moe-data-parallel-size", "moe_dp_size"),
                         ("--attn-cp-size", "attn_cp_size"), ("--attention-context-parallel-size", "attn_cp_size"),
                         ("--dcp-size", "dcp_size"), ("--decode-context-parallel-size", "dcp_size"),
                         ("--cpu-offload-gb", "cpu_offload_gb"), ("--offload-group-size", "offload_group_size")):
        value = _argument_value(arguments, option)
        if value is not None:
            fields[name] = int(value)
    validate_sm121_dense_profile_args(SimpleNamespace(**fields), config)
    # A supplied draft shortlist must be separately rebound using the existing
    # prepare_draft_vocab_map tool; never substitute or inherit the source map.
    token_map = _argument_value(arguments, "--speculative-token-map")
    if token_map is not None:
        from sglang.srt.layers.qwen4_draft_head import load_draft_vocab_map

        tokenizer = _argument_value(arguments, "--tokenizer-path") or model_path
        load_draft_vocab_map(token_map, model_path=model_path, tokenizer_path=tokenizer)
    return result
