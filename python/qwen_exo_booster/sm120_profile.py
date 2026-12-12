"""Model-bound SM120 fast preset. Importing this module never loads a model."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SM120_PROFILE_KEY = "qwen_exo_sm120_fast"
SM120_PROFILE_MARKER = {
    "schema": 1,
    "precision": "w4a16-int8",
    "sampling": "exact-rs-truncated-v1",
}


def _mtp_enabled() -> bool:
    value = os.environ.get("QWEN_EXO_SM120_MTP_ENABLED", "1")
    if value not in {"0", "1"}:
        raise ValueError("QWEN_EXO_SM120_MTP_ENABLED must be 0 or 1")
    return value == "1"


def _without_speculative_arguments(arguments: list[str]) -> list[str]:
    result = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token.startswith(("--speculative-", "--no-speculative-")):
            index += 1
            if "=" not in token:
                while index < len(arguments) and not arguments[index].startswith("--"):
                    index += 1
            continue
        result.append(token)
        index += 1
    return result


def _value(config: Any, name: str, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def sm120_profile_enabled(config: Any) -> bool:
    root = _value(config, SM120_PROFILE_KEY)
    text = _value(config, "text_config")
    nested = _value(text, SM120_PROFILE_KEY) if text is not None else None
    if root is not None and nested is not None and root != nested:
        raise ValueError("SM120 fast profile root/text markers disagree")
    marker = root if root is not None else nested
    if marker is None:
        return False
    if not isinstance(marker, dict) or marker != SM120_PROFILE_MARKER or type(marker.get("schema")) is not int:
        raise ValueError("Unsupported qwen_exo_sm120_fast profile marker")
    return True


def _argument_value(arguments: list[str], option: str):
    value = None
    for index, token in enumerate(arguments):
        if token == option and index + 1 < len(arguments):
            value = arguments[index + 1]
        elif token.startswith(option + "="):
            value = token.split("=", 1)[1]
    return value


def _replace_argument(arguments: list[str], option: str, value: str) -> list[str]:
    result = []
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if token == option:
            index += 2
            continue
        if token.startswith(option + "="):
            index += 1
            continue
        result.append(token)
        index += 1
    result.extend((option, value))
    return result


def native_lora_serving_ple_path(config: dict[str, Any]) -> str | None:
    """Parse the explicit schema-2 backend without loading adapter/table payloads."""
    adapter = config.get("qwen_exo_native_mid_lora")
    if not isinstance(adapter, dict) or adapter.get("schema") != 2:
        return None
    binding = adapter.get("serving_ple")
    if (type(adapter["schema"]) is not int or not isinstance(binding, dict)
            or set(binding) != {"backend", "model_path", "file", "sha256"}
            or binding.get("backend") != "nvidia_fp8_global_scale"):
        raise ValueError("native_mid_lora_serving_ple_binding_invalid")
    path, filename, digest = (binding.get(key) for key in ("model_path", "file", "sha256"))
    if (not isinstance(path, str) or not Path(path).is_absolute()
            or not isinstance(filename, str) or Path(filename).name != filename
            or filename in {"", ".", ".."} or not filename.endswith(".safetensors")
            or not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("native_mid_lora_serving_ple_binding_invalid")
    return str(Path(path).resolve(strict=True))


def configure_sm120_profile_arguments(arguments: list[str]) -> list[str]:
    """Apply a marked model's coupled numerical contract after managed settings."""
    model_path = _argument_value(arguments, "--model-path")
    if model_path is None:
        if "--qwen-exo-sm120-fast" in arguments:
            raise ValueError("SM120 fast profile requires a marked --model-path")
        return arguments
    config = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    if not sm120_profile_enabled(config):
        if "--qwen-exo-sm120-fast" in arguments:
            raise ValueError("--qwen-exo-sm120-fast requires an independent marked model profile")
        return arguments
    from qwen_exo_booster.fingerprint import validate_qwen_exo_config

    validate_qwen_exo_config(config)
    if "--enable-qwen-exo" not in arguments:
        raise ValueError("SM120 fast profile requires --enable-qwen-exo for state isolation")
    if config.get("qwen_exo_runtime_lora") is not None:
        raise ValueError("SM120 fast profile does not support a runtime LoRA adapter")
    text = config.get("text_config", config)
    if text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
        raise ValueError("SM120 fast INT8 head requires untied embeddings")
    mtp_enabled = _mtp_enabled()
    result = list(arguments) if mtp_enabled else _without_speculative_arguments(arguments)
    values = {
        "--quantization": "modelopt_mixed",
        "--dtype": "bfloat16",
        "--qwen4-ple-disk-path": native_lora_serving_ple_path(config) or model_path,
        "--moe-runner-backend": "marlin",
    }
    if mtp_enabled:
        values.update({
            "--speculative-algorithm": "EAGLE",
            "--speculative-num-steps": "3",
            "--speculative-eagle-topk": "1",
            "--speculative-num-draft-tokens": "4",
            "--speculative-draft-model-path": model_path,
            "--speculative-draft-model-quantization": "modelopt_mixed",
            "--speculative-moe-runner-backend": "triton",
            "--speculative-accept-threshold-single": "1.0",
            "--speculative-accept-threshold-acc": "1.0",
        })
    for option, value in values.items():
        result = _replace_argument(result, option, value)
    flags = ("--qwen-exo-sm120-fast", "--disable-shared-experts-fusion")
    if mtp_enabled:
        flags = ("--qwen-exo-sm120-fast", "--speculative-use-rejection-sampling", "--disable-shared-experts-fusion")
    for flag in flags:
        if flag not in result:
            result.append(flag)
    return result


def enforce_sm120_profile_runtime(config: Any) -> bool:
    """Fail before allocations when the preset and numerical runtime disagree."""
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    enabled = sm120_profile_enabled(config)
    if enabled != bool(getattr(args, "qwen_exo_sm120_fast", False)):
        raise ValueError("SM120 fast model marker and launch flag disagree")
    if not enabled:
        return False
    validate_sm120_profile_args(args)
    text = _value(config, "text_config", config)
    if _value(text, "tie_word_embeddings", _value(config, "tie_word_embeddings", False)):
        raise ValueError("SM120 fast INT8 head requires untied embeddings")
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("SM120 fast profile requires a CUDA SM120 GPU")
    if torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count < 188:
        raise ValueError("SM120 fast HC requires the PRO6000 resident-grid geometry (at least 188 SMs)")
    return True


def validate_sm120_profile_args(args: Any) -> None:
    if not bool(getattr(args, "qwen_exo_sm120_fast", False)):
        return
    if not args.enable_qwen_exo:
        raise ValueError("SM120 fast profile requires QWEN-EXO state isolation")
    for name in ("tp_size", "pp_size", "dp_size", "ep_size", "moe_dp_size", "attn_cp_size", "dcp_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"SM120 fast profile requires {name}=1")
    if args.quantization != "modelopt_mixed" or args.moe_runner_backend != "marlin":
        raise ValueError("SM120 fast profile requires ModelOpt mixed weights and Marlin experts")
    if _mtp_enabled():
        if str(args.speculative_algorithm).upper() != "EAGLE":
            raise ValueError("SM120 fast profile requires native EAGLE MTP")
        if (args.speculative_num_steps, args.speculative_eagle_topk, args.speculative_num_draft_tokens) != (3, 1, 4):
            raise ValueError("SM120 fast profile requires EAGLE steps=3, topk=1, verify width=4")
        if not args.speculative_use_rejection_sampling:
            raise ValueError("SM120 fast profile requires exact rejection sampling")
        if (args.speculative_accept_threshold_single, args.speculative_accept_threshold_acc) != (1.0, 1.0):
            raise ValueError("Exact rejection sampling requires both accept thresholds to be 1")
    else:
        if any(getattr(args, name, None) is not None for name in (
            "speculative_algorithm", "speculative_draft_model_path", "speculative_num_steps",
            "speculative_eagle_topk", "speculative_num_draft_tokens", "speculative_token_map",
        )) or bool(getattr(args, "speculative_use_rejection_sampling", False)):
            raise ValueError("SM120 MTP is disabled but speculative decoding arguments remain")
    if bool(getattr(args, "enable_lora", False)):
        raise ValueError("SM120 fast profile does not support runtime LoRA")
    if bool(getattr(args, "qwen_exo_moe_cpu_offload", False)):
        raise ValueError("SM120 fast profile requires resident GPU experts")
    if bool(getattr(args, "enable_fp32_lm_head", False)):
        raise ValueError("SM120 fast profile requires BF16 LM-head computation")
    if getattr(args, "dtype", "bfloat16") not in {"bfloat16", "auto"}:
        raise ValueError("SM120 fast profile requires BF16 target activations")
