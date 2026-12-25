#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from typing import NoReturn

import torch

# Defaults describe the reference rig: exactly two SM89 GPUs with at least
# 48 GB each, built against CUDA 12.6.  Each expectation can be relaxed for
# other rigs through the QWEN_EXO_EXPECT_* / QWEN_EXO_MIN_* environment
# variables; leaving them unset keeps the strict reference behaviour.
EXPECTED_TORCH_CUDA = "12.6"
MIN_DEVICE_MEMORY_BYTES = 48_000_000_000
EXPECTED_GPU_COUNT = 2
EXPECTED_CAPABILITY = "8.9"

_MEMORY_SUFFIXES = (
    ("GIB", 1024**3),
    ("MIB", 1024**2),
    ("KIB", 1024),
    ("GB", 1000**3),
    ("MB", 1000**2),
    ("KB", 1000),
)


def _fail(name: str, raw: str) -> NoReturn:
    raise SystemExit(f"invalid {name}={raw!r}")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw.replace("_", ""))
    except ValueError:
        _fail(name, raw)
    if value < 1:
        _fail(name, raw)
    return value


def _env_bytes(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    text = raw.replace("_", "").upper()
    factor = 1
    for suffix, scale in _MEMORY_SUFFIXES:
        if text.endswith(suffix):
            factor = scale
            text = text[: -len(suffix)]
            break
    try:
        value = int(text)
    except ValueError:
        _fail(name, raw)
    if value < 0:
        _fail(name, raw)
    return value * factor


def _env_list(name: str, default: str) -> list[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return [default]
    items = [item.strip() for item in raw.split(",") if item.strip()]
    if not items:
        _fail(name, raw)
    return items


def _parse_capability(text: str, name: str) -> tuple[int, int]:
    raw = text
    value = text.strip().lower()
    if value.startswith("sm"):
        value = value[2:]
    if "." in value:
        major, _, minor = value.partition(".")
    elif len(value) >= 2:
        major, minor = value[:-1], value[-1:]
    else:
        _fail(name, raw)
    if not major.isdecimal() or not minor.isdecimal():
        _fail(name, raw)
    return int(major), int(minor)


def main() -> int:
    expected_gpu_count = _env_int("QWEN_EXO_EXPECT_GPU_COUNT", EXPECTED_GPU_COUNT)
    expected_cuda = _env_list("QWEN_EXO_EXPECT_TORCH_CUDA", EXPECTED_TORCH_CUDA)
    expected_capabilities = [
        _parse_capability(item, "QWEN_EXO_EXPECT_CUDA_CAPABILITY")
        for item in _env_list("QWEN_EXO_EXPECT_CUDA_CAPABILITY", EXPECTED_CAPABILITY)
    ]
    min_device_memory = _env_bytes(
        "QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", MIN_DEVICE_MEMORY_BYTES
    )

    report = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "expected": {
            "gpu_count": expected_gpu_count,
            "torch_cuda": expected_cuda,
            "capabilities": [list(item) for item in expected_capabilities],
            "min_device_memory_bytes": min_device_memory,
        },
        "devices": [],
    }
    errors = []

    if not torch.cuda.is_available():
        errors.append("CUDA is unavailable")
    if torch.cuda.device_count() != expected_gpu_count:
        errors.append(
            f"expected exactly {expected_gpu_count} GPUs, found "
            f"{torch.cuda.device_count()} (override with QWEN_EXO_EXPECT_GPU_COUNT)"
        )
    found_cuda = str(torch.version.cuda or "")
    if found_cuda not in expected_cuda:
        errors.append(
            f"expected CUDA {' or '.join(expected_cuda)}, found {torch.version.cuda!r} "
            "(override with QWEN_EXO_EXPECT_TORCH_CUDA)"
        )

    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        capability = torch.cuda.get_device_capability(index)
        device_report = {
            "index": index,
            "name": properties.name,
            "total_memory": properties.total_memory,
            "capability": list(capability),
            "bf16_supported": torch.cuda.is_bf16_supported(index),
        }
        report["devices"].append(device_report)
        if tuple(capability) not in expected_capabilities:
            expected = " or ".join(
                f"SM{major}{minor}" for major, minor in expected_capabilities
            )
            errors.append(
                f"GPU {index} expected {expected}, found "
                f"SM{capability[0]}{capability[1]} (override with "
                "QWEN_EXO_EXPECT_CUDA_CAPABILITY)"
            )
        if not device_report["bf16_supported"]:
            errors.append(f"GPU {index} does not support BF16")
        if properties.total_memory < min_device_memory:
            errors.append(
                f"GPU {index} requires at least {min_device_memory} bytes, "
                f"found {properties.total_memory} (override with "
                "QWEN_EXO_MIN_DEVICE_MEMORY_BYTES)"
            )

        if torch.cuda.is_available():
            device = torch.device("cuda", index)
            left = torch.arange(4096, dtype=torch.bfloat16, device=device).reshape(
                64, 64
            )
            result = left @ left.T
            if not torch.isfinite(result.float()).all().item():
                errors.append(f"GPU {index} BF16 matmul returned non-finite values")
            del left, result

    report["ok"] = not errors
    report["errors"] = errors
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
