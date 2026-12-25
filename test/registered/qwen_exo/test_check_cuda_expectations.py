"""Preflight expectation helpers accept overrides without changing defaults."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "scripts" / "qwen_exo" / "check_cuda.py"


def _load_check_cuda():
    spec = importlib.util.spec_from_file_location("qwen_exo_check_cuda", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_cuda = _load_check_cuda()

REFERENCE_ENV_VARS = (
    "QWEN_EXO_EXPECT_GPU_COUNT",
    "QWEN_EXO_EXPECT_TORCH_CUDA",
    "QWEN_EXO_EXPECT_CUDA_CAPABILITY",
    "QWEN_EXO_MIN_DEVICE_MEMORY_BYTES",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in REFERENCE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_reference_rig():
    assert check_cuda._env_int("QWEN_EXO_EXPECT_GPU_COUNT", check_cuda.EXPECTED_GPU_COUNT) == 2
    assert check_cuda._env_bytes(
        "QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", check_cuda.MIN_DEVICE_MEMORY_BYTES
    ) == 48_000_000_000
    assert check_cuda._env_list(
        "QWEN_EXO_EXPECT_TORCH_CUDA", check_cuda.EXPECTED_TORCH_CUDA
    ) == ["12.6"]
    assert check_cuda._parse_capability(
        check_cuda.EXPECTED_CAPABILITY, "QWEN_EXO_EXPECT_CUDA_CAPABILITY"
    ) == (8, 9)


def test_integer_override(monkeypatch):
    monkeypatch.setenv("QWEN_EXO_EXPECT_GPU_COUNT", "4")
    assert check_cuda._env_int("QWEN_EXO_EXPECT_GPU_COUNT", 2) == 4
    monkeypatch.setenv("QWEN_EXO_EXPECT_GPU_COUNT", "  ")
    assert check_cuda._env_int("QWEN_EXO_EXPECT_GPU_COUNT", 2) == 2


def test_memory_override_accepts_suffix(monkeypatch):
    monkeypatch.setenv("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", "23GiB")
    assert check_cuda._env_bytes("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", 1) == 23 * 1024**3
    monkeypatch.setenv("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", "24_000_000_000")
    assert check_cuda._env_bytes("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", 1) == 24_000_000_000


def test_list_override_accepts_commas(monkeypatch):
    monkeypatch.setenv("QWEN_EXO_EXPECT_TORCH_CUDA", "12.6,13.0")
    assert check_cuda._env_list("QWEN_EXO_EXPECT_TORCH_CUDA", "12.6") == ["12.6", "13.0"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("8.9", (8, 9)), ("sm86", (8, 6)), ("86", (8, 6)), ("10.0", (10, 0))],
)
def test_capability_formats(text, expected):
    assert check_cuda._parse_capability(text, "QWEN_EXO_EXPECT_CUDA_CAPABILITY") == expected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("QWEN_EXO_EXPECT_GPU_COUNT", "two"),
        ("QWEN_EXO_EXPECT_GPU_COUNT", "0"),
        ("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", "-1GiB"),
        ("QWEN_EXO_EXPECT_CUDA_CAPABILITY", "-8.6"),
        ("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", "lots"),
        ("QWEN_EXO_MIN_DEVICE_MEMORY_BYTES", "10TiB"),
        ("QWEN_EXO_EXPECT_CUDA_CAPABILITY", "sm"),
        ("QWEN_EXO_EXPECT_TORCH_CUDA", ",,"),
    ],
)
def test_invalid_values_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit):
        if name == "QWEN_EXO_EXPECT_GPU_COUNT":
            check_cuda._env_int(name, 2)
        elif name == "QWEN_EXO_MIN_DEVICE_MEMORY_BYTES":
            check_cuda._env_bytes(name, 1)
        elif name == "QWEN_EXO_EXPECT_CUDA_CAPABILITY":
            check_cuda._parse_capability(value, name)
        else:
            check_cuda._env_list(name, "12.6")
