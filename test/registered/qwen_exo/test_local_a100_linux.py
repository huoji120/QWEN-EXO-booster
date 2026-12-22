"""Regression tests for Local CUDA Linux/A100 launcher and build adaptations."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[3]


def _load(name: str, rel: str):
    path = REPO / rel
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {spec.name: mod}):
        spec.loader.exec_module(mod)
    return mod


build_local = _load("qexo_build_local_test", "scripts/qwen_exo/build_local.py")
launch_local = _load("qexo_launch_local_test", "scripts/qwen_exo/launch_local.py")


class LocalLinuxA100AdaptationTest(unittest.TestCase):
    def test_tools_exit_with_parent_importable(self):
        tools_dir = str(REPO / "local/terminal/tools")
        with mock.patch.object(sys, "path", [tools_dir, *sys.path]):
            import exit_with_parent
            self.assertFalse(exit_with_parent.exit_with_parent({}))

    def test_build_local_linux_cuda_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ver in ("cuda-12.4", "cuda-12.8", "cuda"):
                nvcc = root / ver / "bin/nvcc"
                nvcc.parent.mkdir(parents=True)
                nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
            found = build_local._default_linux_cuda({}, root=root)
            self.assertEqual(found, root / "cuda-12.8")
            custom = root / "cuda-12.4"
            self.assertEqual(build_local._default_linux_cuda({"CUDA_HOME": str(custom)}, root=root), custom)

    def test_host_budget_uses_linux_cgroup_limits(self):
        gib = launch_local.GIB
        mem = SimpleNamespace(total=512 * gib, available=400 * gib)
        with mock.patch.object(launch_local.sys, "platform", "linux"), \
             mock.patch.object(launch_local, "_linux_cgroup_ram", return_value=(64 * gib, 50 * gib)):
            reserve, host = launch_local._host_budget(mem)
        self.assertEqual(reserve, 8 * gib)
        self.assertEqual(host, 50 * gib - 8 * gib - 4 * gib)

    def test_default_lora_cache_mib_scales_only_on_high_vram(self):
        gib = launch_local.GIB
        model = SimpleNamespace(expert_bytes=50_292_326_400, dense_bytes=1_538_035_200)
        kv = {"gpu_kv_payload_bytes": 415_236_096}
        fp32_adapter = SimpleNamespace(routed_bytes=4800 << 20)
        bf16_adapter = SimpleNamespace(routed_bytes=2400 << 20)

        # Consumer / 48 GB cards keep the original 256 MiB default (or 0 on tight/low_vram).
        for vram_gib in (16, 24, 32, 48):
            self.assertEqual(
                launch_local._default_lora_cache_mib(
                    vram_gib * gib, model, kv, fp32_adapter, tight=False, small=False, low_vram=False
                ),
                256,
            )
        self.assertEqual(
            launch_local._default_lora_cache_mib(
                80 * gib, model, kv, fp32_adapter, tight=True, small=False, low_vram=False
            ),
            0,
        )
        # 80 GiB A100 / H100 and 96 GiB PRO 6000 fit full FP32 / BF16 LoRA in HBM headroom.
        self.assertEqual(
            launch_local._default_lora_cache_mib(
                80 * gib, model, kv, fp32_adapter, tight=False, small=False, low_vram=False
            ),
            4800,
        )
        self.assertEqual(
            launch_local._default_lora_cache_mib(
                80 * gib, model, kv, bf16_adapter, tight=False, small=False, low_vram=False
            ),
            2400,
        )
        self.assertEqual(
            launch_local._default_lora_cache_mib(
                None, model, kv, fp32_adapter, tight=False, small=False, low_vram=False
            ),
            256,
        )


if __name__ == "__main__":
    unittest.main()
