"""Exercise the Local CUDA expert cache planner without weights or a GPU."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(REPO / "scripts/qwen_exo"), *sys.path]):
    import launch_local


class LocalExpertRamTest(unittest.TestCase):
    def plan(self, total, available, budget=None, *, ple=False, low=False):
        flags = ["--model-path", "base.gguf", "--context-length", "65536"]
        flags += ["--lora", "adapter.qxl", "--kv-resident", "4096"]
        if budget is not None:
            flags += ["--ram-budget-gib", str(budget)]
        if ple:
            flags += ["--ple-dir", "ple"]
        if low:
            flags += ["--low-resource"]
        opts = launch_local.parser().parse_args(flags)
        opts.draft_args = []
        gib = launch_local.GIB
        memory = SimpleNamespace(total=total * gib, available=int(available * gib))
        model = SimpleNamespace(
            context=65536, expert_bytes=47 * gib, dense_bytes=gib, repack=False
        )
        pack = SimpleNamespace(folder=Path("pack"), native="base", ple="ple", metal=False)
        adapter = SimpleNamespace(path=opts.lora, routed_bytes=4800 << 20, digest="test")
        # Use a fixed Windows memory snapshot independent of the CI host or cgroup.
        with mock.patch.object(sys, "platform", "win32"), mock.patch.object(
            launch_local, "_available_ram", return_value=memory.available
        ):
            args, _, mode, kv = launch_local.runtime_options(
                opts, model, pack, memory, 16 * gib, adapter
            )
        self.assertEqual(kv["window"], 4096)
        self.assertEqual("--ple-rowscale" in args, ple)
        self.assertNotIn("--ram-budget-gib", args)
        self.assertEqual("--ssd-experts" in args, mode == "cuda-ssd")
        self.assertEqual("--resident-budget-gib" in args, mode == "cuda-tiered")
        return mode, args

    def test_auto_matches_default_for_both_ple_sources(self):
        for ple in (False, True):
            for total, free, expected in (
                (32, 17, "cuda-ssd"),
                (32, 23, "cuda-tiered"),
                (64, 55, "cuda-tiered"),
                (96, 50, "cuda-tiered"),
                (96, 87, "cuda-resident"),
            ):
                with self.subTest(ple=ple, total=total, free=free):
                    plan = self.plan(total, free, "auto", ple=ple)
                    self.assertEqual(plan, self.plan(total, free, ple=ple))
                    self.assertEqual(plan[0], expected)

    def test_caps_respect_adapter_kv_and_system_headroom(self):
        for budget, limit in (("auto", "6"), (32, "6"), (3, "3")):
            with self.subTest(budget=budget):
                mode, args = self.plan(32, 23, budget)
                self.assertEqual(mode, "cuda-tiered")
                self.assertEqual(args[args.index("--resident-budget-gib") + 1], limit)
        self.assertEqual(self.plan(96, 87, 0)[0], "cuda-ssd")
        self.assertEqual(self.plan(96, 87, "auto", low=True)[0], "cuda-tiered")

    def test_invalid_budgets(self):
        for value in ("-1", "1.5", "auto:6"):
            with self.subTest(value=value):
                with mock.patch.object(sys, "stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        self.plan(32, 23, value)
                self.assertEqual(error.exception.code, 2)
