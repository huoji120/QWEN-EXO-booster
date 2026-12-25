"""Check Local prefill choices without loading a model or probing a GPU."""

import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(REPO / "scripts/qwen_exo"), *sys.path]):
    import launch_local


class LocalPrefillTest(unittest.TestCase):
    def cuda_chunk(self, *flags, qxl=True):
        base = ["--model-path", "base.gguf", "--context-length", "65536"]
        opts = launch_local.parser().parse_args(
            [*base, "--ram-budget-gib", "0", "--kv-offload", "off", *flags]
        )
        opts.draft_args = []
        gib = launch_local.GIB
        memory = SimpleNamespace(total=32 * gib, available=24 * gib)
        model = SimpleNamespace(context=65536, expert_bytes=47 * gib, repack=False)
        pack = SimpleNamespace(folder=Path("pack"), native="native", ple="ple", metal=False)
        adapter = SimpleNamespace(path="adapter.qxl", routed_bytes=4800 << 20) if qxl else None
        with mock.patch.object(launch_local, "_host_budget", return_value=(6 * gib, 14 * gib)):
            args, _, _, _ = launch_local.runtime_options(
                opts, model, pack, memory, 16 * gib, adapter
            )
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(args.count("--prefill"), 1)
        return args[args.index("--prefill") + 1]

    def test_defaults_on_small_host(self):
        self.assertEqual(self.cuda_chunk(), "auto:8192")
        self.assertEqual(self.cuda_chunk("--low-resource"), "1024")
        self.assertEqual(self.cuda_chunk(qxl=False), "auto:4096")
        self.assertEqual(self.cuda_chunk("--low-resource", qxl=False), "auto:1024")

    def test_explicit_ceiling_preserves_context(self):
        for ceiling in ("auto:8192", "auto:16384"):
            with self.subTest(ceiling=ceiling):
                self.assertEqual(self.cuda_chunk("--prefill", ceiling), ceiling)
                self.assertEqual(
                    self.cuda_chunk("--low-resource", "--prefill", ceiling), ceiling
                )
                self.assertEqual(
                    self.cuda_chunk("--prefill", ceiling, qxl=False), ceiling
                )

    def test_reject_fixed_chunk(self):
        argv = ["--model-path", "base.gguf", "--prefill", "16384"]
        with mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(
            SystemExit
        ) as error:
            launch_local.parser().parse_args(argv)
        self.assertEqual(error.exception.code, 2)

    def test_reject_metal_override_before_model_inspection(self):
        argv = ["launch_local.py", "--model-path", "base.gguf", "--prefill", "auto:16384"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
            launch_local, "backend", return_value="metal"
        ):
            with self.assertRaisesRegex(ValueError, "--prefill requires CUDA"):
                launch_local.main()
