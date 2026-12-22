"""Exercise the standalone packer entry point without a model or GPU."""

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class LocalIqPackTest(unittest.TestCase):
    def test_standalone_packer_reaches_model_validation(self):
        script = Path(__file__).resolve().parents[3] / "local/terminal/tools/iq_pack.py"
        with tempfile.TemporaryDirectory() as work:
            # A valid GGUF v3 header with no tensors or metadata.
            (Path(work) / "empty.gguf").write_bytes(struct.pack("<4sIQQ8x", b"GGUF", 3, 0, 0))
            result = subprocess.run(
                [sys.executable, "-I", str(script), "--gguf", "empty.gguf", "--out", "pack"],
                cwd=work,
                env={**os.environ, "STRATA_EXIT_WITH_PARENT": "1"},
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("no expert tensors", result.stdout, result.stderr)
