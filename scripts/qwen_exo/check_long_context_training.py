"""Run explicitly authorized, test-only full-context native LoRA capacity updates.

No model import, CUDA discovery, or memory allocation occurs for --help.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from qwen_exo_booster.native_long_context_training import main


if __name__ == "__main__":
    raise SystemExit(main())
