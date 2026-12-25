#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path

BASIC_MODULES = (
    "qwen_exo_booster",
    "qwen_exo_booster.runtime",
    "sglang",
)
FULL_MODULES = BASIC_MODULES + (
    "sglang.srt.server_args",
    "sglang.srt.entrypoints.http_server",
    "sglang.srt.entrypoints.openai.serving_responses",
    "sglang.srt.managers.scheduler",
    "sglang.srt.managers.scheduler_components.batch_result_processor",
    "sglang.srt.model_executor.forward_batch_info",
    "sglang.srt.layers.attention.vision",
    "sglang.srt.models.qwen3_5",
    "sglang.srt.models.qwen3_vl",
)
# The container overlay.  A native (non-container) install loads the same
# reviewed tree from the repository checkout, so QWEN_EXO_SOURCE_ROOT can name
# that tree instead; leaving it unset keeps the container expectation.
REVIEWED_SOURCE_ROOT = "/sgl-workspace/sglang"
SOURCE_ROOT_ENV = "QWEN_EXO_SOURCE_ROOT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the reviewed source overlay")
    parser.add_argument(
        "--basic",
        action="store_true",
        help="Skip GPU-driver-dependent SGLang modules during image build",
    )
    return parser.parse_args()


def reviewed_source_roots() -> list[Path]:
    raw = os.environ.get(SOURCE_ROOT_ENV, "").strip()
    if not raw:
        return [Path(REVIEWED_SOURCE_ROOT)]
    entries = [entry.strip() for entry in raw.split(os.pathsep) if entry.strip()]
    if not entries:
        raise RuntimeError(f"{SOURCE_ROOT_ENV}={raw!r} does not name a source root")
    return [Path(entry).resolve() for entry in entries]


def main() -> int:
    args = parse_args()
    modules = BASIC_MODULES if args.basic else FULL_MODULES
    imported = {name: importlib.import_module(name) for name in modules}
    source = Path(imported["sglang"].__file__).resolve()
    roots = reviewed_source_roots()
    if not any(root in source.parents for root in roots):
        raise RuntimeError(
            "SGLang did not load from the reviewed overlay: "
            f"{source} is not under {' or '.join(str(root) for root in roots)} "
            f"(override with {SOURCE_ROOT_ENV})"
        )

    import torch

    report = {
        "ok": True,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "sglang_source": str(source),
        "reviewed_source_roots": [str(root) for root in roots],
        "mode": "basic" if args.basic else "full",
        "modules": list(imported),
    }
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
