#!/usr/bin/env python3
"""Derive an isolated SM121 dense/head INT8 view of a validated native-LoRA profile."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from qwen_exo_booster.fingerprint import ModelIdentity
from qwen_exo_booster.sm120_profile import SM120_PROFILE_KEY
from qwen_exo_booster.sm121_dense_profile import (
    SM121_DENSE_PROFILE_KEY, SM121_DENSE_PROFILE_MARKER,
    sm121_dense_profile_enabled, validate_sm121_dense_profile_config,
)

_METADATA = (
    "model.safetensors.index.json", "generation_config.json", "hf_quant_config.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json",
    "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
    "native-ple.json", "download-manifest.json", "recovered-mtp-receipt.json",
    "native-ple-profile-receipt.json",
)


def build_profile(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f"Refusing existing profile destination: {output}")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    validate_sm121_dense_profile_config(config)
    if sm121_dense_profile_enabled(config):
        raise ValueError("Source is already an SM121 dense profile")
    if any(SM120_PROFILE_KEY in item for item in (config, config.get("text_config", {}))):
        raise ValueError("SM121 dense profile cannot inherit an SM120 fast marker")
    from qwen_exo_booster.native_mid_lora_serving import load_manifest

    # This is the complete CPU integrity gate: original config/index identities,
    # original hardlinked shards, absolute adapter binding and all adapter tensors.
    manifest = load_manifest(source)
    if manifest is None:
        raise ValueError("SM121 dense profile requires a validated native LoRA source")
    del manifest
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    filenames = set(index["weight_map"].values())
    for name in filenames:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not (source / relative).is_file():
            raise ValueError(f"Invalid or incomplete indexed checkpoint shard: {name}")
    config[SM121_DENSE_PROFILE_KEY] = dict(SM121_DENSE_PROFILE_MARKER)
    config["text_config"][SM121_DENSE_PROFILE_KEY] = dict(SM121_DENSE_PROFILE_MARKER)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".", dir=output.parent))
    try:
        for name in sorted(filenames | {name for name in _METADATA if (source / name).is_file()}):
            destination = temporary / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if name in filenames:
                os.link(source / name, destination)
                if not destination.samefile(source / name):
                    raise ValueError(f"Checkpoint shard hardlink identity lost: {name}")
            else:
                shutil.copyfile(source / name, destination)
        (temporary / "config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        source_identity = ModelIdentity.from_path(source)
        identity = ModelIdentity.from_path(temporary)
        if identity.fingerprint == source_identity.fingerprint:
            raise ValueError("SM121 dense profile must have an independent fingerprint")
        receipt = {
            "schema": 1, "source_model_fingerprint": source_identity.fingerprint,
            "model_fingerprint": identity.fingerprint,
            "profile": dict(SM121_DENSE_PROFILE_MARKER),
            "linked_weight_files": len(filenames), "checkpoint_weights_modified": False,
            "native_lora_binding": config["qwen_exo_native_mid_lora"],
            "draft_vocab_map_inherited": False,
        }
        (temporary / "sm121-dense-profile-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    receipt = build_profile(args.source, args.output)
    print(json.dumps({"profile": str(args.output.resolve()), **receipt}, sort_keys=True))


if __name__ == "__main__":
    main()
