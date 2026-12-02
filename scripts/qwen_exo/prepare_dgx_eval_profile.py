"""Export a verified distributed checkpoint into an isolated serving profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from qwen_exo_booster.native_pipeline_checkpoint import reassemble_adapter
    from qwen_exo_booster.native_mid_lora_serving import load_manifest
    base, output = args.base.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Refusing to overwrite an evaluation profile")
    output.mkdir(parents=True, mode=0o700)
    index = json.loads((base / "model.safetensors.index.json").read_text())
    shard_names = set(index["weight_map"].values())
    for name in shard_names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe indexed shard path")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(base / relative, destination)
    for source in base.iterdir():
        if source.is_file() and source.name not in shard_names and source.name != "config.json":
            shutil.copyfile(source, output / source.name)
    (output / "adapter").mkdir()
    receipt = reassemble_adapter(args.checkpoint, output / "adapter/native.safetensors")
    config = json.loads((base / "config.json").read_text())
    binding = dict(json.loads((args.template / "config.json").read_text())["qwen_exo_native_mid_lora"])
    binding.update(name=f"dgx-eval-step{receipt['optimizer_step']}",
                   adapter_path=receipt["path"], adapter_sha256=receipt["sha256"], base_profile=str(base))
    if digest(base / "config.json") != binding["base_config_sha256"]:
        raise ValueError("Original training base config changed")
    if digest(base / "model.safetensors.index.json") != binding["base_index_sha256"]:
        raise ValueError("Original training base index changed")
    config["qwen_exo_native_mid_lora"] = binding
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    manifest = load_manifest(output)
    if manifest is None or manifest.adapter_sha256 != receipt["sha256"]:
        raise ValueError("Exported native adapter was not accepted")
    receipt.update(profile=str(output), checkpoint=str(args.checkpoint),
                   checkpoint_sha256=digest(args.checkpoint / "COMPLETE.json"),
                   attention_rank=manifest.attention_rank, trained_targets=len(manifest.targets))
    (output / "evaluation-export.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
