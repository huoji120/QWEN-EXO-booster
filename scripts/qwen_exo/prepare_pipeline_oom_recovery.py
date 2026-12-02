"""CPU-only, hash-bound OOM recovery without data reset or optimizer updates.

Only query chunks and an explicit tail-layer contraction may change. Reduced
coverage is recorded; removed weights remain in the immutable parent checkpoint.
Chunk changes are not claimed numerically equivalent to the previous execution.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path

import torch

from qwen_exo_booster import native_pipeline_checkpoint as cp
import prepare_expanded_pipeline_layers as expansion

SCHEMA = "native-pipeline-oom-recovery-v1"
LAST_LAYERS = (31, 35, 39, 43, 47)
QUERY_CHUNKS = (128, 64, 32)
AGE_MAPS = ("parameter_step_offsets", "parameter_birth_steps", "parameter_inactive_steps")


def _options(manifest, query_chunk_size, last_layer):
    config = manifest["adapter_metadata"]["config"]
    training = manifest["training"]
    cp._require(config == training["config"], "Parent training/adapter config mismatch")
    old_last = config.get("last_layer")
    old_chunk = training.get("context_query_chunk_size")
    cp._require(config.get("first_layer") == 16 and type(old_last) is int and old_last in LAST_LAYERS,
                "Unsupported parent layer range")
    cp._require(type(last_layer) is int and last_layer in LAST_LAYERS and last_layer <= old_last,
                "Layer expansion or unsupported range forbidden")
    cp._require(type(old_chunk) is int and old_chunk in QUERY_CHUNKS
                and training.get("execution_memory_policy", {}).get("query_chunk_size") == old_chunk,
                "Parent query chunk policies missing or inconsistent")
    cp._require(type(query_chunk_size) is int and query_chunk_size in QUERY_CHUNKS
                and query_chunk_size <= old_chunk, "Query chunk increase or unsupported size forbidden")
    cp._require((last_layer, query_chunk_size) != (old_last, old_chunk), "Recovery must change a memory limit")
    return old_last, old_chunk


def _metadata(manifest, profile, last_layer):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    from qwen_exo_booster.native_context_model import _context_adapter_shapes
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity

    metadata = copy.deepcopy(manifest["adapter_metadata"])
    original = metadata["config"]
    required = dict(first_layer=16, rank=32, alpha=16, routed_rank=4, routed_alpha=8,
                    attention_rank=16, attention_alpha=16,
                    target_modules=["gate_proj", "up_proj", "down_proj"])
    cp._require(all(original.get(key) == value for key, value in required.items()), "Unsupported parent geometry")
    profile = Path(profile).resolve()
    raw = json.loads((profile / "config.json").read_text(encoding="utf-8"))["text_config"]
    cp._require(NativePLEIdentity.from_profile(profile).to_dict() == metadata["identity"],
                "Parent model identity differs from actual profile")
    values = {**original, "target_modules": tuple(original["target_modules"])}
    old_config = MidLoraConfig(**values)
    old_shapes = {name: list(shape) for name, shape in _context_adapter_shapes(old_config, raw).items()}
    expansion._same(metadata["shapes"], old_shapes, "parent canonical shapes")
    cp._require(metadata["targets"] == _targets(old_config, 512, raw["layer_types"])
                and manifest["global_parameter_names"] == list(old_shapes), "Parent canonical target order mismatch")
    values["last_layer"] = last_layer
    config = MidLoraConfig(**values)
    shapes = {name: list(shape) for name, shape in _context_adapter_shapes(config, raw).items()}
    targets = _targets(config, 512, raw["layer_types"])
    cp._require(list(shapes) == [target + suffix for target in targets for suffix in (".lora_A", ".lora_B")],
                "Recovery geometry is not canonical")
    cp._require(all(name in old_shapes and old_shapes[name] == shape for name, shape in shapes.items()),
                "Recovery introduced a parameter or changed a shape")
    metadata.update(config=config.to_dict(), targets=targets, shapes=shapes)
    cp._validate_metadata(metadata, list(shapes))
    return metadata


def _contract(manifest, metadata, query_chunk_size):
    names = [target + suffix for target in metadata["targets"] for suffix in (".lora_A", ".lora_B")]
    retained = set(names)
    cp._require(retained <= set(manifest["global_parameter_names"]), "Recovery introduced parameters")
    for rank, owned in enumerate(manifest["rank_parameter_names"]):
        cp._require(owned == [name for name in manifest["global_parameter_names"] if expansion._owner(name) == rank],
                    "Parent ownership differs from cyclic layer blocks")
    progress = copy.deepcopy(manifest["progress"])
    for key in AGE_MAPS:
        progress[key] = {name: value for name, value in progress[key].items() if name in retained}
    training = copy.deepcopy(manifest["training"])
    training["config"] = copy.deepcopy(metadata["config"])
    training["context_query_chunk_size"] = query_chunk_size
    training["execution_memory_policy"]["query_chunk_size"] = query_chunk_size
    groups = copy.deepcopy(manifest["global_optimizer_groups"])
    groups[0]["params"] = list(range(len(names)))
    cp._validate_progress(progress, names, training)
    cp._validate_groups(groups, names, training)
    return names, progress, training, groups


def _owner_payload(parent, manifest, metadata, contract):
    names, progress, training, groups = contract
    rank = parent["rank"]
    owned = [name for name in names if expansion._owner(name) == rank]
    old_ids = cp._validate_groups(manifest["global_optimizer_groups"], manifest["global_parameter_names"], manifest["training"])
    ids = dict(zip(names, groups[0]["params"]))
    local = copy.deepcopy(groups)
    local[0]["params"] = [ids[name] for name in owned]
    result = {"schema": cp.SHARD_SCHEMA, "rank": rank, "world_size": 4,
              "source": dict(parent["source"]), "adapter_metadata": metadata,
              "global_parameter_names": names, "global_optimizer_groups": groups,
              "parameter_names": owned, "progress": progress, "training": training,
              "rng": parent["rng"], "adapter": {name: parent["adapter"][name] for name in owned},
              "optimizer": {"state": {ids[name]: parent["optimizer"]["state"][old_ids[name]] for name in owned},
                            "param_groups": local}}
    cp._validate_shard(result)
    return result


def _migration_source():
    from qwen_exo_booster import native_context_model
    paths = (Path(__file__), Path(expansion.__file__), Path(cp.__file__), Path(native_context_model.__file__))
    return {path.name: cp._sha256(path) for path in paths}


def _receipt_fields(parent_directory, parent_sha, old, metadata, query_chunk_size):
    names = set(metadata["shapes"])
    removed = [name for name in old["global_parameter_names"] if name not in names]
    return {"schema": SCHEMA,
            "parent": {"directory": str(Path(parent_directory).resolve()), "complete_sha256": parent_sha,
                       "shards": old["shards"], "source": old["source"]},
            "first_layer": 16, "last_layer": metadata["config"]["last_layer"],
            "old_last_layer": old["adapter_metadata"]["config"]["last_layer"],
            "query_chunk_size": query_chunk_size, "old_query_chunk_size": old["training"]["context_query_chunk_size"],
            "retained_parameters": len(names), "removed_parameters": len(removed), "total_parameters": len(names),
            "removed_names_sha256": hashlib.sha256(json.dumps(removed, separators=(",", ":")).encode()).hexdigest(),
            "removed_names_encoding": "canonical parent order, compact JSON UTF-8 array",
            "removed_weights_archive": str(Path(parent_directory).resolve()),
            "migration_source": _migration_source(), "training_started": False, "gpu_validated": False,
            "numerical_parity_claimed": False,
            **{key: old["progress"][key] for key in ("optimizer_step", "optimizer_session_step", "next_sample_index")}}


def _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, receipt, query_chunk_size, last_layer):
    old, before = expansion._read_committed(checkpoint_directory, checkpoint_sha256)
    _options(old, query_chunk_size, last_layer)
    metadata = _metadata(old, profile, last_layer)
    contract = _contract(old, metadata, query_chunk_size)
    names, progress, training, groups = contract
    fields = _receipt_fields(checkpoint_directory, checkpoint_sha256, old, metadata, query_chunk_size)
    cp._require(set(receipt) in (set(fields) | {"adapter", "training_state", "distributed_checkpoint"},
                                set(fields) | {"adapter", "training_state", "distributed_checkpoint", "verification"}),
                "Invalid recovery receipt fields")
    for key, value in fields.items():
        expansion._same(receipt[key], value, "receipt/" + key)
    output = Path(output).resolve()
    for key, filename in (("adapter", "initial.safetensors"), ("training_state", "initial.training.pt")):
        cp._require(receipt[key]["path"] == str(output / filename), "Unexpected binding pair path")
    directory = output / "distributed" / f"step-{old['progress']['optimizer_step']:06d}"
    cp._require(receipt["distributed_checkpoint"]["directory"] == str(directory), "Unexpected destination directory")
    new, after = expansion._read_committed(directory, receipt["distributed_checkpoint"]["complete_sha256"])
    for key, value in (("adapter_metadata", metadata), ("global_parameter_names", names),
                       ("global_optimizer_groups", groups), ("progress", progress), ("training", training)):
        expansion._same(new[key], value, key)
    old_ids = cp._validate_groups(old["global_optimizer_groups"], old["global_parameter_names"], old["training"])
    ids = dict(zip(names, groups[0]["params"]))
    for rank, (parent, child) in enumerate(zip(before, after)):
        cp._require(child["parameter_names"] == [name for name in names if expansion._owner(name) == rank], "Owner changed")
        expansion._same(child["rng"], parent["rng"], "rank RNG")
        for name in child["parameter_names"]:
            expansion._same(child["adapter"][name], parent["adapter"][name], name)
            expansion._same(child["optimizer"]["state"][ids[name]], parent["optimizer"]["state"][old_ids[name]], name + "/Adam")
    expansion._verify_pair(output, new, after, receipt["adapter"]["sha256"], receipt["training_state"]["sha256"])
    return {"verified": True, "retained_tensors_bitwise": True, "retained_adam_bitwise": True,
            "retained_ages_identical": True, "rank_rng_bitwise": True, "progress_preserved": True,
            "pair_verified": True, "retained_parameters": len(names), "total_parameters": len(names),
            "removed_parameters": len(old["global_parameter_names"]) - len(names)}


def verify(checkpoint_directory, checkpoint_sha256, profile, output, query_chunk_size, last_layer):
    cp._require(not torch.cuda.is_initialized(), "Recovery requires uninitialized CUDA")
    receipt = json.loads((Path(output) / "migration-receipt.json").read_text(encoding="utf-8"))
    report = _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, receipt, query_chunk_size, last_layer)
    expansion._same(receipt.get("verification"), report, "published verification")
    return report


def prepare(checkpoint_directory, checkpoint_sha256, profile, output, query_chunk_size, last_layer):
    cp._require(not torch.cuda.is_initialized(), "Recovery requires uninitialized CUDA")
    output = Path(output).expanduser().resolve()
    parent_directory = Path(checkpoint_directory).resolve()
    cp._require(not output.is_relative_to(Path(__file__).resolve().parents[2]), "Private output must be outside source tree")
    cp._require(not output.is_relative_to(parent_directory), "Recovery output must not mutate parent directory")
    cp._require(not output.exists(), "Refusing to overwrite or resume recovery output")
    old, before = expansion._read_committed(parent_directory, checkpoint_sha256)
    _options(old, query_chunk_size, last_layer)
    metadata = _metadata(old, profile, last_layer)
    contract = _contract(old, metadata, query_chunk_size)
    fields = _receipt_fields(parent_directory, checkpoint_sha256, old, metadata, query_chunk_size)
    output.mkdir(parents=True, exist_ok=False)
    staged = output / ".building"
    staged.mkdir()
    for parent in before:
        payload = _owner_payload(parent, old, metadata, contract)
        cp._durable_write(staged / f"rank-{parent['rank']:05d}.pt", lambda stream: torch.save(payload, stream))
    cp.publish_checkpoint(staged, 4)
    adapter = cp.reassemble_adapter(staged, output / "initial.safetensors")
    new, payloads = cp._committed(staged)
    binding = {"schema": cp._SOURCE_SCHEMA, "adapter_path": adapter["path"], "adapter_sha256": adapter["sha256"],
               "parameter_names": new["global_parameter_names"], "progress": new["progress"],
               "training": new["training"], "rng": payloads[0]["rng"],
               "optimizer": {"param_groups": new["global_optimizer_groups"],
                             "state": {key: value for item in payloads for key, value in item["optimizer"]["state"].items()}}}
    state_path = output / "initial.training.pt"
    state_receipt = cp._durable_write(state_path, lambda stream: torch.save(binding, stream))
    source = {"adapter_path": str(output / "initial.safetensors"), "state_path": str(state_path),
              "adapter_sha256": adapter["sha256"], "state_sha256": state_receipt["sha256"]}
    destination = output / "distributed" / f"step-{old['progress']['optimizer_step']:06d}"
    destination.mkdir(parents=True)
    for payload in payloads:
        payload["source"] = source
        cp._durable_write(destination / f"rank-{payload['rank']:05d}.pt", lambda stream: torch.save(payload, stream))
    published = cp.publish_checkpoint(destination, 4)
    receipt = {**fields, "adapter": {"path": source["adapter_path"], "sha256": source["adapter_sha256"]},
               "training_state": {"path": source["state_path"], "sha256": source["state_sha256"]},
               "distributed_checkpoint": {"directory": str(destination), "complete_sha256": published["sha256"]}}
    del binding, payloads, payload, before, parent
    gc.collect()
    # No recovery receipt is published unless a fresh file-based validation passes.
    receipt["verification"] = _verify_files(parent_directory, checkpoint_sha256, profile, output, receipt, query_chunk_size, last_layer)
    for rank in range(4):
        (staged / f"rank-{rank:05d}.pt").unlink()
    (staged / "COMPLETE.json").unlink()
    staged.rmdir()
    cp._durable_write(output / "migration-receipt.json", lambda stream: stream.write(json.dumps(receipt, sort_keys=True).encode()))
    cp._sync_directory(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-directory", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--query-chunk-size", type=int, choices=QUERY_CHUNKS, required=True)
    parser.add_argument("--last-layer", type=int, choices=LAST_LAYERS, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    action = verify if args.verify_only else prepare
    print(json.dumps(action(args.checkpoint_directory, args.checkpoint_sha256, args.profile, args.output,
                            args.query_chunk_size, args.last_layer), sort_keys=True))


if __name__ == "__main__":
    main()
