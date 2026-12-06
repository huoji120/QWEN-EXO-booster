"""Exclusively prepare an offline rank4 -> rank8/16 independently aged routed adapter.

Requires an explicit COMPLETE digest and the original model profile. No discovery,
fallback to an older checkpoint, CUDA initialization, model execution, or training.
An interrupted output is diagnostic evidence, never a resumable migration.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
from pathlib import Path

import torch

from qwen_exo_booster import native_pipeline_checkpoint as cp
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, expand_routed_targets, routed_projection_seed, split_routed_target,
)

# Share the established durable pair/CPU mmap verification implementation, rather
# than introduce a second interpretation of the checkpoint publication contract.
_SPEC = importlib.util.spec_from_file_location(
    "_routed_rank_layer_migration", Path(__file__).with_name("prepare_expanded_pipeline_layers.py"))
_layers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_layers)
_owner = _layers._owner
_read_committed = _layers._read_committed
_same = _layers._same
_verify_pair = _layers._verify_pair
_expanded_contract = _layers._expanded_contract

SCHEMA = "native-pipeline-routed-rank-expansion-v1"
SEED_POLICY = "SHA256(native-pipeline-routed-rank-expansion-v1 NUL target UTF-8), first8 little modulo2**63"


def _expanded_metadata(manifest, profile, routed_rank):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    from qwen_exo_booster.native_context_model import _context_adapter_shapes
    from qwen_exo_booster.native_ple_checkpoint import IndexedCheckpoint
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity

    cp._require(type(routed_rank) is int and routed_rank in (8, 16), "Destination routed rank must be8 or16")
    metadata = copy.deepcopy(manifest["adapter_metadata"])
    original = metadata["config"]
    cp._require(metadata["schema"] == "native-mid-lora-attention-gdn-v6-fp32-block8",
                "Parent must be original rank4 v6, not a previously expanded candidate")
    cp._require(original == manifest["training"]["config"], "Parent training/adapter config mismatch")
    required = dict(first_layer=16, last_layer=47, rank=32, alpha=16,
                    routed_rank=4, routed_alpha=8, attention_rank=16, attention_alpha=16,
                    target_modules=["gate_proj", "up_proj", "down_proj"])
    cp._require(all(original.get(key) == value for key, value in required.items()), "Unsupported parent geometry")
    profile = Path(profile).resolve()
    raw = json.loads((profile / "config.json").read_text(encoding="utf-8"))["text_config"]
    cp._require(raw["num_hidden_layers"] == 48 and raw["num_experts"] == 512,
                "Migration requires actual48-layer/512-expert profile")
    cp._require(NativePLEIdentity.from_profile(profile).to_dict() == metadata["identity"],
                "Parent model identity differs from actual profile")
    old_config = MidLoraConfig(**{**original, "target_modules": tuple(original["target_modules"])})
    old_config.validate(48)
    cp._require(metadata["targets"] == _targets(old_config, 512, raw["layer_types"]),
                "Parent canonical target order mismatch")
    old_shapes = {name: list(shape) for name, shape in _context_adapter_shapes(old_config, raw).items()}
    cp._require(old_shapes == metadata["shapes"], "Parent geometry differs from actual profile")
    config = MidLoraConfig(**{**original, "target_modules": tuple(original["target_modules"]),
                              "routed_rank": routed_rank, "routed_alpha": routed_rank * 2})
    config.validate(48)
    targets = _targets(config, 512, raw["layer_types"])
    expected = [expanded for target in metadata["targets"] for expanded in
                (expand_routed_targets(target, routed_rank) if split_routed_target(target) else (target,))]
    cp._require(targets == expected, "Rank expansion changed base target order")
    shapes = {name: list(shape) for name, shape in _context_adapter_shapes(config, raw).items()}
    names = [target + suffix for target in targets for suffix in (".lora_A", ".lora_B")]
    cp._require(list(shapes) == names, "Expanded geometry is not in canonical target order")
    source = IndexedCheckpoint(profile)
    try:
        for target in metadata["targets"]:
            prefix = "model.language_model." + target[6:]
            info = source.metadata(prefix + ".weight")
            shape = source.linear_shape(prefix)
            a, b = shapes[target + ".lora_A"], shapes[target + ".lora_B"]
            cp._require(list(shape) == [b[0], a[1]], "Indexed projection geometry mismatch")
            cp._require(info["dtype"] in ({"U8", "BF16", "F16", "F32"} if ".mlp.experts." in target
                                         else {"BF16", "F16", "F32"}), "Unsupported projection dtype")
    finally:
        source.close()
    cp._require(len(manifest["global_parameter_names"]) == 98800
                and len(names) == {8: 197104, 16: 393712}[routed_rank], "Unexpected old/new adapter count")
    for name in manifest["global_parameter_names"]:
        cp._require(shapes[name] == metadata["shapes"][name], "Old adapter geometry changed")
    for rank, owned in enumerate(manifest["rank_parameter_names"]):
        cp._require(all(_owner(name) == rank for name in owned), "Parent ownership differs from cyclic layer blocks")
    metadata.update(schema=ROUTED_BLOCK_SCHEMA, config=config.to_dict(), targets=targets, shapes=shapes)
    cp._validate_metadata(metadata, names)
    cp._require(sum(math.prod(shape) for shape in old_shapes.values()) == 656379904
                and sum(math.prod(shape) for shape in shapes.values()) == {8: 1285525504, 16: 2543816704}[routed_rank],
                "Unexpected old/new scalar count")
    return metadata


def _safetensors_header_bytes(metadata):
    """Conservative serialized header size, without materializing tensor storage.

    Export stores default json.dumps metadata as a STRING inside compact JSON.
    ASCII escaping can only overestimate Rust's UTF8 representation. Include all
    descriptor commas and alignment; never bypass safetensors'100MB reader cap.
    """
    size = len(json.dumps({"__metadata__": {"native_mid_lora": json.dumps(metadata, sort_keys=True)}},
                          separators=(",", ":")).encode("utf-8"))
    # Rust may sort tensors differently. Maximum-width offsets bound every
    # serialization order without allocating a second full descriptor mapping.
    data_bytes = sum(math.prod(shape) * 4 for shape in metadata["shapes"].values())
    for target in metadata["targets"]:
        for suffix in (".lora_A", ".lora_B"):
            name = target + suffix
            shape = metadata["shapes"][name]
            descriptor = {name: {"dtype": "F32", "shape": shape, "data_offsets": [data_bytes, data_bytes]}}
            size += len(json.dumps(descriptor, separators=(",", ":")).encode("utf-8")) - 1
    return (size + 7) // 8 * 8


def _new_tensor(name, shape):
    value = torch.empty(shape, dtype=torch.float32, device="cpu")
    if name.endswith(".lora_B"):
        return value.zero_()
    generator = torch.Generator(device="cpu").manual_seed(routed_projection_seed(name.removesuffix(".lora_A")))
    torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
    return value


def _expand_owner(parent, manifest, metadata, contract):
    names, progress, training, groups = contract
    rank = parent["rank"]
    owned = [name for name in names if _owner(name) == rank]
    old_ids = cp._validate_groups(manifest["global_optimizer_groups"], manifest["global_parameter_names"], manifest["training"])
    ids = dict(zip(names, groups[0]["params"]))
    tensors, states = {}, {}
    template = next(iter(parent["optimizer"]["state"].values()))["step"]
    for name in owned:
        if name in parent["adapter"]:
            tensors[name] = parent["adapter"][name]
            states[ids[name]] = parent["optimizer"]["state"][old_ids[name]]
        else:
            value = _new_tensor(name, metadata["shapes"][name])
            tensors[name] = value
            states[ids[name]] = {"step": torch.zeros_like(template), "exp_avg": torch.zeros_like(value),
                                 "exp_avg_sq": torch.zeros_like(value)}
    local_groups = copy.deepcopy(groups)
    local_groups[0]["params"] = [ids[name] for name in owned]
    result = {"schema": cp.SHARD_SCHEMA, "rank": rank, "world_size": 4,
              "source": dict(parent["source"]), "adapter_metadata": metadata,
              "global_parameter_names": names, "global_optimizer_groups": groups,
              "parameter_names": owned, "progress": progress, "training": training,
              "rng": parent["rng"], "adapter": tensors,
              "optimizer": {"state": states, "param_groups": local_groups}}
    cp._validate_shard(result)
    return result


def _verify_payloads(old, old_payloads, new, new_payloads, metadata):
    names, progress, training, groups = _expanded_contract(old, metadata)
    for key, expected in (("adapter_metadata", metadata), ("global_parameter_names", names),
                          ("global_optimizer_groups", groups), ("progress", progress), ("training", training)):
        _same(new[key], expected, key)
    old_ids = cp._validate_groups(old["global_optimizer_groups"], old["global_parameter_names"], old["training"])
    ids = cp._validate_groups(groups, names, training)
    for rank, (before, after) in enumerate(zip(old_payloads, new_payloads)):
        cp._require(after["parameter_names"] == [name for name in names if _owner(name) == rank], "Owner changed")
        _same(after["rng"], before["rng"], "rank RNG")
        _same(after["progress"], progress, "rank progress")
        for name in after["parameter_names"]:
            state = after["optimizer"]["state"][ids[name]]
            if name in old_ids:
                _same(after["adapter"][name], before["adapter"][name], name)
                _same(state, before["optimizer"]["state"][old_ids[name]], name + "/Adam")
            else:
                _same(after["adapter"][name], _new_tensor(name, metadata["shapes"][name]), name + "/initial")
                cp._validate_adam(state, metadata["shapes"][name], 0)
    return {"verified": True, "old_tensors_bitwise": True, "old_adam_bitwise": True,
            "old_ages_identical": True, "rank_rng_bitwise": True, "progress_preserved": True,
            "new_initialization_verified": True, "retained_parameters": len(old_ids),
            "new_parameters": len(names) - len(old_ids), "total_parameters": len(names)}


def _receipt_facts(old, metadata):
    retained = len(old["global_parameter_names"])
    total = len(metadata["shapes"])
    retained_scalars = sum(math.prod(shape) for shape in old["adapter_metadata"]["shapes"].values())
    total_scalars = sum(math.prod(shape) for shape in metadata["shapes"].values())
    return {"retained_parameters": retained, "new_parameters": total - retained, "total_parameters": total,
            "retained_scalars": retained_scalars, "new_scalars": total_scalars - retained_scalars,
            "total_scalars": total_scalars, "old_routed_rank": 4, "routed_rank": metadata["config"]["routed_rank"],
            "routed_alpha": metadata["config"]["routed_alpha"], "block_width": 4, "first_layer": 16, "last_layer": 47,
            "parent_source": old["source"], "parent_source_locations": old["source_locations"],
            "seed_policy": SEED_POLICY, "safetensors_header_bytes_upper_bound": _safetensors_header_bytes(metadata),
            "training_started": False, "gpu_validated": False,
            **{key: old["progress"][key] for key in ("optimizer_step", "optimizer_session_step", "next_sample_index")}}


def _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, routed_rank, receipt):
    output = Path(output).resolve()
    old, old_payloads = _read_committed(checkpoint_directory, checkpoint_sha256)
    metadata = _expanded_metadata(old, profile, routed_rank)
    cp._require(receipt["schema"] == SCHEMA, "Invalid rank expansion receipt schema")
    _same(receipt["parent"], {"directory": str(Path(checkpoint_directory).resolve()),
                            "complete_sha256": checkpoint_sha256, "shards": old["shards"]}, "receipt parent")
    for key, value in _receipt_facts(old, metadata).items():
        _same(receipt.get(key), value, "receipt/" + key)
    for key, filename in (("adapter", "initial.safetensors"), ("training_state", "initial.training.pt")):
        cp._require(receipt[key]["path"] == str(output / filename), "Unexpected binding pair path")
    directory = output / "distributed" / f"step-{old['progress']['optimizer_step']:06d}"
    cp._require(receipt["distributed_checkpoint"]["directory"] == str(directory), "Unexpected destination directory")
    new, payloads = _read_committed(directory, receipt["distributed_checkpoint"]["complete_sha256"])
    report = _verify_payloads(old, old_payloads, new, payloads, metadata)
    for before, after in zip(old_payloads, payloads):
        _same(after["source"].get("routed_rank_parent_source"), before["source"], "parent source provenance")
        cp._require(after["source"].get("routed_rank_parent_complete_sha256") == checkpoint_sha256,
                    "Parent source digest mismatch")
    _verify_pair(output, new, payloads, receipt["adapter"]["sha256"], receipt["training_state"]["sha256"])
    report["pair_verified"] = True
    return report


def verify(checkpoint_directory, checkpoint_sha256, profile, output, routed_rank):
    cp._require(not torch.cuda.is_initialized(), "Migration requires uninitialized CUDA")
    receipt = json.loads((Path(output) / "migration-receipt.json").read_text(encoding="utf-8"))
    report = _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, routed_rank, receipt)
    _same(receipt.get("verification"), report, "published verification")
    return report


def prepare(checkpoint_directory, checkpoint_sha256, profile, output, routed_rank):
    cp._require(not torch.cuda.is_initialized(), "Migration requires uninitialized CUDA")
    output = Path(output).expanduser().resolve()
    cp._require(not output.is_relative_to(Path(__file__).resolve().parents[2]), "Private output must be outside source tree")
    cp._require(not output.exists(), "Refusing to overwrite or resume migration output")
    old, old_payloads = _read_committed(checkpoint_directory, checkpoint_sha256)
    metadata = _expanded_metadata(old, profile, routed_rank)
    facts = _receipt_facts(old, metadata)
    cp._require(facts["safetensors_header_bytes_upper_bound"] < 100_000_000,
                "Expanded adapter exceeds safetensors100MB header limit; no output created")
    contract = _expanded_contract(old, metadata)
    output.mkdir(parents=True, exist_ok=False)
    staged = output / ".building"
    staged.mkdir()
    # All source storage stays mmap-backed; allocate only one owner's new state.
    for parent in old_payloads:
        payload = _expand_owner(parent, old, metadata, contract)
        cp._durable_write(staged / f"rank-{parent['rank']:05d}.pt", lambda stream: torch.save(payload, stream))
        del payload
        gc.collect()
    cp.publish_checkpoint(staged, 4)
    adapter = cp.reassemble_adapter(staged, output / "initial.safetensors")
    expanded, payloads = cp._committed(staged)
    binding = {"schema": cp._SOURCE_SCHEMA, "adapter_path": adapter["path"], "adapter_sha256": adapter["sha256"],
               "parameter_names": expanded["global_parameter_names"], "progress": expanded["progress"],
               "training": expanded["training"], "rng": payloads[0]["rng"],
               "optimizer": {"param_groups": expanded["global_optimizer_groups"],
                             "state": {key: value for item in payloads for key, value in item["optimizer"]["state"].items()}}}
    state_path = output / "initial.training.pt"
    state_receipt = cp._durable_write(state_path, lambda stream: torch.save(binding, stream))
    source = {"adapter_path": str(output / "initial.safetensors"), "state_path": str(state_path),
              "adapter_sha256": adapter["sha256"], "state_sha256": state_receipt["sha256"]}
    destination = output / "distributed" / f"step-{old['progress']['optimizer_step']:06d}"
    destination.mkdir(parents=True)
    for payload in payloads:
        payload["source"] = {**source, "routed_rank_parent_source": payload["source"],
                             "routed_rank_parent_complete_sha256": checkpoint_sha256}
        cp._durable_write(destination / f"rank-{payload['rank']:05d}.pt", lambda stream: torch.save(payload, stream))
    published = cp.publish_checkpoint(destination, 4)
    receipt = {"schema": SCHEMA, "parent": {"directory": str(Path(checkpoint_directory).resolve()),
               "complete_sha256": checkpoint_sha256, "shards": old["shards"]},
               "adapter": {"path": source["adapter_path"], "sha256": source["adapter_sha256"]},
               "training_state": {"path": source["state_path"], "sha256": source["state_sha256"]},
               "distributed_checkpoint": {"directory": str(destination), "complete_sha256": published["sha256"]},
               **facts}
    del binding, payloads, payload, old_payloads, parent
    gc.collect()
    receipt["verification"] = _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, routed_rank, receipt)
    cp._durable_write(output / "migration-receipt.json",
                      lambda stream: stream.write(json.dumps(receipt, sort_keys=True).encode()))
    for rank in range(4):
        (staged / f"rank-{rank:05d}.pt").unlink()
    (staged / "COMPLETE.json").unlink()
    staged.rmdir()
    cp._sync_directory(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-directory", required=True, help="Exact complete rank4 parent; never a latest pointer")
    parser.add_argument("--checkpoint-sha256", required=True, help="Expected SHA256 of parent COMPLETE.json")
    parser.add_argument("--profile", required=True, help="Original48-layer/512-expert checkpoint profile")
    parser.add_argument("--output", required=True, help="Exclusive new directory outside source tree")
    parser.add_argument("--routed-rank", type=int, choices=(8, 16), required=True)
    parser.add_argument("--verify-only", action="store_true", help="Re-read every file; no writes and no trust in receipt flags")
    args = parser.parse_args()
    torch.set_num_threads(2)
    action = verify if args.verify_only else prepare
    print(json.dumps(action(args.checkpoint_directory, args.checkpoint_sha256, args.profile,
                            args.output, args.routed_rank), sort_keys=True))


if __name__ == "__main__":
    main()
