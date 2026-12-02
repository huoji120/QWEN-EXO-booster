"""Offline, hash-bound expansion of four native LoRA owners from 16..31 to 16..47.

No model, CUDA, dataset contents, service control, or training is loaded here.
Old storage is mmap-backed; only one owner's new tensors are allocated at once.
Outputs are private, immutable publications; a failed output is never resumed.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from safetensors import safe_open

from qwen_exo_booster import native_pipeline_checkpoint as cp

SCHEMA = "native-pipeline-layer-expansion-v1"
SEED_DOMAIN = b"native-pipeline-layer-expansion-v1\0"


def _owner(name):
    match = re.match(r"^model\.layers\.(\d+)\.", name)
    cp._require(match is not None and 16 <= int(match[1]) <= 47, "Invalid expansion layer")
    return ((int(match[1]) - 16) // 4) % 4


def _read_committed(directory, expected_sha):
    """Hash ALL physical shards before deserializing ANY of them."""
    directory = Path(directory).resolve()
    complete = directory / "COMPLETE.json"
    cp._require(cp._sha256(complete) == expected_sha, "Parent COMPLETE digest mismatch")
    saved = json.loads(complete.read_text(encoding="utf-8"))
    cp._validate_manifest(saved)
    cp._require(saved["world_size"] == 4, "Expansion requires four physical owners")
    for receipt in saved["shards"]:
        path = directory / receipt["file"]
        cp._require(path.resolve().parent == directory and not path.is_symlink(), "Invalid physical shard path")
        cp._require(path.stat().st_size == receipt["bytes"] and cp._sha256(path) == receipt["sha256"],
                    "Committed rank hash/size mismatch")
    manifest, payloads = cp._committed(directory)
    cp._require(cp._sha256(complete) == expected_sha, "Parent changed while reading")
    return manifest, payloads


def _expanded_metadata(manifest, profile):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    from qwen_exo_booster.native_context_model import _context_adapter_shapes
    from qwen_exo_booster.native_ple_checkpoint import IndexedCheckpoint
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity

    metadata = copy.deepcopy(manifest["adapter_metadata"])
    original = metadata["config"]
    cp._require(original == manifest["training"]["config"], "Parent training/adapter config mismatch")
    required = dict(first_layer=16, last_layer=31, rank=32, alpha=16,
                    routed_rank=4, routed_alpha=8, attention_rank=16, attention_alpha=16,
                    target_modules=["gate_proj", "up_proj", "down_proj"])
    cp._require(all(original.get(key) == value for key, value in required.items()), "Unsupported parent geometry")
    profile = Path(profile).resolve()
    raw = json.loads((profile / "config.json").read_text(encoding="utf-8"))["text_config"]
    cp._require(raw["num_hidden_layers"] == 48 and raw["num_experts"] == 512,
                "Expansion requires the actual 48-layer/512-expert profile")
    cp._require(NativePLEIdentity.from_profile(profile).to_dict() == metadata["identity"],
                "Parent model identity differs from actual profile")
    config_values = {**original, "target_modules": tuple(original["target_modules"])}
    old_config = MidLoraConfig(**config_values)
    old_config.validate(raw["num_hidden_layers"])
    cp._require(metadata["targets"] == _targets(old_config, 512, raw["layer_types"]),
                "Parent canonical target order mismatch")
    config_values["last_layer"] = 47
    config = MidLoraConfig(**config_values)
    config.validate(raw["num_hidden_layers"])
    targets = _targets(config, 512, raw["layer_types"])
    shapes = {name: list(shape) for name, shape in _context_adapter_shapes(config, raw).items()}
    names = [target + suffix for target in targets for suffix in (".lora_A", ".lora_B")]
    cp._require(list(shapes) == names, "Expanded geometry is not in canonical target order")
    source = IndexedCheckpoint(profile)
    try:
        for target in targets:
            prefix = "model.language_model." + target[6:]
            info = source.metadata(prefix + ".weight")
            shape = source.linear_shape(prefix)
            a, b = shapes[target + ".lora_A"], shapes[target + ".lora_B"]
            cp._require(list(shape) == [b[0], a[1]], "Indexed projection geometry mismatch: " + target)
            cp._require(info["dtype"] in ({"U8", "BF16", "F16", "F32"} if ".mlp.experts." in target
                                         else {"BF16", "F16", "F32"}), "Unsupported indexed projection dtype")
    finally:
        source.close()
    cp._require(len(manifest["global_parameter_names"]) == 49400 and len(names) == 98800,
                "Unexpected old/new adapter count")
    for name in manifest["global_parameter_names"]:
        cp._require(shapes[name] == metadata["shapes"][name], "Old adapter geometry changed")
    for rank, owned in enumerate(manifest["rank_parameter_names"]):
        cp._require(all(_owner(name) == rank for name in owned), "Parent ownership differs from cyclic layer blocks")
    metadata.update(config=config.to_dict(), targets=targets, shapes=shapes)
    cp._validate_metadata(metadata, names)
    return metadata


def _new_tensor(name, shape):
    value = torch.empty(shape, dtype=torch.float32, device="cpu")
    if name.endswith(".lora_B"):
        return value.zero_()
    target = name.removesuffix(".lora_A")
    seed = int.from_bytes(hashlib.sha256(SEED_DOMAIN + target.encode("utf-8")).digest()[:8], "little")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
    return value


def _expanded_contract(manifest, metadata):
    names = [target + suffix for target in metadata["targets"] for suffix in (".lora_A", ".lora_B")]
    old_names = set(manifest["global_parameter_names"])
    progress = copy.deepcopy(manifest["progress"])
    session = progress["optimizer_session_step"]
    for name in names:
        if name not in old_names:
            progress["parameter_step_offsets"][name] = session
            progress["parameter_birth_steps"][name] = session
            if cp._ROUTED.fullmatch(name):
                progress["parameter_inactive_steps"][name] = 0
    training = copy.deepcopy(manifest["training"])
    training["config"] = copy.deepcopy(metadata["config"])
    groups = copy.deepcopy(manifest["global_optimizer_groups"])
    groups[0]["params"] = list(range(len(names)))
    cp._validate_progress(progress, names, training)
    cp._validate_groups(groups, names, training)
    return names, progress, training, groups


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
            states[ids[name]] = {"step": torch.zeros_like(template),
                                "exp_avg": torch.zeros_like(value), "exp_avg_sq": torch.zeros_like(value)}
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


def _same(actual, expected, label):
    if isinstance(expected, torch.Tensor):
        cp._require(isinstance(actual, torch.Tensor) and actual.dtype == expected.dtype
                    and actual.shape == expected.shape
                    and torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)),
                    "Bitwise mismatch: " + label)
    elif isinstance(expected, dict):
        cp._require(isinstance(actual, dict) and set(actual) == set(expected), "Mapping mismatch: " + label)
        for key in expected:
            _same(actual[key], expected[key], label + "/" + str(key))
    elif isinstance(expected, (tuple, list)):
        cp._require(type(actual) is type(expected) and len(actual) == len(expected), "Sequence mismatch: " + label)
        for index, value in enumerate(expected):
            _same(actual[index], value, label + "/" + str(index))
    else:
        cp._require(actual == expected, "Value mismatch: " + label)


def _verify_payloads(old, old_payloads, new, new_payloads, metadata):
    names, progress, training, groups = _expanded_contract(old, metadata)
    _same(new["adapter_metadata"], metadata, "metadata")
    _same(new["global_parameter_names"], names, "canonical names")
    _same(new["global_optimizer_groups"], groups, "canonical optimizer IDs")
    _same(new["progress"], progress, "progress")
    _same(new["training"], training, "training")
    old_ids = cp._validate_groups(old["global_optimizer_groups"], old["global_parameter_names"], old["training"])
    ids = cp._validate_groups(groups, names, training)
    old_names = set(old_ids)
    for rank, (before, after) in enumerate(zip(old_payloads, new_payloads)):
        cp._require(after["parameter_names"] == [name for name in names if _owner(name) == rank], "Owner changed")
        _same(after["rng"], before["rng"], "rank RNG")
        _same(after["progress"], progress, "rank global progress")
        for name in after["parameter_names"]:
            state = after["optimizer"]["state"][ids[name]]
            if name in old_names:
                _same(after["adapter"][name], before["adapter"][name], name)
                _same(state, before["optimizer"]["state"][old_ids[name]], name + "/Adam")
            else:
                _same(after["adapter"][name], _new_tensor(name, metadata["shapes"][name]), name + "/initial")
                cp._validate_adam(state, metadata["shapes"][name], 0)
    return {"verified": True, "old_tensors_bitwise": True, "old_adam_bitwise": True,
            "old_ages_identical": True, "rank_rng_bitwise": True, "progress_preserved": True,
            "new_initialization_verified": True, "retained_parameters": len(old_names),
            "new_parameters": len(names) - len(old_names), "total_parameters": len(names)}


def _verify_pair(output, manifest, payloads, adapter_sha, state_sha):
    adapter_path, state_path = output / "initial.safetensors", output / "initial.training.pt"
    cp._require(cp._sha256(adapter_path) == adapter_sha and cp._sha256(state_path) == state_sha,
                "Initial pair digest mismatch")
    state = torch.load(state_path, map_location="cpu", weights_only=True, mmap=True)
    cp._require(set(state) == {"schema", "adapter_path", "adapter_sha256", "parameter_names", "optimizer",
                              "progress", "training", "rng"} and state["schema"] == cp._SOURCE_SCHEMA,
                "Invalid initial binding-state schema")
    cp._require(state["adapter_sha256"] == adapter_sha, "Initial pair binding mismatch")
    for key, expected in (("parameter_names", manifest["global_parameter_names"]), ("progress", manifest["progress"]),
                          ("training", manifest["training"]), ("rng", payloads[0]["rng"])):
        _same(state[key], expected, "pair/" + key)
    cp._require(set(state["optimizer"]) == {"state", "param_groups"}, "Invalid pair optimizer")
    _same(state["optimizer"]["param_groups"], manifest["global_optimizer_groups"], "pair groups")
    ids = cp._validate_groups(state["optimizer"]["param_groups"], state["parameter_names"], state["training"])
    cp._require(set(state["optimizer"]["state"]) == set(ids.values()), "Incomplete pair Adam")
    with safe_open(str(adapter_path), framework="pt", device="cpu") as handle:
        _same(json.loads(handle.metadata()["native_mid_lora"]), manifest["adapter_metadata"], "pair metadata")
        cp._require(set(handle.keys()) == set(ids), "Incomplete initial adapter")
        for payload in payloads:
            cp._require(cp._source_identity(payload["source"]) == {"adapter_sha256": adapter_sha, "state_sha256": state_sha},
                        "Rank source does not bind new initial pair")
            for name in payload["parameter_names"]:
                _same(handle.get_tensor(name), payload["adapter"][name], "pair/" + name)
                _same(state["optimizer"]["state"][ids[name]], payload["optimizer"]["state"][ids[name]], "pair Adam/" + name)


def _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, receipt):
    """Independent file-based verifier; never trusts a receipt's success flags."""
    output = Path(output).resolve()
    old, old_payloads = _read_committed(checkpoint_directory, checkpoint_sha256)
    metadata = _expanded_metadata(old, profile)
    cp._require(receipt["schema"] == SCHEMA, "Invalid expansion receipt schema")
    _same(receipt["parent"], {"directory": str(Path(checkpoint_directory).resolve()),
                            "complete_sha256": checkpoint_sha256, "shards": old["shards"]}, "receipt parent")
    for key, filename in (("adapter", "initial.safetensors"), ("training_state", "initial.training.pt")):
        cp._require(receipt[key]["path"] == str(output / filename), "Unexpected binding pair path")
    cp._require(receipt.get("training_started") is False and receipt.get("gpu_validated") is False
                and receipt.get("first_layer") == 16 and receipt.get("last_layer") == 47,
                "Invalid offline expansion claims")
    for key in ("optimizer_step", "optimizer_session_step", "next_sample_index"):
        cp._require(receipt.get(key) == old["progress"][key], "Receipt progress differs from parent")
    directory = output / "distributed" / f"step-{old['progress']['optimizer_step']:06d}"
    cp._require(receipt["distributed_checkpoint"]["directory"] == str(directory), "Unexpected destination directory")
    new, payloads = _read_committed(directory, receipt["distributed_checkpoint"]["complete_sha256"])
    report = _verify_payloads(old, old_payloads, new, payloads, metadata)
    _verify_pair(output, new, payloads, receipt["adapter"]["sha256"], receipt["training_state"]["sha256"])
    for key in ("retained_parameters", "new_parameters", "total_parameters"):
        cp._require(receipt.get(key) == report[key], "Receipt parameter count mismatch")
    report["pair_verified"] = True
    return report


def verify(checkpoint_directory, checkpoint_sha256, profile, output):
    receipt = json.loads((Path(output) / "migration-receipt.json").read_text(encoding="utf-8"))
    report = _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, receipt)
    _same(receipt.get("verification"), report, "published verification")
    return report


def prepare(checkpoint_directory, checkpoint_sha256, profile, output):
    cp._require(not torch.cuda.is_initialized(), "Migration requires uninitialized CUDA")
    output = Path(output).expanduser().resolve()
    cp._require(not output.is_relative_to(Path(__file__).resolve().parents[2]), "Private output must be outside source tree")
    cp._require(not output.exists(), "Refusing to overwrite or resume migration output")
    old, old_payloads = _read_committed(checkpoint_directory, checkpoint_sha256)
    metadata = _expanded_metadata(old, profile)
    contract = _expanded_contract(old, metadata)
    output.mkdir(parents=True, exist_ok=False)
    staged = output / ".building"
    staged.mkdir()
    # Mmap all old owners, allocate only one owner's new tensors, then release it.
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
        payload["source"] = source
        cp._durable_write(destination / f"rank-{payload['rank']:05d}.pt", lambda stream: torch.save(payload, stream))
    published = cp.publish_checkpoint(destination, 4)
    receipt = {"schema": SCHEMA, "parent": {"directory": str(Path(checkpoint_directory).resolve()),
               "complete_sha256": checkpoint_sha256, "shards": old["shards"]},
               "adapter": {"path": source["adapter_path"], "sha256": source["adapter_sha256"]},
               "training_state": {"path": source["state_path"], "sha256": source["state_sha256"]},
               "distributed_checkpoint": {"directory": str(destination), "complete_sha256": published["sha256"]},
               "retained_parameters": len(old["global_parameter_names"]),
               "new_parameters": len(contract[0]) - len(old["global_parameter_names"]), "total_parameters": len(contract[0]),
               "first_layer": 16, "last_layer": 47, "seed_policy": "SHA256(domain NUL target UTF-8), first 8 bytes little-endian",
               "training_started": False, "gpu_validated": False,
               **{key: old["progress"][key] for key in ("optimizer_step", "optimizer_session_step", "next_sample_index")}}
    # Release mmap references before independently reading/validating the final files.
    del binding, payloads, payload, old_payloads, parent
    gc.collect()
    receipt_path = output / "migration-receipt.json"
    receipt["verification"] = _verify_files(checkpoint_directory, checkpoint_sha256, profile, output, receipt)
    cp._durable_write(receipt_path, lambda stream: stream.write(json.dumps(receipt, sort_keys=True).encode()))
    for rank in range(4):
        (staged / f"rank-{rank:05d}.pt").unlink()
    (staged / "COMPLETE.json").unlink()
    staged.rmdir()
    cp._sync_directory(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-directory", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    action = verify if args.verify_only else prepare
    print(json.dumps(action(args.checkpoint_directory, args.checkpoint_sha256, args.profile, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
