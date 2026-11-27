"""CPU-only, same-cursor v5 -> v6 Attention/GDN LoRA checkpoint migration.

The private output directory must be outside the source tree and must not exist.
receipt.json is the commit marker: a partially written directory is never a usable
checkpoint pair. No training, service operation, epoch restart, or global RNG restoration is performed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
from qwen_exo_booster.native_attention_lora_geometry import (
    attention_projection_seed, attention_projection_shapes,
)
from qwen_exo_booster.native_mid_lora_experiment import (
    _parameter_age_metadata, _parameter_step_offsets, _validate_adam_item,
    _validate_dataset_epoch,
)
from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity

PARENT_SCHEMA = "native-mid-lora-shared-routed-v5-fp32-block8"
OUTPUT_SCHEMA = "native-mid-lora-attention-gdn-v6-fp32-block8"
INITIALIZATION_RULE = "sha256(target)[:8]-little-mod-2**63"


def sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _exact(left, right):
    """Compare persisted structures, including tensor dtype and raw bits."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                right.contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_exact(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_exact(a, b) for a, b in zip(left, right))
    return left == right


def _read_adapter(path):
    with safe_open(str(path), framework="pt", device="cpu") as source:
        envelope = source.metadata() or {}
        metadata = json.loads(envelope.get("native_mid_lora", "null"))
        tensors = {name: source.get_tensor(name) for name in source.keys()}
    return envelope, metadata, tensors


def _validate_rng(rng):
    if not isinstance(rng, dict) or set(rng) != {"torch_cpu", "torch_cuda", "python", "numpy"}:
        raise ValueError("Invalid saved RNG structure")
    torch.Generator(device="cpu").set_state(rng["torch_cpu"])
    random.Random().setstate(rng["python"])
    value = rng["numpy"]
    np.random.RandomState().set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    if not isinstance(rng["torch_cuda"], list):
        raise ValueError("Invalid saved CUDA RNG list")
    # CUDA RNG is opaque on a CPU-only migration; retain every byte without
    # enumerating GPUs or interpreting it through an incompatible CPU generator.
    for value in rng["torch_cuda"]:
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != torch.uint8 or value.ndim != 1 or not value.numel()):
            raise ValueError("Invalid saved CUDA RNG tensor")


def _validate_parent(adapter, state_path):
    adapter_hash, state_hash = sha256(adapter), sha256(state_path)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    envelope, metadata, tensors = _read_adapter(adapter)
    if state.get("schema") != "native-mid-lora-training-state-v1":
        raise ValueError("Unsupported training-state schema")
    if state.get("adapter_sha256") != adapter_hash:
        raise ValueError("Parent adapter SHA mismatch")
    if not isinstance(metadata, dict) or metadata.get("schema") != PARENT_SCHEMA:
        raise ValueError("Expected v5 shared/routed parent schema")
    training, progress = state["training"], state["progress"]
    if metadata.get("config") != training.get("config"):
        raise ValueError("Parent adapter/training config mismatch")
    values = dict(metadata["config"])
    values["target_modules"] = tuple(values.get("target_modules", ("down_proj",)))
    config = MidLoraConfig(**values)
    profile = Path(training["profile"])
    text = json.loads((profile / "config.json").read_text(encoding="utf-8"))["text_config"]
    config.validate(text["num_hidden_layers"])
    if (config.routed_rank != 4 or config.attention_rank != 0
            or config.to_dict() != metadata["config"]):
        raise ValueError("Expected canonical full-routed v5 configuration")
    if metadata.get("identity") != NativePLEIdentity.from_profile(profile).to_dict():
        raise ValueError("Parent profile identity mismatch")
    targets = _targets(config, text["num_experts"])
    names = [target + suffix for target in targets for suffix in (".lora_A", ".lora_B")]
    if (metadata.get("targets") != targets or state.get("parameter_names") != names
            or len(set(names)) != len(names) or set(tensors) != set(names)
            or metadata.get("adapter_dtype") != "torch.float32"):
        raise ValueError("Parent canonical parameter order/set mismatch")
    shapes = {}
    for target in targets:
        routed = ".mlp.experts." in target
        intermediate = text["moe_intermediate_size" if routed else "shared_expert_intermediate_size"]
        out_dim, in_dim = intermediate, text["hidden_size"]
        if target.endswith(".down_proj"):
            out_dim, in_dim = in_dim, out_dim
        rank = config.routed_rank if routed else config.rank
        shapes[target + ".lora_A"] = [rank, in_dim]
        shapes[target + ".lora_B"] = [out_dim, rank]
    if metadata.get("shapes") != shapes:
        raise ValueError("Parent profile-derived shapes mismatch")
    for name, tensor in tensors.items():
        if (list(tensor.shape) != shapes[name] or tensor.dtype != torch.float32
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError(f"Invalid parent adapter tensor: {name}")
    session = progress.get("optimizer_session_step")
    if (progress.get("arm") != "self_think_sft" or type(session) is not int or session <= 0
            or type(progress.get("optimizer_step")) is not int or session > progress["optimizer_step"]
            or type(progress.get("next_sample_index")) is not int or progress["next_sample_index"] < 0):
        raise ValueError("Invalid parent optimizer progress/cursor")
    accepted = progress.get("accepted_example_indices")
    # These are shuffled prepared-row indices, not attempted-example ordinals;
    # they may exceed the cursor and repeat when the saved run wrapped its data.
    if (not isinstance(accepted, list) or len(accepted) > progress["next_sample_index"]
            or any(type(index) is not int or index < 0 for index in accepted)):
        raise ValueError("Invalid parent accepted-example indices")
    offsets = _parameter_step_offsets(progress, names)
    _parameter_age_metadata(progress, names)
    if "dataset_epoch" in progress:
        _validate_dataset_epoch(progress["dataset_epoch"], training["prepared_sha256"])
    for key, value in training.items():
        if key.endswith("sha256") and value is not None:
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"Invalid training SHA: {key}")
    if not training.get("prepared_sha256"):
        raise ValueError("Missing prepared dataset SHA")
    groups, moments = state["optimizer"]["param_groups"], state["optimizer"]["state"]
    if len(groups) != 1 or len(groups[0]["params"]) != len(names):
        raise ValueError("Expected one complete Adam parameter group")
    ids = groups[0]["params"]
    if (any(type(index) is not int or index < 0 for index in ids)
            or len(set(ids)) != len(ids) or set(ids) != set(moments)):
        raise ValueError("Invalid parent optimizer parameter IDs")
    if groups[0].get("lr") != training.get("learning_rate") or training.get("learning_rate") != 1.5e-5:
        raise ValueError("Parent learning rate must remain 1.5e-5")
    for name, identifier in zip(names, ids):
        _validate_adam_item(moments[identifier], tensors[name], session - offsets[name])
    _validate_rng(state["rng"])
    if sha256(adapter) != adapter_hash or sha256(state_path) != state_hash:
        raise ValueError("Parent changed while being read")
    return envelope, metadata, tensors, state, text, adapter_hash, state_hash


def _fsync_file(path):
    with path.open("rb") as source:
        os.fsync(source.fileno())


def _fsync_directory(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def prepare(parent_adapter, parent_state, output):
    if torch.cuda.is_initialized():
        raise RuntimeError("Migration must not initialize CUDA")
    adapter, companion = Path(parent_adapter), Path(parent_state)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private migration output must remain outside the source tree")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite migration output: {output}")
    envelope, metadata, tensors, state, text, adapter_hash, state_hash = _validate_parent(adapter, companion)
    old_names = list(state["parameter_names"])
    config = {**metadata["config"], "attention_rank": 16, "attention_alpha": 16.0}
    new_shapes = attention_projection_shapes(config, text)
    ordered = {name: tensors[name] for name in old_names}
    progress = state["progress"]
    session = progress["optimizer_session_step"]
    group = state["optimizer"]["param_groups"][0]
    moments = state["optimizer"]["state"]
    next_id = max(group["params"]) + 1
    step_template = moments[group["params"][0]]["step"]
    for target, (out_dim, in_dim) in new_shapes.items():
        generator = torch.Generator(device="cpu").manual_seed(attention_projection_seed(target))
        a = torch.empty((16, in_dim), dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        b = torch.zeros((out_dim, 16), dtype=torch.float32)
        for suffix, value in ((".lora_A", a), (".lora_B", b)):
            name = target + suffix
            if name in ordered:
                raise ValueError(f"Expansion duplicates parent parameter: {name}")
            ordered[name] = value
            group["params"].append(next_id)
            moments[next_id] = {"step": torch.zeros_like(step_template),
                                "exp_avg": torch.zeros_like(value), "exp_avg_sq": torch.zeros_like(value)}
            next_id += 1
            progress["parameter_step_offsets"][name] = session
            progress["parameter_birth_steps"][name] = session
    _parameter_age_metadata(progress, list(ordered))
    metadata = copy.deepcopy(metadata)
    metadata.update(schema=OUTPUT_SCHEMA, config=config,
                    targets=metadata["targets"] + list(new_shapes),
                    shapes={name: list(value.shape) for name, value in ordered.items()})
    envelope["native_mid_lora"] = json.dumps(metadata, sort_keys=True)
    output.mkdir(parents=True, exist_ok=False)
    out_adapter, out_state = output / "initial.safetensors", output / "initial.training.pt"
    pending_adapter = output / "initial.safetensors.partial"
    pending_state = output / "initial.training.pt.partial"
    save_file(ordered, str(pending_adapter), metadata=envelope)
    _fsync_file(pending_adapter)
    state["adapter_path"] = str(out_adapter.resolve())
    state["adapter_sha256"] = sha256(pending_adapter)
    state["parameter_names"] = list(ordered)
    state["training"]["config"] = config
    # Keep any prior expansion_provenance intact as historical lineage.
    state["attention_expansion_provenance"] = {
        "schema": "native-attention-gdn-expansion-v1", "parent_adapter": str(adapter.resolve()),
        "parent_state": str(companion.resolve()), "parent_adapter_sha256": adapter_hash,
        "parent_state_sha256": state_hash, "parent_session_step": session,
        "new_A_seed_rule": INITIALIZATION_RULE, "new_B_zero": True,
        "attention_rank": 16, "attention_alpha": 16.0, "epoch_restart": False,
    }
    with pending_state.open("xb") as target:
        torch.save(state, target)
        target.flush()
        os.fsync(target.fileno())
    loaded_envelope, loaded_metadata, loaded_tensors = _read_adapter(pending_adapter)
    if (loaded_envelope != envelope or loaded_metadata != metadata or not _exact(ordered, loaded_tensors)
            or not _exact(state, torch.load(pending_state, map_location="cpu", weights_only=True))):
        raise ValueError("Migration exact roundtrip failed")
    if sha256(adapter) != adapter_hash or sha256(companion) != state_hash:
        raise ValueError("Parent changed during migration")
    if torch.cuda.is_initialized():
        raise RuntimeError("Migration unexpectedly initialized CUDA")
    receipt = {"schema": "attention-mid-lora-migration-receipt-v1",
        "adapter": str(out_adapter.resolve()), "adapter_sha256": state["adapter_sha256"],
        "training_state": str(out_state.resolve()), "training_state_sha256": sha256(pending_state),
        "parent_adapter_sha256": adapter_hash, "parent_state_sha256": state_hash,
        "profile_config_sha256": metadata["identity"]["model_config_sha256"],
        "existing_parameter_tensors": len(old_names), "new_parameter_tensors": len(ordered) - len(old_names),
        "optimizer_step": progress["optimizer_step"], "optimizer_session_step": session,
        "next_sample_index": progress["next_sample_index"], "prepared_sha256": state["training"]["prepared_sha256"],
        "learning_rate": state["training"]["learning_rate"], "new_optimizer_step": 0,
        "new_parameter_birth_step": session, "new_A_seed_rule": INITIALIZATION_RULE, "new_B_zero": True,
        "exact_roundtrip": True, "epoch_restart": False, "cuda_initialized": False, "training_started": False}
    pending_receipt = output / "receipt.json.partial"
    with pending_receipt.open("x", encoding="utf-8") as target:
        json.dump(receipt, target, indent=2, sort_keys=True)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    pending_adapter.rename(out_adapter)
    pending_state.rename(out_state)
    _fsync_directory(output)
    pending_receipt.rename(output / "receipt.json")
    _fsync_directory(output)
    _fsync_directory(output.parent)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-adapter", required=True)
    parser.add_argument("--parent-state", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent_adapter, args.parent_state, args.output), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
