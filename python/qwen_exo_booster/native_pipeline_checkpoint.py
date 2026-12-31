"""Hash-bound, name-owned pipeline checkpoints; never accepted by the legacy loader.

A checkpoint directory is immutable. Each rank durably writes its shard; Gloo
exchanges verified receipts before rank zero publishes COMPLETE.json last. Local
reload requires only that rank's file, but every rank must pass admission. Full
adapter reassembly requires the caller to collect all files on one host.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor

import torch

from .native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, ROUTED_PARAMETER, expand_routed_targets, split_routed_target,
)

SHARD_SCHEMA = "native-pipeline-lora-shard-v1"
COMPLETE_SCHEMA = "native-pipeline-lora-complete-v1"
_SOURCE_SCHEMA = "native-mid-lora-training-state-v1"
_ROUTED = ROUTED_PARAMETER
_CANONICAL = re.compile(r"^model\.layers\.\d+\..+\.lora_[AB]$")
_AGES = ("parameter_step_offsets", "parameter_birth_steps", "parameter_inactive_steps")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rank(rank, world_size):
    _require(type(rank) is int and type(world_size) is int and 0 <= rank < world_size,
             "Invalid pipeline rank/world size")


def _parameters(named_parameters):
    pairs = list(named_parameters.items() if isinstance(named_parameters, Mapping) else named_parameters)
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate owned parameter names")
    for name, parameter in pairs:
        _require(isinstance(name, str) and _CANONICAL.fullmatch(name)
                 and isinstance(parameter, torch.Tensor) and parameter.requires_grad
                 and parameter.dtype == torch.float32, "Invalid canonical FP32 owned parameter")
    _require(len({id(value) for value in result.values()}) == len(result), "Aliased owned parameters")
    return result


def _validate_rng(rng):
    import numpy as np

    _require(isinstance(rng, dict) and set(rng) == {"torch_cpu", "torch_cuda", "python", "numpy"},
             "Invalid RNG schema")
    torch.Generator(device="cpu").set_state(rng["torch_cpu"])
    random.Random().setstate(rng["python"])
    numpy_state = (rng["numpy"][0], np.array(rng["numpy"][1], dtype=np.uint32), *rng["numpy"][2:])
    np.random.RandomState().set_state(numpy_state)
    _require(isinstance(rng["torch_cuda"], list), "Invalid CUDA RNG list")
    for value in rng["torch_cuda"]:
        _require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                 and value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0,
                 "Invalid CUDA RNG state")
    return numpy_state


def _validate_runtime_rng(rng):
    _validate_rng(rng)
    count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
    _require(len(rng["torch_cuda"]) == count, "CUDA RNG device count mismatch")
    for index, value in enumerate(rng["torch_cuda"]):
        torch.Generator(device=f"cuda:{index}").set_state(value)


def _capture_rng():
    import numpy as np

    numpy_state = np.random.get_state()
    return {"torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            "python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])}


def _validate_progress(progress, names, training):
    _require(isinstance(progress, dict) and progress.get("arm") == "self_think_sft", "Invalid progress schema")
    for key in ("optimizer_step", "optimizer_session_step", "next_sample_index"):
        _require(type(progress.get(key)) is int and progress[key] >= 0, f"Invalid progress {key}")
    session = progress["optimizer_session_step"]
    _require(session <= progress["optimizer_step"], "Invalid optimizer session age")
    offsets = progress.get("parameter_step_offsets")
    births = progress.get("parameter_birth_steps")
    inactive = progress.get("parameter_inactive_steps")
    routed = {name for name in names if _ROUTED.fullmatch(name)}
    _require(isinstance(offsets, dict) and set(offsets) == set(names)
             and isinstance(births, dict) and set(births) == set(names)
             and isinstance(inactive, dict) and set(inactive) == routed, "Incomplete parameter age maps")
    for name in names:
        offset, birth, skipped = offsets[name], births[name], inactive.get(name, 0)
        _require(all(type(value) is int and value >= 0 for value in (offset, birth, skipped))
                 and birth + skipped == offset <= session, "Invalid parameter age/offset")
    epoch = progress.get("dataset_epoch")
    if epoch is not None:
        _require(isinstance(epoch, dict) and type(epoch.get("index")) is int and epoch["index"] >= 0
                 and epoch.get("prepared_sha256") == training.get("prepared_sha256")
                 and isinstance(epoch.get("lineage"), list), "Invalid dataset epoch")
        for parent in epoch["lineage"]:
            _require(isinstance(parent, dict)
                     and all(type(parent.get(key)) is int and parent[key] >= 0
                             for key in ("optimizer_step", "optimizer_session_step", "next_sample_index"))
                     and parent["optimizer_session_step"] <= parent["optimizer_step"]
                     and all(isinstance(parent.get(key), str) and parent[key] for key in
                             ("training_state", "training_state_sha256", "adapter_sha256", "prepared_sha256")),
                     "Invalid dataset epoch lineage")
        if epoch["lineage"]:
            _require(epoch.get("origin") == epoch["lineage"][-1] and epoch.get("start_sample_index") == 0,
                     "Invalid dataset epoch origin")


def _validate_metadata(metadata, names):
    _require(isinstance(metadata, dict) and set(metadata) ==
             {"schema", "identity", "config", "targets", "shapes", "adapter_dtype", "weight_reference"},
             "Invalid full adapter metadata")
    _require(metadata["schema"] in {"native-mid-lora-attention-gdn-v6-fp32-block8", ROUTED_BLOCK_SCHEMA}
             and metadata["adapter_dtype"] == "torch.float32", "Unsupported source adapter schema")
    targets = metadata["targets"]
    _require(isinstance(targets, list) and len(set(targets)) == len(targets)
             and names == [target + suffix for target in targets for suffix in (".lora_A", ".lora_B")]
             and all(_CANONICAL.fullmatch(name) for name in names), "Invalid global canonical parameter order")
    _require(isinstance(metadata["identity"], dict) and isinstance(metadata["config"], dict)
             and set(metadata["shapes"]) == set(names), "Incomplete original adapter metadata")
    for shape in metadata["shapes"].values():
        _require(isinstance(shape, list) and len(shape) == 2
                 and all(type(size) is int and size > 0 for size in shape), "Invalid adapter shape")
    if metadata["schema"] == ROUTED_BLOCK_SCHEMA:
        rank = metadata["config"].get("routed_rank")
        _require(type(rank) is int and rank in (8, 16)
                 and metadata["config"].get("routed_alpha") == 2 * rank,
                 "Invalid independently aged routed rank/alpha")
        expected = []
        for target in targets:
            routed = split_routed_target(target)
            _require((".rank_blocks." not in target and ".mlp.experts." not in target) or routed is not None,
                     "Invalid routed block target")
            if routed is None:
                expected.append(target)
            elif routed[1] == 0:
                expected.extend(expand_routed_targets(target, rank))
            if routed is not None:
                base = routed[0]
                for suffix, axis in ((".lora_A", 0), (".lora_B", 1)):
                    shape = metadata["shapes"][target + suffix]
                    _require(shape[axis] == 4 and shape == metadata["shapes"].get(base + suffix),
                             "Invalid routed block shape")
        _require(expected == targets, "Incomplete or unordered routed rank blocks")
    else:
        _require(not any(".rank_blocks." in name for name in names),
                 "Independent routed blocks require v7 schema")


def _validate_tensor(tensor, shape, label):
    _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
             and tensor.dtype == torch.float32 and list(tensor.shape) == shape
             and bool(torch.isfinite(tensor).all()), f"Invalid tensor: {label}")


def _validate_adam(item, shape, step):
    _require(isinstance(item, dict) and set(item) == {"step", "exp_avg", "exp_avg_sq"}, "Invalid Adam schema")
    value = item["step"]
    _require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.numel() == 1
             and value.item() == step, "Adam parameter step mismatch")
    for key in ("exp_avg", "exp_avg_sq"):
        _validate_tensor(item[key], shape, key)
    _require(not bool((item["exp_avg_sq"] < 0).any()), "Negative Adam variance")
    if step == 0:
        _require(not bool(item["exp_avg"].any()) and not bool(item["exp_avg_sq"].any()),
                 "Unstepped Adam parameter has nonzero moments")


def _group_contract(group):
    result = dict(group)
    result["betas"] = tuple(result.get("betas", ()))
    # AdamW always uses decoupled decay; older torch omitted this serialized key.
    result.setdefault("decoupled_weight_decay", True)
    return result


def _validate_groups(groups, names, training):
    _require(isinstance(groups, list) and len(groups) == 1, "Native AdamW requires one optimizer group")
    group = groups[0]
    _require(isinstance(group, dict) and isinstance(group.get("params"), list), "Invalid optimizer group")
    rate = training.get("learning_rate")
    _require(type(rate) in (int, float) and math.isfinite(rate) and rate > 0, "Invalid training learning rate")
    expected = {"lr": rate, "betas": (.9, .999), "eps": 1e-8, "weight_decay": 0.,
                "amsgrad": False, "maximize": False, "foreach": False, "capturable": False,
                "differentiable": False, "fused": None, "decoupled_weight_decay": True}
    actual = _group_contract(group)
    _require(set(actual) == set(expected) | {"params"}, "Unsupported native AdamW group schema")
    for key, value in expected.items():
        previous = actual[key]
        equal = previous is value if isinstance(value, bool) or value is None else previous == value
        _require(equal, f"Native AdamW configuration mismatch: {key}")
    ids = group["params"]
    _require(all(type(value) is int for value in ids) and len(ids) == len(names)
             and len(set(ids)) == len(ids), "Invalid optimizer parameter ID coverage")
    return dict(zip(names, ids))


def _expected(expected_profile, metadata, source, training):
    _require(isinstance(expected_profile, Mapping), "expected_profile must contain full metadata and source hashes")
    for key in ("adapter_sha256", "state_sha256"):
        value = expected_profile.get(key)
        _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                 and source.get(key) == value, f"Source hash mismatch: {key}")
    _require(expected_profile.get("adapter_metadata") == metadata, "Full adapter profile mismatch")
    if "training" in expected_profile:
        _require(expected_profile["training"] == training, "Training/data identity mismatch")
    if "training_contract" in expected_profile:
        contract = expected_profile["training_contract"]
        _require(isinstance(contract, Mapping), "Invalid training contract")
        for key, value in contract.items():
            _require(training.get(key) == value, f"Training execution contract mismatch: {key}")

def _state_aliases(state):
    for public, stored in zip(("offsets", "births", "inactive"), _AGES):
        state[public] = state["progress"][stored]
    return state



def _stage_owned(payload, owned):
    """Allocate everything fallible without changing live weights or global RNG."""
    names = payload["parameter_names"]
    _require(set(owned) == set(names), "Owned parameter coverage mismatch")
    for name in names:
        _require(list(owned[name].shape) == payload["adapter_metadata"]["shapes"][name],
                 f"Owned parameter shape mismatch: {name}")
    _validate_runtime_rng(payload["rng"])
    optimizer = None
    if names:
        groups = []
        cursor = 0
        for saved in payload["optimizer"]["param_groups"]:
            group = copy.deepcopy(saved)
            size = len(group["params"])
            group["params"] = [owned[name] for name in names[cursor:cursor + size]]
            cursor += size
            groups.append(group)
        optimizer = torch.optim.AdamW(groups)
        optimizer.load_state_dict(payload["optimizer"])
    placed = {name: payload["adapter"][name].to(device=owned[name].device) for name in names}
    state = {key: copy.deepcopy(value) for key, value in payload.items() if key not in ("adapter", "optimizer")}
    numpy_state = _validate_rng(state["rng"])
    return optimizer, _state_aliases(state), placed, numpy_state


def _commit_owned(staged, owned):
    import numpy as np

    optimizer, state, placed, numpy_state = staged
    with torch.no_grad():
        for name, tensor in placed.items():
            owned[name].copy_(tensor)
    rng = state["rng"]
    torch.set_rng_state(rng["torch_cpu"])
    if rng["torch_cuda"]:
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    random.setstate(rng["python"])
    np.random.set_state(numpy_state)
    return optimizer, state


def _restore_owned(payload, owned):
    return _commit_owned(_stage_owned(payload, owned), owned)


def load_checkpoint_shard(adapter_path, state_path, named_parameters, rank, world_size, expected_profile):
    """Validate the entire original pair on CPU, then restore only owned tensors.

    expected_profile requires adapter_metadata (the full canonical metadata),
    adapter_sha256 and state_sha256; training optionally asserts the exact saved
    training/data configuration. training_contract optionally pins selected
    execution settings while the caller separately validates transferred data.
    CUDA RNG requires already-initialized CUDA with the saved local device count.
    """
    from safetensors import safe_open

    _rank(rank, world_size)
    owned = _parameters(named_parameters)
    source = {"adapter_path": str(Path(adapter_path).resolve()), "state_path": str(Path(state_path).resolve()),
              "adapter_sha256": _sha256(adapter_path), "state_sha256": _sha256(state_path)}
    for key in ("adapter_sha256", "state_sha256"):
        _require(source[key] == expected_profile.get(key), f"Original pair hash mismatch: {key}")
    original = torch.load(state_path, map_location="cpu", mmap=True, weights_only=True)
    _require(isinstance(original, dict) and original.get("schema") == _SOURCE_SCHEMA
             and set(original) == {"schema", "adapter_path", "adapter_sha256", "parameter_names", "optimizer", "progress", "training", "rng"},
             "Unsupported original training-state schema")
    _require(original["adapter_sha256"] == source["adapter_sha256"], "Original pair binding mismatch")
    names = original["parameter_names"]
    _require(isinstance(names, list) and len(set(names)) == len(names), "Invalid original parameter names")
    training, progress = original["training"], original["progress"]
    _validate_progress(progress, names, training)
    _validate_rng(original["rng"])
    saved = original["optimizer"]
    _require(isinstance(saved, dict) and set(saved) == {"state", "param_groups"}, "Invalid optimizer schema")
    ids = _validate_groups(saved["param_groups"], names, training)
    _require(set(saved["state"]) == set(ids.values()), "Incomplete original Adam state")
    _require(set(owned) <= set(names), "Unknown owned canonical parameters")
    selected = [name for name in names if name in owned]
    with safe_open(str(adapter_path), framework="pt", device="cpu") as adapter:
        metadata = json.loads((adapter.metadata() or {}).get("native_mid_lora", "null"))
        _validate_metadata(metadata, names)
        _expected(expected_profile, metadata, source, training)
        _require(set(adapter.keys()) == set(names), "Incomplete original adapter")
        tensors = {}
        for name in names:
            tensor = adapter.get_tensor(name)
            _validate_tensor(tensor, metadata["shapes"][name], name)
            _validate_adam(saved["state"][ids[name]], metadata["shapes"][name],
                           progress["optimizer_session_step"] - progress["parameter_step_offsets"][name])
            if name in owned:
                tensors[name] = tensor
    groups = []
    selected_ids = {ids[name] for name in selected}
    for previous in saved["param_groups"]:
        group = copy.deepcopy(previous)
        group["params"] = [identifier for identifier in group["params"] if identifier in selected_ids]
        if group["params"]:
            groups.append(group)
    payload = {"schema": SHARD_SCHEMA, "rank": rank, "world_size": world_size,
               "source": source, "adapter_metadata": metadata, "global_parameter_names": names,
               "global_optimizer_groups": copy.deepcopy(saved["param_groups"]), "parameter_names": selected,
               "progress": copy.deepcopy(progress), "training": copy.deepcopy(training), "rng": original["rng"],
               "adapter": tensors, "optimizer": {"param_groups": groups,
                   "state": {identifier: saved["state"][identifier] for identifier in selected_ids}} if selected else None}
    return _restore_owned(payload, owned)


def advance_after_step(state, inactive_names, global_step, next_sample_index):
    """Advance after a successful global update; absent routed grads alone age offsets."""
    _require(state.get("schema") == SHARD_SCHEMA, "Invalid pipeline shard state")
    inactive = list(inactive_names)
    _require(len(set(inactive)) == len(inactive) and set(inactive) <= set(state["parameter_names"])
             and all(_ROUTED.fullmatch(name) for name in inactive), "Invalid inactive owned parameters")
    progress = state["progress"]
    _require(type(global_step) is int and global_step == progress["optimizer_step"] + 1
             and type(next_sample_index) is int and next_sample_index > progress["next_sample_index"],
             "Non-contiguous optimizer step or non-advancing cursor")
    updated = copy.deepcopy(progress)
    updated["optimizer_step"] = global_step
    updated["optimizer_session_step"] += 1
    updated["next_sample_index"] = next_sample_index
    for name in inactive:
        updated["parameter_step_offsets"][name] += 1
        updated["parameter_inactive_steps"][name] += 1
    _validate_progress(updated, state["global_parameter_names"], state["training"])
    state["progress"] = updated
    return _state_aliases(state)


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True).contiguous()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value)
    return copy.deepcopy(value)


def _sync_directory(directory):
    if os.name != "nt":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class CheckpointPublicationError(RuntimeError):
    """Publication needs reconciliation; never treat this as a fresh retry.

    Status is indeterminate after a durability failure or a lost remote commit
    acknowledgment. Rank zero reports committed_acknowledgment_failed when its
    COMPLETE and receipt are durable but peers could not acknowledge them.
    """

    publication_status = "indeterminate"

    def __init__(self, path, receipt, detail, *, publication_status="indeterminate"):
        self.path = str(path)
        self.receipt = receipt
        self.publication_status = publication_status
        super().__init__(f"Checkpoint publication {publication_status} at {path}: {detail}")


def _durable_mkdir(directory):
    missing = []
    current = Path(directory)
    while not current.exists():
        missing.append(current)
        current = current.parent
    _require(current.is_dir(), "Checkpoint ancestor is not a directory")
    # Also reconcile an existing entry left by a previous mkdir/fsync failure.
    _sync_directory(current.parent)
    for child in reversed(missing):
        child.mkdir(exist_ok=True)
        _sync_directory(child.parent)


def _durable_write(path, writer):
    path = Path(path)
    pending = path.with_name(path.name + ".partial")
    _require(not path.exists() and not pending.exists(), f"Refusing checkpoint overwrite: {path}")
    with pending.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    receipt = {"file": path.name, "sha256": _sha256(pending), "bytes": pending.stat().st_size}
    pending.replace(path)
    try:
        _sync_directory(path.parent)
    except Exception as exc:
        raise CheckpointPublicationError(path, receipt, str(exc)) from exc
    return receipt


def _validate_shard(payload):
    _require(isinstance(payload, dict) and payload.get("schema") == SHARD_SCHEMA, "Invalid pipeline shard schema")
    _rank(payload["rank"], payload["world_size"])
    names, owned = payload["global_parameter_names"], payload["parameter_names"]
    _validate_metadata(payload["adapter_metadata"], names)
    owned_set = set(owned)
    _require(owned == [name for name in names if name in owned_set], "Owned names violate global order")
    _require(set(payload["adapter"]) == set(owned), "Incomplete rank adapter")
    if payload["adapter_metadata"]["schema"] == ROUTED_BLOCK_SCHEMA:
        _require(payload["training"].get("config") == payload["adapter_metadata"]["config"],
                 "Routed block training/adapter config mismatch")
        for name in owned:
            routed = _ROUTED.fullmatch(name)
            if routed is not None and routed.group("block") is not None:
                base = split_routed_target(name.rsplit(".", 1)[0])[0]
                _require(base + "." + name.rsplit(".", 1)[1] in owned_set,
                         "Routed rank block differs from base owner")
    _validate_progress(payload["progress"], names, payload["training"])
    _validate_rng(payload["rng"])
    ids = _validate_groups(payload["global_optimizer_groups"], names, payload["training"])
    optimizer = payload["optimizer"]
    if not owned:
        _require(optimizer is None, "Frozen rank must have no optimizer")
        return
    _require(isinstance(optimizer, dict) and set(optimizer) == {"state", "param_groups"}, "Invalid shard Adam schema")
    selected = {ids[name] for name in owned}
    groups = []
    for previous in payload["global_optimizer_groups"]:
        group = copy.deepcopy(previous)
        group["params"] = [identifier for identifier in group["params"] if identifier in selected]
        if group["params"]:
            groups.append(group)
    _require([_group_contract(group) for group in optimizer["param_groups"]]
             == [_group_contract(group) for group in groups] and set(optimizer["state"]) == selected,
             "Shard optimizer groups differ from original hyperparameters/IDs")
    for name in owned:
        shape = payload["adapter_metadata"]["shapes"][name]
        _validate_tensor(payload["adapter"][name], shape, name)
        _validate_adam(optimizer["state"][ids[name]], shape,
                       payload["progress"]["optimizer_session_step"] - payload["progress"]["parameter_step_offsets"][name])


def _snapshot(optimizer, named_parameters, state):
    """Freeze mutable parameters, moments, ages and RNG on the training thread."""
    owned = _parameters(named_parameters)
    names = state["parameter_names"]
    _require(set(owned) == set(names), "Owned parameter coverage changed")
    payload = {key: copy.deepcopy(value) for key, value in state.items()
               if key not in ("offsets", "births", "inactive")}
    payload["rng"] = _capture_rng()
    payload["adapter"] = {name: _cpu(owned[name]) for name in names}
    if names:
        _require(optimizer is not None, "Missing owned optimizer")
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        _require(len(parameters) == len(names) and all(parameter is owned[name] for name, parameter in zip(names, parameters)),
                 "Optimizer owned parameter order changed")
        saved = _cpu(optimizer.state_dict())
        # PyTorch renumbers subset IDs on state_dict(); restore global IDs before persistence.
        local_ids = [identifier for group in saved["param_groups"] for identifier in group["params"]]
        global_ids = _validate_groups(state["global_optimizer_groups"], state["global_parameter_names"], state["training"])
        remap = dict(zip(local_ids, (global_ids[name] for name in names)))
        saved["state"] = {remap[identifier]: item for identifier, item in saved["state"].items()}
        for group in saved["param_groups"]:
            group["params"] = [remap[identifier] for identifier in group["params"]]
        payload["optimizer"] = saved
    else:
        _require(optimizer is None, "Frozen rank unexpectedly has an optimizer")
        payload["optimizer"] = None
    return payload


def _write_snapshot(directory, payload):
    _durable_mkdir(directory)
    _require(not (directory / "COMPLETE.json").exists(), "Checkpoint already committed")
    _validate_shard(payload)
    rank = payload["rank"]
    receipt = _durable_write(directory / f"rank-{rank:05d}.pt", lambda stream: torch.save(payload, stream))
    return {"rank": rank, **receipt}


def save_checkpoint_shard(directory, optimizer, named_parameters, state):
    """Write one durable rank file; never mark a distributed checkpoint complete."""
    return _write_snapshot(Path(directory), _snapshot(optimizer, named_parameters, state))


def _collect(directory, world_size, receipts=None):
    """Validate all ranks without ever moving unowned tensors to an accelerator."""
    directory = Path(directory)
    _rank(0, world_size)
    payloads, actual_receipts = [], []
    for rank in range(world_size):
        path = directory / f"rank-{rank:05d}.pt"
        receipt = {"rank": rank, "file": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}
        if receipts is not None:
            _require(len(receipts) == world_size and receipts[rank] == receipt, "Committed rank hash/size mismatch")
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        _validate_shard(payload)
        _require(payload["rank"] == rank and payload["world_size"] == world_size, "Rank topology mismatch")
        payloads.append(payload)
        actual_receipts.append(receipt)
    return _assemble_manifest(payloads, actual_receipts), payloads


def _source_identity(source):
    return {key: source[key] for key in ("adapter_sha256", "state_sha256")}


def _assemble_manifest(payloads, actual_receipts):
    world_size = len(payloads)
    first = payloads[0]
    common_keys = ("adapter_metadata", "global_parameter_names", "global_optimizer_groups", "training")
    common = {key: copy.deepcopy(first[key]) for key in common_keys}
    common["source"] = _source_identity(first["source"])
    progress = {key: copy.deepcopy(value) for key, value in first["progress"].items() if key not in _AGES}
    merged = {key: {} for key in _AGES}
    seen = set()
    for payload in payloads:
        _require(all(payload[key] == common[key] for key in common_keys), "Rank source/profile/data mismatch")
        _require(_source_identity(payload["source"]) == common["source"], "Rank source hash mismatch")
        _require({key: value for key, value in payload["progress"].items() if key not in _AGES} == progress,
                 "Rank global progress/cursor mismatch")
        owned = payload["parameter_names"]
        _require(not seen.intersection(owned), "Duplicate parameter ownership across ranks")
        seen.update(owned)
        for key in _AGES:
            for name in owned:
                if name in payload["progress"][key]:
                    merged[key][name] = payload["progress"][key][name]
    _require(seen == set(first["global_parameter_names"]), "Incomplete distributed parameter ownership")
    progress.update(merged)
    _validate_progress(progress, first["global_parameter_names"], first["training"])
    manifest = {"schema": COMPLETE_SCHEMA, "world_size": world_size, **common,
                "progress": progress, "shards": actual_receipts,
                "rank_parameter_names": [payload["parameter_names"] for payload in payloads],
                "source_locations": [{key: value for key, value in payload["source"].items()
                                      if key not in common["source"]} for payload in payloads]}
    return manifest


def publish_checkpoint(directory, world_size):
    """Coordinator-only commit, after every rank's file has reached this directory."""
    manifest, _ = _collect(directory, world_size)
    receipt = _durable_write(Path(directory) / "COMPLETE.json",
                             lambda stream: stream.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode("utf-8")))
    return {**receipt, "optimizer_step": manifest["progress"]["optimizer_step"],
            "world_size": world_size, "manifest": json.loads(json.dumps(manifest, allow_nan=False))}


def _committed(directory):
    path = Path(directory) / "COMPLETE.json"
    with path.open("r", encoding="utf-8") as stream:
        saved = json.load(stream)
    _require(isinstance(saved, dict) and saved.get("schema") == COMPLETE_SCHEMA, "Invalid complete checkpoint schema")
    manifest, payloads = _collect(directory, saved["world_size"], saved["shards"])
    # Normalize tuple-valued optimizer betas to their JSON representation.
    _require(json.loads(json.dumps(manifest, allow_nan=False)) == saved, "Complete manifest metadata mismatch")
    return manifest, payloads


def load_distributed_checkpoint(directory, named_parameters, rank, world_size, expected_profile, *, group=None):
    """Collectively validate each local file against rank zero's sole COMPLETE.

    No remote shard is required locally. All ranks finish admission before any
    optimizer/parameter/RNG restoration. Without a process group this operates
    only on a single-rank checkpoint.
    """
    _rank(rank, world_size)
    _control_group(rank, world_size, group)
    def read_manifest():
        with (Path(directory) / "COMPLETE.json").open("r", encoding="utf-8") as stream:
            return json.load(stream)
    manifests = _exchange(read_manifest if rank == 0 else lambda: None, world_size, group)
    manifest = manifests[0]
    owned = None
    payload = None
    def admit_local():
        nonlocal owned, payload
        _validate_manifest(manifest)
        _require(manifest["world_size"] == world_size, "Checkpoint world size changed")
        _expected(expected_profile, manifest["adapter_metadata"], manifest["source"], manifest["training"])
        receipt = manifest["shards"][rank]
        path = Path(directory) / receipt["file"]
        _require(path.stat().st_size == receipt["bytes"] and _sha256(path) == receipt["sha256"],
                 "Committed local shard hash/size mismatch")
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        _validate_shard(payload)
        _require(payload["rank"] == rank and payload["world_size"] == world_size
                 and payload["parameter_names"] == manifest["rank_parameter_names"][rank],
                 "Committed rank ownership mismatch")
        _require(_source_identity(payload["source"]) == manifest["source"], "Committed source hash mismatch")
        for key in ("adapter_metadata", "global_parameter_names", "global_optimizer_groups", "training"):
            _require(_json_value(payload[key]) == manifest[key], f"Committed metadata mismatch: {key}")
        _require(_json_value({key: value for key, value in payload["progress"].items() if key not in _AGES})
                 == {key: value for key, value in manifest["progress"].items() if key not in _AGES},
                 "Committed progress mismatch")
        for key in _AGES:
            for name in payload["parameter_names"]:
                _require(payload["progress"][key].get(name) == manifest["progress"][key].get(name),
                         "Committed parameter age mismatch")
        owned = _parameters(named_parameters)
        _require(set(owned) == set(payload["parameter_names"]), "Owned parameter coverage mismatch")
        for name in owned:
            _require(list(owned[name].shape) == payload["adapter_metadata"]["shapes"][name],
                     "Owned parameter shape mismatch")
        _validate_runtime_rng(payload["rng"])
        return {"rank": rank, "sha256": receipt["sha256"]}
    _exchange(admit_local, world_size, group)
    payload["progress"] = manifest["progress"]
    staged = None
    def stage_local():
        nonlocal staged
        staged = _stage_owned(payload, owned)
        return {"rank": rank, "staged": True}
    _exchange(stage_local, world_size, group)
    result = None
    def commit_local():
        nonlocal result
        result = _commit_owned(staged, owned)
        return {"rank": rank, "restored": True}
    _exchange(commit_local, world_size, group)
    return result


def reassemble_adapter(directory, output_path):
    """Re-export canonical safetensors from a complete checkpoint without arithmetic."""
    from safetensors.torch import save_file

    manifest, payloads = _committed(directory)
    output_path = Path(output_path)
    pending = output_path.with_name(output_path.name + ".partial")
    _require(not output_path.exists() and not pending.exists(), "Refusing adapter overwrite")
    by_name = {name: tensor for payload in payloads for name, tensor in payload["adapter"].items()}
    tensors = {name: by_name[name] for name in manifest["global_parameter_names"]}
    save_file(tensors, str(pending), metadata={"native_mid_lora": json.dumps(manifest["adapter_metadata"], sort_keys=True)})
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    pending.replace(output_path)
    _sync_directory(output_path.parent)
    return {"path": str(output_path), "sha256": _sha256(output_path),
            "optimizer_step": manifest["progress"]["optimizer_step"]}


def _json_value(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _validate_manifest(manifest):
    _require(isinstance(manifest, dict) and manifest.get("schema") == COMPLETE_SCHEMA,
             "Invalid complete checkpoint schema")
    world_size = manifest["world_size"]
    _rank(0, world_size)
    names = manifest["global_parameter_names"]
    _validate_metadata(manifest["adapter_metadata"], names)
    _validate_progress(manifest["progress"], names, manifest["training"])
    _validate_groups(manifest["global_optimizer_groups"], names, manifest["training"])
    partitions, receipts = manifest["rank_parameter_names"], manifest["shards"]
    _require(isinstance(partitions, list) and len(partitions) == world_size
             and isinstance(receipts, list) and len(receipts) == world_size,
             "Incomplete commit rank partition/receipts")
    seen = set()
    for rank, (owned, receipt) in enumerate(zip(partitions, receipts)):
        _require(isinstance(owned, list), "Invalid commit ownership list")
        owned_set = set(owned)
        _require(owned == [name for name in names if name in owned_set] and not seen.intersection(owned),
                 "Overlapping or unordered commit ownership")
        seen.update(owned)
        _require(isinstance(receipt, dict) and set(receipt) == {"rank", "file", "sha256", "bytes"}
                 and receipt["rank"] == rank and receipt["file"] == f"rank-{rank:05d}.pt"
                 and type(receipt["bytes"]) is int and receipt["bytes"] > 0
                 and isinstance(receipt["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]),
                 "Invalid commit shard receipt")
    _require(seen == set(names), "Incomplete commit ownership partition")


def _control_group(rank, world_size, group):
    import torch.distributed as dist

    if dist.is_initialized():
        _require(dist.get_rank(group) == rank and dist.get_world_size(group) == world_size,
                 "Checkpoint control group topology mismatch")
        _require(str(dist.get_backend(group)) == "gloo", "Checkpoint metadata requires a CPU Gloo group")
    else:
        _require(world_size == 1 and rank == 0 and group is None, "Distributed checkpoint requires initialized Gloo")


def _exchange(operation, world_size, group, *, publication_context=None):
    """Propagate a local failure to all live ranks before anyone proceeds.

    Process death is handled by the caller's finite process-group timeout; no
    COMPLETE is published if a rank fails before the durable-shard exchange.
    """
    import torch.distributed as dist

    try:
        local = {"ok": True, "value": operation()}
    except Exception as exc:
        local = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if isinstance(exc, CheckpointPublicationError):
            local["publication"] = {"path": exc.path, "receipt": exc.receipt, "status": exc.publication_status}
        elif publication_context is not None and publication_context["status"] == "committed_acknowledgment_failed":
            local["publication"] = dict(publication_context)
    if dist.is_initialized():
        results = [None] * world_size
        try:
            dist.all_gather_object(results, local, group=group)
        except Exception as exc:
            if publication_context is None:
                raise
            publication = local.get("publication", publication_context)
            raise CheckpointPublicationError(publication["path"], publication["receipt"],
                f"Final Gloo acknowledgment failed: {exc}; reconcile rank zero COMPLETE before retrying",
                publication_status=publication["status"]) from exc
    else:
        results = [local]
    errors = [f"rank {rank}: {item['error']}" for rank, item in enumerate(results) if not item["ok"]]
    if errors:
        publication = next((item["publication"] for item in results if "publication" in item), None)
        if publication is not None:
            raise CheckpointPublicationError(publication["path"], publication["receipt"], "; ".join(errors),
                                             publication_status=publication["status"])
        raise RuntimeError("Pipeline checkpoint transaction failed: " + "; ".join(errors))
    return [item["value"] for item in results]


def save_distributed_checkpoint(directory, optimizer, named_parameters, state, *, group=None):
    """Collectively save on independent filesystems; rank zero alone publishes.

    Rank files are immutable and fsync'd before the Gloo metadata exchange. Each
    rank reopens its own file with CPU mmap and validates its complete contents,
    so the coordinator receives hash-bound receipts, never device tensors. The
    returned manifest contains every relative filename, size and SHA for optional
    later transport/reassembly. No rank-local COMPLETE replica is authoritative.
    """
    return _publish_snapshot(directory, state, group,
                             lambda: save_checkpoint_shard(directory, optimizer, named_parameters, state))


def _publish_snapshot(directory, state, group, write, *, include_manifest=True):
    rank, world_size = state["rank"], state["world_size"]
    _rank(rank, world_size)
    _control_group(rank, world_size, group)

    def save_local():
        receipt = write()
        path = Path(directory) / receipt["file"]
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        _validate_shard(payload)
        _require(payload["rank"] == rank and payload["world_size"] == world_size,
                 "Durable local rank topology mismatch")
        _require(path.stat().st_size == receipt["bytes"] and _sha256(path) == receipt["sha256"],
                 "Durable local shard changed during validation")
        summary = {key: value for key, value in payload.items() if key not in ("adapter", "optimizer", "rng")}
        return {"receipt": receipt, "summary": summary}
    saved = _exchange(save_local, world_size, group)
    publication_context = {"path": str(Path(directory) / "COMPLETE.json") if rank == 0 else
                           f"coordinator rank 0 COMPLETE.json for step {state['progress']['optimizer_step']}",
                           "receipt": None, "status": "indeterminate"}
    def commit_coordinator():
        if rank != 0:
            return None
        summaries = [item["summary"] for item in saved]
        receipts = [item["receipt"] for item in saved]
        for index, summary in enumerate(summaries):
            _require(summary["rank"] == index and summary["world_size"] == world_size,
                     "Collected rank topology mismatch")
        manifest = _assemble_manifest(summaries, receipts)
        _validate_manifest(manifest)
        receipt = _durable_write(Path(directory) / "COMPLETE.json",
                                 lambda stream: stream.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode("utf-8")))
        publication_context.update(receipt=receipt, status="committed_acknowledgment_failed")
        commit = {**receipt, "world_size": world_size,
                  "optimizer_step": manifest["progress"]["optimizer_step"], "shards": receipts}
        if include_manifest:
            commit["manifest"] = _json_value(manifest)
        return commit
    committed = _exchange(commit_coordinator, world_size, group, publication_context=publication_context)
    return committed[0]


class CheckpointWriter:
    """At most one CPU snapshot. The writer never shares a training collective.

    Join before the next backward, before a second snapshot and on exit. Only
    a successful durable publication may announce checkpoint_committed.
    """

    def __init__(self, group, on_committed):
        import torch.distributed as dist

        if dist.is_initialized():
            _require(group is not None and group is not dist.group.WORLD,
                     "Background commits require a dedicated Gloo group")
        self._group = group
        self._on_committed = on_committed
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending = None

    def _publish(self, directory, snapshot):
        receipt = _publish_snapshot(directory, snapshot, self._group,
            lambda: _write_snapshot(directory, snapshot), include_manifest=False)
        self._on_committed(directory, receipt)
        return receipt

    def submit(self, directory, optimizer, parameters, state):
        _require(self._pending is None, "Drain the previous checkpoint first")
        world = state["world_size"]
        _control_group(state["rank"], world, self._group)
        # Snapshot failures (including a rank-local CPU OOM) must propagate
        # before any peer advances. Only exchange a small success marker.
        snapshot = None

        def freeze():
            nonlocal snapshot
            snapshot = _snapshot(optimizer, parameters, state)
            return (snapshot["progress"]["optimizer_step"], snapshot["progress"]["next_sample_index"])

        positions = _exchange(freeze, world, self._group)
        _require(len(set(positions)) == 1, "Cross-rank snapshot position mismatch")
        self._pending = self._pool.submit(self._publish, Path(directory), snapshot)

    def drain(self):
        if self._pending is not None:
            try:
                return self._pending.result()
            finally:
                self._pending = None

    def close(self):
        try:
            self.drain()
        finally:
            self._pool.shutdown(wait=True)
