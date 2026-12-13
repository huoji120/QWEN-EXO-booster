"""Independent GRPO ZeRO-1 checkpoints, with four durable owners and RL-only resume.

Only format-neutral durability, RNG and tensor validators are shared with SFT.
No SFT progress/optimizer envelope is accepted or manufactured here.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random

import torch

from .native_context_optimizer import _owner
from .native_pipeline_checkpoint import (
    _capture_rng, _validate_rng, _validate_runtime_rng, _validate_metadata,
    _validate_tensor, _validate_adam, _durable_mkdir, _durable_write, _sha256,
    _exchange, _cpu, _group_contract,
)

SHARD_SCHEMA = "native-dgx-grpo-owner-v1"
COMPLETE_SCHEMA = "native-dgx-grpo-complete-v1"


def _require(condition, message):
    if not condition:
        raise ValueError("dgx_grpo_checkpoint_" + message)


def fresh_state(rank, metadata, settings):
    names = [target + suffix for target in metadata["targets"] for suffix in (".lora_A", ".lora_B")]
    _validate_metadata(metadata, names)
    return {"schema": SHARD_SCHEMA, "rank": rank, "world_size": 4,
            "adapter_metadata": copy.deepcopy(metadata), "settings": copy.deepcopy(settings),
            "optimizer_step": 0, "consumed_batches": [],
            "parameter_ages": {name: {"birth": 0, "inactive": 0, "updates": 0}
                               for name in names if _owner(name) == rank}}

def advance_state(state, inactive, batch_sha256):
    _require(batch_sha256 not in state["consumed_batches"], "batch_already_consumed")
    _require(set(inactive) <= state["parameter_ages"].keys(), "unknown_inactive_parameter")
    state["optimizer_step"] += 1
    state["consumed_batches"].append(batch_sha256)
    for name, age in state["parameter_ages"].items():
        age["inactive" if name in inactive else "updates"] += 1


def validate_payload(payload):
    _require(isinstance(payload, dict) and payload.get("schema") == SHARD_SCHEMA, "rl_schema_required")
    _require(payload.get("world_size") == 4 and type(payload.get("rank")) is int
             and 0 <= payload["rank"] < 4, "topology")
    metadata = payload["adapter_metadata"]
    names = [target + suffix for target in metadata["targets"] for suffix in (".lora_A", ".lora_B")]
    _validate_metadata(metadata, names)
    owned = [name for name in names if _owner(name) == payload["rank"]]
    _require(payload["parameter_names"] == owned and list(payload["adapter"]) == owned
             and list(payload["parameter_ages"]) == owned, "owner_partition")
    step = payload["optimizer_step"]
    consumed = payload["consumed_batches"]
    _require(type(step) is int and step >= 0 and isinstance(consumed, list)
             and len(consumed) == step and len(set(consumed)) == step
             and all(isinstance(s, str) and len(s) == 64 for s in consumed), "progress")
    _require(isinstance(payload["settings"], dict), "settings")
    _validate_rng(payload["rng"])
    optimizer = payload["optimizer"]
    groups = optimizer["param_groups"]
    _require(len(groups) == 1 and groups[0]["params"] == list(range(len(owned))), "adam_ownership")
    expected = _group_contract(torch.optim.AdamW([torch.zeros((), requires_grad=True)],
        lr=payload["settings"]["learning_rate"], betas=(.9, .999), eps=1e-8,
        weight_decay=0., foreach=False).state_dict()["param_groups"][0])
    actual = _group_contract(groups[0])
    expected.pop("params")
    actual.pop("params")
    _require(actual == expected, "adam_settings")
    _require(set(optimizer["state"]) <= set(range(len(owned))), "adam_unknown_parameter")
    for index, name in enumerate(owned):
        shape = metadata["shapes"][name]
        _validate_tensor(payload["adapter"][name], shape, name)
        age = payload["parameter_ages"][name]
        _require(set(age) == {"birth", "inactive", "updates"}
                 and all(type(v) is int and v >= 0 for v in age.values())
                 and age["birth"] + age["inactive"] + age["updates"] == step, "parameter_age")
        if index in optimizer["state"]:
            _validate_adam(optimizer["state"][index], shape, age["updates"])
        else:
            _require(age["updates"] == 0, "missing_adam")
    return owned


def _summary(payload):
    return {key: copy.deepcopy(payload[key]) for key in
            ("rank", "world_size", "adapter_metadata", "settings", "optimizer_step",
             "consumed_batches", "parameter_names")}


def assemble_manifest(summaries, receipts, adapter_receipt):
    _require(len(summaries) == len(receipts) == 4, "four_owners_required")
    common = summaries[0]
    names = [target + suffix for target in common["adapter_metadata"]["targets"]
             for suffix in (".lora_A", ".lora_B")]
    _validate_metadata(common["adapter_metadata"], names)
    for rank, (summary, receipt) in enumerate(zip(summaries, receipts)):
        _require(summary["rank"] == rank and summary["world_size"] == 4, "owner_rank")
        _require(all(summary[key] == common[key] for key in
                     ("adapter_metadata", "settings", "optimizer_step", "consumed_batches")), "owner_divergence")
        _require(summary["parameter_names"] == [name for name in names if _owner(name) == rank], "owner_names")
        _require(receipt["file"] == f"rank-{rank:02d}.pt"
                 and type(receipt["bytes"]) is int and receipt["bytes"] > 0
                 and len(receipt["sha256"]) == 64, "receipt")
    _require(adapter_receipt["file"] == "adapter.safetensors" and len(adapter_receipt["sha256"]) == 64,
             "adapter_receipt")
    return {"schema": COMPLETE_SCHEMA, "world_size": 4,
            **{key: common[key] for key in ("adapter_metadata", "settings", "optimizer_step", "consumed_batches")},
            "owners": receipts, "adapter": adapter_receipt}


def save_checkpoint(directory, optimizer, parameters, state, save_adapter, *, group=None):
    """Durable per-host shards; rank zero exports replicated actor before commit."""
    rank = state["rank"]
    directory = Path(directory)
    def save_local():
        _durable_mkdir(directory)
        payload = {**copy.deepcopy(state), "parameter_names": list(parameters),
                   "adapter": {name: value.detach().cpu().clone() for name, value in parameters.items()},
                   "optimizer": _cpu(optimizer.state_dict()), "rng": _capture_rng()}
        validate_payload(payload)
        receipt = _durable_write(directory / f"rank-{rank:02d}.pt", lambda f: torch.save(payload, f))
        reread = torch.load(str(directory / receipt["file"]), map_location="cpu", mmap=True, weights_only=True)
        validate_payload(reread)
        _require(_sha256(directory / receipt["file"]) == receipt["sha256"], "durable_shard_changed")
        return {"summary": _summary(reread), "receipt": receipt}
    saved = _exchange(save_local, 4, group)
    def export():
        if rank != 0:
            return None
        # The callback returns bytes from the canonical serializer; no arithmetic
        # conversion or fabricated SFT optimizer state is involved in this export.
        return save_adapter(directory / "adapter.safetensors")
    adapter = _exchange(export, 4, group)[0]
    manifest = assemble_manifest([x["summary"] for x in saved], [x["receipt"] for x in saved], adapter)
    context = {"path": str(directory / "COMPLETE.json"), "receipt": None, "status": "indeterminate"}
    def publish():
        if rank == 0:
            receipt = _durable_write(directory / "COMPLETE.json", lambda f:
                f.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()))
            context.update(receipt=receipt, status="committed_acknowledgment_failed")
            return receipt
    _exchange(publish, 4, group, publication_context=context)
    def replicate():
        if rank != 0:
            _durable_write(directory / "COMPLETE.json", lambda f:
                f.write(json.dumps(manifest, sort_keys=True, allow_nan=False).encode()))
    _exchange(replicate, 4, group, publication_context=context)
    return manifest


def load_checkpoint(directory, parameters, rank, settings, metadata, actor_sha256, batch_sha256, *, group=None):
    """Validate and stage every rank before committing any weights, Adam or RNG."""
    directory = Path(directory)
    def inspect():
        manifest = json.loads((directory / "COMPLETE.json").read_text())
        _require(manifest.get("schema") == COMPLETE_SCHEMA and manifest.get("world_size") == 4, "rl_complete_required")
        _require(manifest["settings"] == settings and manifest["adapter_metadata"] == metadata, "identity_or_settings")
        _require(manifest["adapter"]["sha256"] == actor_sha256, "actor_is_not_checkpoint")
        _require(batch_sha256 not in manifest["consumed_batches"], "batch_already_consumed")
        _require(len(manifest["owners"]) == 4, "four_owners_required")
        receipt = manifest["owners"][rank]
        _require(receipt["file"] == f"rank-{rank:02d}.pt", "owner_path")
        path = directory / receipt["file"]
        _require(path.stat().st_size == receipt["bytes"] and _sha256(path) == receipt["sha256"], "owner_hash")
        payload = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
        validate_payload(payload)
        _require(payload["rank"] == rank and payload["parameter_names"] == list(parameters), "resume_owner")
        _require(all(payload[key] == manifest[key] for key in
                     ("settings", "adapter_metadata", "optimizer_step", "consumed_batches")), "resume_manifest")
        _validate_runtime_rng(payload["rng"])
        return manifest, payload
    inspected = None
    def inspect_local():
        nonlocal inspected
        inspected = inspect()
        return inspected[0]
    manifests = _exchange(inspect_local, 4, group)
    _require(all(value == manifests[0] for value in manifests), "complete_disagreement")
    manifest, payload = inspected
    staged = None
    def stage_local():
        nonlocal staged
        for name, parameter in parameters.items():
            _require(parameter.dtype == torch.float32 and list(parameter.shape) == metadata["shapes"][name], "live_parameter")
            # Prevent an independently supplied actor from replacing the committed
            # policy despite a manifest claiming its digest.
            _require(torch.equal(parameter.detach().cpu(), payload["adapter"][name]), "actor_tensor_mismatch")
        optimizer = torch.optim.AdamW(list(parameters.values()), lr=settings["learning_rate"],
            betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
        optimizer.load_state_dict(payload["optimizer"])
        placed = {name: value.to(parameters[name].device) for name, value in payload["adapter"].items()}
        numpy_state = _validate_rng(payload["rng"])
        state = {key: copy.deepcopy(value) for key, value in payload.items()
                 if key not in ("adapter", "optimizer", "rng", "parameter_names")}
        staged = optimizer, placed, numpy_state, state
    _exchange(stage_local, 4, group)
    optimizer, placed, numpy_state, state = staged
    import numpy as np
    with torch.no_grad():
        for name, value in placed.items():
            parameters[name].copy_(value)
    rng = payload["rng"]
    torch.set_rng_state(rng["torch_cpu"])
    if rng["torch_cuda"]:
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    random.setstate(rng["python"])
    np.random.set_state(numpy_state)
    return optimizer, state
