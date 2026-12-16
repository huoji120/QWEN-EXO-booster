"""Startup-only native shared/routed-expert LoRA; never imports the training model.

The schema-1 ``qwen_exo_native_mid_lora`` config field contains exactly:
``schema``, ``name``, ``adapter_path``, ``adapter_sha256``, ``base_profile``,
``base_config_sha256``, ``base_index_sha256``, and ``base_identity`` (the original
NativePLEIdentity dictionary). Paths are absolute. The candidate config is a
separate file equal to the training base after removing this field, any
validated SM120 or SM121 execution marker, and a validated default-to-YaRN
position extension; indexed shards retain original hardlinks.
Schema 2 additionally declares ``serving_ple`` for an explicitly selected NVIDIA
FP8/global-scale backend. Original adapter/base identities remain unchanged;
only the serving table binding differs, and the recorded training table payload
is not required locally. Both identities are reported separately.

Call install after the MAIN Qwen4Exp weight loader has finished, before warmup,
quantization postprocessing and graph capture. Shared projection hooks precede
SiluAndMul and the shared output gate; routed installation retains raw NVFP4
storage for the frozen W4A16 path. v2/v3 down-only, v4 full shared, v5 full
shared+routed and v6 Attention/GDN schemas are accepted strictly, never partially.
v6 covers layers 16 through 31, 35, 39, 43 or 47; earlier schemas stay at 16..31.
The caller must reject subsequent weight updates and dynamic LoRA APIs. Restart for cutover.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import torch
from torch.nn import functional as F

from qwen_exo_booster.fingerprint import _external_ple_manifest, _file_sha256
from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity, native_reader_sha256
from qwen_exo_booster.sm121_candidates import (
    sm121_kernel_candidates_enabled, sm121_joint_a_prefill_enabled,
)

from qwen_exo_booster.native_attention_lora_geometry import (
    attention_projection_targets, attention_projection_shapes,
)
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, expand_routed_targets, split_routed_target,
)
_FIELD = "qwen_exo_native_mid_lora"
_MARKER = "_qwen_exo_native_mid_lora"
_BUFFER_A = "_qwen_exo_native_mid_lora_A"
_BUFFER_B = "_qwen_exo_native_mid_lora_B"
_SCHEMA = "native-mid-lora-shared-down-v2-fp32"
_SCHEMA_BLOCK8 = "native-mid-lora-shared-down-v3-fp32-block8"
_SCHEMA_SHARED = "native-mid-lora-shared-mlp-v4-fp32-block8"
_SCHEMA_ROUTED = "native-mid-lora-shared-routed-v5-fp32-block8"
_SCHEMA_ATTENTION = "native-mid-lora-attention-gdn-v6-fp32-block8"
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_BUFFER_B_BLOCKS = "_qwen_exo_native_mid_lora_B_blocks"
_REFERENCE = "frozen NVFP4 decoded W4A16, not serving W4A4"
_MANIFEST_KEYS = frozenset({"schema", "name", "adapter_path", "adapter_sha256",
    "base_profile", "base_config_sha256", "base_index_sha256", "base_identity"})
_CONFIG_KEYS = frozenset({"first_layer", "last_layer", "rank", "alpha",
    "gradient_checkpointing", "checkpoint_group_size", "offload_checkpoints"})
_TARGETS = tuple(f"model.layers.{i}.mlp.shared_expert.down_proj" for i in range(16, 32))
# Full rank16 v7 contains 393,712 FP32 tensors, bounded below 11 GiB.
_MAX_ADAPTER_BYTES = 11 * 1024 * 1024 * 1024
# Match the safetensors reader ceiling; migration preflights actual header size.
_MAX_HEADER_BYTES = 100_000_000
_V6_LAST_LAYERS = (31, 35, 39, 43, 47)
_LOGGER = logging.getLogger(__name__)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"native_mid_lora_duplicate_json_key: {key}")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"native_mid_lora_nonfinite_json: {value}")


def _json(value):
    return json.loads(value, object_pairs_hook=_object, parse_constant=_bad_constant)


def _same_json(left, right):
    # JSON true is not the number 1, despite Python container equality.
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hash(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"native_mid_lora_invalid_sha256: {label}")
    return value


def _absolute(value, label):
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        raise ValueError(f"native_mid_lora_absolute_path_required: {label}")
    return Path(value).resolve(strict=True)


def _inside(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("native_mid_lora_invalid_checkpoint_shard")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("native_mid_lora_checkpoint_shard_escapes_profile")
    return path


@dataclass(frozen=True, slots=True)
class NativeMidLoraManifest:
    name: str
    adapter_path: Path
    adapter_sha256: str
    profile: Path
    profile_config_sha256: str
    base_profile: Path
    base_config_sha256: str
    base_index_sha256: str
    base_identity_fingerprint: str
    targets: tuple[str, ...]
    rank: int
    alpha: float
    schema: str
    routed_rank: int
    routed_alpha: float
    _base_config_json: str = field(repr=False)
    _tensors: Mapping[str, torch.Tensor] = field(repr=False, compare=False)
    attention_rank: int = 0
    attention_alpha: float = 16.0
    inference_multiplier: float = 1.0
    first_layer: int = 16
    last_layer: int = 31
    serving_ple: Mapping[str, Any] | None = None

    def report(self) -> dict[str, Any]:
        """Identity evidence only; installation does not claim a forward occurred."""
        shared = tuple(name for name in self.targets if ".shared_expert." in name)
        routed_count = sum(".mlp.experts." in name for name in self.targets)
        attention_count = len(self.targets) - len(shared) - routed_count
        return {"name": self.name, "adapter_sha256": self.adapter_sha256,
            "target_count": len(self.targets), "targets": list(self.targets),
            "base_identity_fingerprint": self.base_identity_fingerprint,
            "serving_ple": dict(self.serving_ple) if self.serving_ple is not None else None,
            "profile_config_sha256": self.profile_config_sha256,
            "rank": self.rank, "alpha": self.alpha,
            "first_layer": self.first_layer, "last_layer": self.last_layer,
            "adapter_schema": self.schema, "tensor_count": len(self._tensors),
            "shared_target_count": len(shared), "shared_tensor_count": 2 * len(shared),
            "routed_target_count": routed_count, "routed_tensor_count": 2 * routed_count,
            "routed_layer_count": self.last_layer - self.first_layer + 1 if routed_count else 0,
            "routed_experts_per_layer": 512 if routed_count else 0,
            "routed_rank": self.routed_rank, "routed_alpha": self.routed_alpha,
            "shared_rank": self.rank, "shared_alpha": self.alpha,
            "attention_target_count": attention_count, "attention_tensor_count": 2 * attention_count,
            "attention_rank": self.attention_rank, "attention_alpha": self.attention_alpha,
            "inference_multiplier": self.inference_multiplier,
            "multiplier_application": "fp32_B_copy_before_projection",
            "attention_arithmetic": "two_rank8_blocks_bf16_before_scale" if attention_count else None,
            "routed_arithmetic": ("ordered_fp32_rank4_blocks_bf16_before_scale"
                if self.routed_rank > 4 else "fp32_rank4_bf16_before_scale") if routed_count else None,
            "arithmetic": "four_rank8_blocks" if self.rank == 32 else "rank8",
            "startup_only": True}

def _inference_manifest(manifest: NativeMidLoraManifest) -> NativeMidLoraManifest:
    """Scale private B copies once, before every ordinary/fused/graph packing path."""
    raw = os.getenv("QWEN_EXO_NATIVE_LORA_MULTIPLIER", "1.0")
    try:
        multiplier = float(raw)
    except ValueError as exc:
        raise ValueError("native_mid_lora_inference_multiplier_invalid") from exc
    if not math.isfinite(multiplier) or not 0 < multiplier <= 2:
        raise ValueError("native_mid_lora_inference_multiplier_invalid")
    if manifest.inference_multiplier != 1.0:
        raise ValueError("native_mid_lora_inference_multiplier_already_applied")
    if multiplier == 1.0:
        return manifest
    tensors = dict(manifest._tensors)
    for name, tensor in manifest._tensors.items():
        if name.endswith(".lora_B"):
            scaled = tensor * multiplier
            if not bool(torch.isfinite(scaled).all()):
                raise ValueError("native_mid_lora_scaled_tensor_nonfinite")
            tensors[name] = scaled
    effective = replace(manifest, _tensors=MappingProxyType(tensors),
                        inference_multiplier=multiplier)
    _LOGGER.info("Native mid LoRA inference multiplier=%s adapter_sha256=%s "
                 "application=fp32_B_copy_before_projection targets=%s",
                 multiplier, manifest.adapter_sha256, len(manifest.targets))
    return effective



def _adapter_layer_range(schema, config):
    if config is None and schema in (_SCHEMA, _SCHEMA_BLOCK8, _SCHEMA_SHARED, _SCHEMA_ROUTED):
        return 16, 31
    if not isinstance(config, dict):
        raise ValueError("native_mid_lora_adapter_config_invalid")
    first, last = config.get("first_layer"), config.get("last_layer")
    if type(first) is not int or first != 16:
        raise ValueError("native_mid_lora_unsupported_adapter_config: first_layer")
    allowed_last = _V6_LAST_LAYERS if schema in (_SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA) else (31,)
    if type(last) is not int or last not in allowed_last:
        raise ValueError("native_mid_lora_unsupported_adapter_config: last_layer")
    return first, last


def _adapter_targets(schema, config=None, text=None):
    first, last = _adapter_layer_range(schema, config)
    if schema in (_SCHEMA, _SCHEMA_BLOCK8):
        return _TARGETS
    shared = tuple(f"model.layers.{i}.mlp.shared_expert.{projection}"
        for i in range(first, last + 1) for projection in _PROJECTIONS)
    if schema == _SCHEMA_SHARED:
        return shared
    if schema in (_SCHEMA_ROUTED, _SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
        routed_rank = config.get("routed_rank") if schema == ROUTED_BLOCK_SCHEMA else 4
        targets = shared + tuple(target
            for i in range(first, last + 1) for expert in range(512) for projection in _PROJECTIONS
            for target in expand_routed_targets(f"model.layers.{i}.mlp.experts.{expert}.{projection}", routed_rank))
        if schema in (_SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
            if not isinstance(config, dict) or not isinstance(text, dict):
                raise ValueError("native_mid_lora_attention_geometry_missing")
            targets += tuple(attention_projection_shapes(config, text))
        return targets
    raise ValueError("native_mid_lora_adapter_metadata_mismatch")


def _adapter_header(header, identity, text, data_size):
    """Validate the complete canonical inventory before exposing any tensor views."""
    strings = header.get("__metadata__")
    if (not isinstance(strings, dict) or set(strings) != {"native_mid_lora"}
            or not isinstance(strings["native_mid_lora"], str)):
        raise ValueError("native_mid_lora_adapter_metadata_missing")
    metadata = _json(strings["native_mid_lora"])
    if (not isinstance(metadata, dict) or set(metadata) != {"schema", "identity", "config",
            "targets", "shapes", "adapter_dtype", "weight_reference"}
            or not _same_json(metadata["identity"], identity)
            or metadata["adapter_dtype"] != "torch.float32"
            or metadata["weight_reference"] != _REFERENCE):
        raise ValueError("native_mid_lora_adapter_metadata_mismatch")
    schema = metadata["schema"]
    config = metadata["config"]
    targets = _adapter_targets(schema, config, text)
    if metadata["targets"] != list(targets):
        raise ValueError("native_mid_lora_adapter_metadata_mismatch")
    keys = _CONFIG_KEYS | ({"target_modules"} if schema in (_SCHEMA_SHARED, _SCHEMA_ROUTED, _SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA) else set())
    if schema in (_SCHEMA_ROUTED, _SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
        keys |= {"routed_rank", "routed_alpha"}
    if schema in (_SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
        keys |= {"attention_rank", "attention_alpha"}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError("native_mid_lora_adapter_config_invalid")
    _adapter_layer_range(schema, config)
    rank = config["rank"]
    if type(rank) is not int or rank != (8 if schema == _SCHEMA else 32):
        raise ValueError("native_mid_lora_unsupported_rank_arithmetic")
    if (type(config["alpha"]) not in (int, float) or config["alpha"] != 16.0
            or type(config["gradient_checkpointing"]) is not bool
            or type(config["offload_checkpoints"]) is not bool
            or type(config["checkpoint_group_size"]) is not int
            or not 1 <= config["checkpoint_group_size"] <= text["num_hidden_layers"]
            or ("target_modules" in config and config["target_modules"] != list(_PROJECTIONS))):
        raise ValueError("native_mid_lora_adapter_config_invalid")
    if schema in (_SCHEMA_ROUTED, _SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
        allowed_ranks = (8, 16) if schema == ROUTED_BLOCK_SCHEMA else (4,)
        if (type(config["routed_rank"]) is not int or config["routed_rank"] not in allowed_ranks
                or type(config["routed_alpha"]) not in (int, float)
                or config["routed_alpha"] != 2 * config["routed_rank"]
                or type(text.get("num_experts")) is not int or text["num_experts"] != 512
                or type(text.get("moe_intermediate_size")) is not int or text["moe_intermediate_size"] != 640):
            raise ValueError("native_mid_lora_routed_geometry_invalid")
    attention_shapes = {}
    if schema in (_SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA):
        if (type(config["attention_rank"]) is not int or config["attention_rank"] != 16
                or type(config["attention_alpha"]) not in (int, float)
                or config["attention_alpha"] != 16.0):
            raise ValueError("native_mid_lora_attention_config_invalid")
        attention_shapes = attention_projection_shapes(config, text)
    shapes = {}
    for name in targets:
        routed = ".mlp.experts." in name
        if name in attention_shapes:
            r = config["attention_rank"]
            outputs, inputs = attention_shapes[name]
        else:
            r = 4 if routed else rank
            width = text["moe_intermediate_size"] if routed else text["shared_expert_intermediate_size"]
            base_target = split_routed_target(name)[0] if routed else name
            inputs, outputs = (width, text["hidden_size"]) if base_target.endswith("down_proj") else (text["hidden_size"], width)
        shapes[name + ".lora_A"] = [r, inputs]
        shapes[name + ".lora_B"] = [outputs, r]
    if not _same_json(metadata["shapes"], shapes) or set(header) != set(shapes) | {"__metadata__"}:
        raise ValueError("native_mid_lora_adapter_tensor_set_mismatch")
    ranges = []
    for name, shape in shapes.items():
        entry = header[name]
        if (not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}
                or entry["dtype"] != "F32" or not _same_json(entry["shape"], shape)):
            raise ValueError(f"native_mid_lora_adapter_tensor_header_invalid: {name}")
        offsets = entry["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)
                or not 0 <= offsets[0] < offsets[1] <= data_size
                or offsets[0] % 4 or offsets[1] - offsets[0] != 4 * math.prod(shape)):
            raise ValueError(f"native_mid_lora_adapter_tensor_offsets_invalid: {name}")
        ranges.append((offsets[0], offsets[1], name))
    end = 0
    for start, stop, name in sorted(ranges):
        if start != end:
            raise ValueError("native_mid_lora_adapter_tensor_offsets_not_contiguous")
        end = stop
    if end != data_size:
        raise ValueError("native_mid_lora_adapter_tensor_trailing_data")
    return metadata, shapes, ranges


def _adapter(path, expected_hash, identity, text):
    # One owned writable snapshot backs all tensor views. Hashing, header parsing
    # and tensor reads see exactly the same bytes, without another full-size copy or
    # a live mmap that a later file write could change after validation.
    with path.open("rb") as source:
        size = source.seek(0, 2)
        if not 8 <= size <= _MAX_ADAPTER_BYTES:
            raise ValueError("native_mid_lora_adapter_file_size_invalid")
        source.seek(0)
        payload = bytearray(size)
        view = memoryview(payload)
        position = 0
        while position < size:
            count = source.readinto(view[position:])
            if not count:
                raise ValueError("native_mid_lora_adapter_changed_during_read")
            position += count
        if source.read(1):
            raise ValueError("native_mid_lora_adapter_changed_during_read")
    if _digest(payload) != expected_hash:
        raise ValueError("native_mid_lora_adapter_sha256_mismatch")
    header_size = struct.unpack_from("<Q", payload)[0]
    if not 0 < header_size <= min(size - 8, _MAX_HEADER_BYTES) or header_size % 8:
        raise ValueError("native_mid_lora_adapter_header_invalid")
    header = _json(payload[8:8 + header_size])
    if not isinstance(header, dict):
        raise ValueError("native_mid_lora_adapter_header_invalid")
    metadata, shapes, ranges = _adapter_header(header, identity, text, size - 8 - header_size)
    tensors = {}
    for start, stop, name in ranges:
        tensor = torch.frombuffer(payload, dtype=torch.float32, count=(stop - start) // 4,
            offset=8 + header_size + start).reshape(shapes[name])
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"native_mid_lora_adapter_tensor_invalid: {name}")
        tensors[name] = tensor
    return MappingProxyType(tensors), metadata


def _execution_base_config(config, original=None):
    """Normalize validated execution changes against the original training base.

    Fast execution and YaRN profiles retain distinct on-disk fingerprints;
    neither may rewrite the adapter's recorded identity or original weights.
    YaRN may extend only an unscaled original, preserving every other RoPE field.
    """
    from qwen_exo_booster.sm120_profile import SM120_PROFILE_KEY, sm120_profile_enabled
    from qwen_exo_booster.sm121_dense_profile import (
        SM121_DENSE_PROFILE_KEY, sm121_dense_profile_enabled,
    )

    candidate = {key: value for key, value in config.items() if key != _FIELD}
    if sm121_dense_profile_enabled(candidate):
        candidate.pop(SM121_DENSE_PROFILE_KEY, None)
        if isinstance(candidate.get("text_config"), dict):
            candidate["text_config"] = {
                key: value for key, value in candidate["text_config"].items()
                if key != SM121_DENSE_PROFILE_KEY
            }
    if sm120_profile_enabled(candidate):
        candidate.pop(SM120_PROFILE_KEY, None)
        if isinstance(candidate.get("text_config"), dict):
            candidate["text_config"] = {key: value for key, value in candidate["text_config"].items()
                                        if key != SM120_PROFILE_KEY}
    if isinstance(original, dict):
        base_text = original.get("text_config")
        text = candidate.get("text_config")
        if isinstance(base_text, dict) and isinstance(text, dict):
            base_rope = base_text.get("rope_parameters")
            rope = text.get("rope_parameters")
            if (isinstance(base_rope, dict) and isinstance(rope, dict)
                    and base_rope.get("rope_type") == "default"
                    and not any(key in base_rope for key in
                                ("factor", "original_max_position_embeddings"))
                    and rope.get("rope_type") == "yarn"):
                factor = rope.get("factor")
                base_length = base_text.get("max_position_embeddings")
                length = text.get("max_position_embeddings")
                expected_rope = dict(base_rope, rope_type="yarn", factor=factor,
                                     original_max_position_embeddings=base_length)
                if (type(factor) in (int, float) and math.isfinite(factor) and factor > 1
                        and type(base_length) is int and base_length > 0
                        and type(length) is int and length == base_length * factor
                        and type(rope.get("original_max_position_embeddings")) is int
                        and _same_json(rope, expected_rope)):
                    candidate["text_config"] = dict(
                        text, max_position_embeddings=base_length,
                        rope_parameters=base_rope,
                    )
    return candidate


def _validate_serving_ple(config, original, identity):
    """Validate a separately bound existing backend, not a replacement training identity."""
    from qwen_exo_booster.sm120_profile import native_lora_serving_ple_path
    from sglang.srt.models.qwen4_ple_nvme import PLEManifest

    binding = config[_FIELD]["serving_ple"]
    root = Path(native_lora_serving_ple_path(config))
    serving_config = _json((root / "config.json").read_bytes())
    expected_config = dict(original)
    expected_config.pop("qwen_exo_native_ple", None)
    if (_FIELD in serving_config or "qwen_exo_native_ple" in serving_config
            or not _same_json(_execution_base_config(serving_config), expected_config)
            or (root / "native-ple.json").exists()):
        raise ValueError("native_mid_lora_serving_ple_config_mismatch")
    table = _inside(root, binding["file"])
    manifest = PLEManifest.from_snapshot(root, expected_shards=original["text_config"]["split_ngram_parts"])
    if (manifest.storage != "fp8_e4m3" or manifest.scale_is_per_row
            or manifest.total_rows != identity["num_embeddings"]
            or manifest.embedding_dim != identity["head_dim"]
            or any(not shard.path.samefile(table) for shard in manifest.shards)
            or _file_sha256(table) != binding["sha256"]
            or native_reader_sha256(root, identity["layer_id"]) != identity["reader_sha256"]):
        raise ValueError("native_mid_lora_serving_ple_identity_mismatch")
    scale_name = manifest.prefix + ".weight_scale"
    header, data_start, file_size = PLEManifest._read_header(table)
    record = header.get(scale_name)
    if not isinstance(record, dict) or record.get("shape") != [1]:
        raise ValueError("native_mid_lora_serving_ple_global_scale_missing")
    dtype = record.get("dtype")
    width = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
    offsets = record.get("data_offsets")
    if (width is None or not isinstance(offsets, list) or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
            or not 0 <= offsets[0] < offsets[1]
            or offsets[1] - offsets[0] != width
            or data_start + offsets[1] > file_size):
        raise ValueError("native_mid_lora_serving_ple_global_scale_invalid")
    with table.open("rb") as source:
        source.seek(data_start + offsets[0])
        encoded = source.read(width)
    if len(encoded) != width:
        raise ValueError("native_mid_lora_serving_ple_global_scale_truncated")
    if dtype == "BF16":
        scale = struct.unpack("<f", struct.pack("<I", struct.unpack("<H", encoded)[0] << 16))[0]
    else:
        scale = struct.unpack("<e" if dtype == "F16" else "<f", encoded)[0]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("native_mid_lora_serving_ple_global_scale_invalid")
    return MappingProxyType(dict(binding, model_path=str(root),
                                 scale_tensor=scale_name, global_scale=scale))


def load_manifest(profile: str | Path) -> NativeMidLoraManifest | None:
    """Validate the original profile and exact adapter entirely on CPU.

    Absence is the sole disabled state; a present null/false/malformed field is
    rejected. There is deliberately no metadata-only bypass of tensor checks.
    """
    root = Path(profile).resolve(strict=True)
    config_bytes = (root / "config.json").read_bytes()
    config = _json(config_bytes)
    if not isinstance(config, dict):
        raise ValueError("native_mid_lora_model_config_invalid")
    if _FIELD not in config:
        return None
    declared = config[_FIELD]
    schema = declared.get("schema") if isinstance(declared, dict) else None
    keys = _MANIFEST_KEYS | ({"serving_ple"} if schema == 2 else set())
    if (not isinstance(declared, dict) or set(declared) != keys
            or type(schema) is not int or schema not in (1, 2)):
        raise ValueError("native_mid_lora_manifest_schema_invalid")
    name = declared["name"]
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name) is None:
        raise ValueError("native_mid_lora_manifest_name_invalid")
    base = _absolute(declared["base_profile"], "base_profile")
    adapter_path = _absolute(declared["adapter_path"], "adapter_path")
    adapter_hash = _hash(declared["adapter_sha256"], "adapter_sha256")
    config_hash = _hash(declared["base_config_sha256"], "base_config_sha256")
    index_hash = _hash(declared["base_index_sha256"], "base_index_sha256")
    if root == base or (root / "config.json").samefile(base / "config.json"):
        raise ValueError("native_mid_lora_candidate_requires_separate_config")
    original_bytes = (base / "config.json").read_bytes()
    if _digest(original_bytes) != config_hash:
        raise ValueError("native_mid_lora_base_config_sha256_mismatch")
    original = _json(original_bytes)
    expected_config = dict(original) if isinstance(original, dict) else None
    if schema == 2 and expected_config is not None:
        expected_config.pop("qwen_exo_native_ple", None)
    if (not isinstance(original, dict) or _FIELD in original
            or not _same_json(_execution_base_config(config, original), expected_config)):
        raise ValueError("native_mid_lora_candidate_changed_base_config")
    if (original.get("architectures") != ["Qwen4ExpForConditionalGeneration"]
            or original.get("model_type") != "qwen4_exp"
            or "qwen_exo_runtime_lora" in original):
        raise ValueError("native_mid_lora_base_model_unsupported")
    text = original.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("native_mid_lora_base_text_config_invalid")
    for key, expected in (("hidden_size", 2560), ("shared_expert_intermediate_size", 640),
            ("num_hidden_layers", 48), ("hc_count", 4)):
        if type(text.get(key)) is not int or text[key] != expected:
            raise ValueError(f"native_mid_lora_base_geometry_unsupported: {key}")
    index_bytes = (base / "model.safetensors.index.json").read_bytes()
    if (_digest(index_bytes) != index_hash
            or _file_sha256(root / "model.safetensors.index.json") != index_hash):
        raise ValueError("native_mid_lora_base_index_sha256_mismatch")
    index = _json(index_bytes)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("native_mid_lora_base_weight_index_invalid")
    for shard in set(weight_map.values()):
        if not _inside(root, shard).samefile(_inside(base, shard)):
            raise ValueError("native_mid_lora_candidate_requires_original_weight_shards")
    for target_name in _TARGETS:
        if "model.language_model." + target_name[len("model."):] + ".weight" not in weight_map:
            raise ValueError(f"native_mid_lora_base_target_missing: {target_name}")
    # Schema 2 retains the hash-bound training manifest/reader metadata, while
    # the explicitly selected serving backend owns the actual table payload.
    if schema == 1:
        _external_ple_manifest(base, original)
    _external_ple_manifest(root, config)
    base_identity = NativePLEIdentity.from_profile(base)
    expected_identity = base_identity.to_dict()
    if (not _same_json(declared["base_identity"], expected_identity)
            or expected_identity["model_config_sha256"] != config_hash
            or expected_identity["index_sha256"] != index_hash):
        raise ValueError("native_mid_lora_original_identity_mismatch")
    serving_ple = None
    if schema == 2:
        serving_ple = _validate_serving_ple(config, original, expected_identity)
    else:
        candidate_identity = NativePLEIdentity.from_profile(root).to_dict()
        if candidate_identity["model_config_sha256"] != _digest(config_bytes):
            raise ValueError("native_mid_lora_candidate_config_changed_during_load")
        candidate_identity["model_config_sha256"] = config_hash
        if not _same_json(candidate_identity, expected_identity):
            raise ValueError("native_mid_lora_candidate_native_ple_identity_mismatch")
    tensors, metadata = _adapter(adapter_path, adapter_hash, expected_identity, text)
    for target_name in metadata["targets"]:
        routed_target = split_routed_target(target_name)
        base_target = routed_target[0] if routed_target is not None else target_name
        if "model.language_model." + base_target[len("model."):] + ".weight" not in weight_map:
            raise ValueError(f"native_mid_lora_base_target_missing: {base_target}")
    adapter_config = metadata["config"]
    return NativeMidLoraManifest(name, adapter_path, adapter_hash, root,
        _digest(config_bytes), base, config_hash, index_hash, base_identity.fingerprint(),
        tuple(metadata["targets"]), adapter_config["rank"], 16.0, metadata["schema"],
        adapter_config.get("routed_rank", 0), adapter_config.get("routed_alpha", 0.0),
        json.dumps(original, sort_keys=True, allow_nan=False), tensors,
        adapter_config.get("attention_rank", 0), adapter_config.get("attention_alpha", 16.0),
        first_layer=adapter_config["first_layer"], last_layer=adapter_config["last_layer"],
        serving_ple=serving_ple)


def _block_delta(inputs, a, b, blocks):
    if a.shape[0] != 32:
        return F.linear(F.linear(inputs, a), b)
    # Large-row SM121 joint-A is independently opt-in because FP32 rounding
    # differs. Keep the original rank8 B products and left-associated sum.
    if (inputs.device.type == "cuda" and inputs.dtype == torch.float32
            and inputs.ndim == 2 and inputs.is_contiguous() and a.is_contiguous()
            and not torch.is_grad_enabled()
            and not torch.backends.cuda.matmul.allow_tf32
            and (a.shape[1], b.shape[0]) in ((640, 2560), (2560, 640))
            and 1 <= inputs.shape[0] <= 1024
            and torch.cuda.is_available()
            and (((capability := torch.cuda.get_device_capability(inputs.device)) == (12, 0)
                  and (inputs.shape[0] <= 8
                       or (inputs.shape[0] == 1024 and a.shape[1] == 2560)))
                 or (capability == (12, 1) and sm121_kernel_candidates_enabled()
                     and (inputs.shape[0] <= 8
                          or (inputs.shape[0] >= 128 and sm121_joint_a_prefill_enabled()))))):
        projected = F.linear(inputs, a)
        delta = F.linear(projected[:, :8], blocks[0])
        for index in (1, 2, 3):
            delta = delta + F.linear(projected[:, index * 8:(index + 1) * 8], blocks[index])
        return delta
    delta = F.linear(F.linear(inputs, a[:8]), blocks[0])
    for index in (1, 2, 3):
        delta = delta + F.linear(F.linear(inputs, a[index * 8:(index + 1) * 8]), blocks[index])
    return delta


def _gate_up_hook(scale, target, adapter_name, adapter_sha256):
    observed = False
    def apply(module, args, kwargs, output, *, fuse_silu=False):
        nonlocal observed
        hidden = args[0] if args else kwargs["input_"]
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError("native_mid_lora_projection_output_contract_changed")
        result, bias = output
        if (hidden.dtype != torch.bfloat16 or result.dtype != torch.bfloat16
                or hidden.shape[-1] != 2560 or result.shape[-1] != 1280):
            raise RuntimeError("native_mid_lora_projection_activation_contract_changed")
        deltas = []
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            inputs = hidden.to(torch.float32)
            for suffix in ("_gate", "_up"):
                a = getattr(module, _BUFFER_A + suffix)
                b = getattr(module, _BUFFER_B + suffix)
                if (a.dtype != torch.float32 or b.dtype != torch.float32
                        or hidden.device != a.device or result.device != a.device):
                    raise RuntimeError("native_mid_lora_projection_activation_contract_changed")
                deltas.append(_block_delta(inputs, a, b, getattr(module, _BUFFER_B_BLOCKS + suffix)))
        if not observed and result.numel() and (
                result.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()):
            _LOGGER.info("Native mid LoRA first eager application name=%s sha256=%s "
                "target=%s gate_fp32_delta_l1=%s up_fp32_delta_l1=%s", adapter_name,
                adapter_sha256, target, float(deltas[0].detach().abs().sum().item()),
                float(deltas[1].detach().abs().sum().item()))
            observed = True
        if fuse_silu:
            from sglang.jit_kernel.native_shared_lora import shared_lora_silu
            return shared_lora_silu(result, deltas[0], deltas[1], scale)
        # The hook runs on the merged linear, before SiluAndMul consumes it.
        # Each projection keeps its own ordered block8 products and cast point.
        gate = result[..., :640] + deltas[0].to(result.dtype) * scale
        up = result[..., 640:] + deltas[1].to(result.dtype) * scale
        return torch.cat((gate, up), dim=-1), bias
    # The MLP dispatcher consumes this exact registered hook once, only when
    # the projection has no other hooks and is native INT8. Ordinary callers
    # retain the original tuple/concatenation path and all cast boundaries.
    if scale == 0.5:
        apply._qwen_exo_native_shared_silu = (
            lambda module, args, kwargs, output: apply(
                module, args, kwargs, output, fuse_silu=True))
    return apply


def _routed_observer(name, sha256, layer_id, rank, alpha):
    def observe(*_args, **_kwargs):
        _LOGGER.info("Native routed LoRA first eager application name=%s sha256=%s "
            "layer=%s experts=512 rank=%s alpha=%s", name, sha256, layer_id, rank, alpha)
    return observe


def _residual_hook(scale, target, adapter_name, adapter_sha256):
    observed = False
    def apply(module, args, kwargs, output):
        nonlocal observed
        hidden = args[0] if args else kwargs["input_"]
        # Captured execution uses tensor metadata and fixed resident buffers.
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError("native_mid_lora_projection_output_contract_changed")
        result, bias = output
        a, b = getattr(module, _BUFFER_A), getattr(module, _BUFFER_B)
        if (hidden.dtype != torch.bfloat16 or result.dtype != torch.bfloat16
                or a.dtype != torch.float32 or b.dtype != torch.float32
                or hidden.device != a.device or result.device != a.device
                or hidden.shape[-1] != a.shape[1] or result.shape[-1] != b.shape[0]):
            raise RuntimeError("native_mid_lora_projection_activation_contract_changed")
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            inputs = hidden.to(torch.float32)
            delta = _block_delta(inputs, a, b, getattr(module, _BUFFER_B_BLOCKS, None))
        if not observed and delta.numel() and (
                delta.device.type != "cuda" or not torch.cuda.is_current_stream_capturing()):
            # Exactly one eager observation per target; never item()/logging
            # during capture. A legitimate zero-input application may report 0.
            delta_l1 = float(delta.detach().abs().sum().item())
            _LOGGER.info("Native mid LoRA first eager application name=%s sha256=%s "
                "target=%s fp32_delta_l1=%s", adapter_name, adapter_sha256, target, delta_l1)
            observed = True
        # Match the training reference's cast-before-scale boundary exactly.
        return result + delta.to(result.dtype) * scale, bias
    return apply


def _routed_layer_tensors(manifest, layer_id):
    tensors = {}
    for expert in range(512):
        projections = {}
        for projection in _PROJECTIONS:
            target = f"model.layers.{layer_id}.mlp.experts.{expert}.{projection}"
            targets = expand_routed_targets(target, manifest.routed_rank)
            for suffix in ("A", "B"):
                leaves = tuple(manifest._tensors[name + ".lora_" + suffix] for name in targets)
                projections[projection.removesuffix("_proj") + "_" + suffix.lower()] = (
                    leaves[0] if manifest.routed_rank == 4 else leaves)
        tensors[expert] = projections
    return tensors


def _install_serving_ple_scale(model, manifest):
    """Bind the selected checkpoint table's scalar before any forward or graph capture."""
    from sglang.srt.models.qwen4_ple_nvme import NVMePLEEmbedding, PLESourceIdentity

    binding = manifest.serving_ple
    name = binding["scale_tensor"].replace("model.language_model.", "model.", 1)
    module = model.get_submodule(name.removesuffix(".weight_scale"))
    buffer = getattr(module, "weight_scale", None)
    table = Path(binding["model_path"]) / binding["file"]
    if (not isinstance(module, NVMePLEEmbedding)
            or module.source_identity is not PLESourceIdentity.CHECKPOINT_FP8
            or not isinstance(buffer, torch.Tensor)
            or tuple(buffer.shape) != (1,) or buffer.dtype != torch.bfloat16
            or not module.manifest.shards
            or any(not shard.path.samefile(table) for shard in module.manifest.shards)):
        raise ValueError("native_mid_lora_serving_ple_scale_buffer_mismatch")
    previous = buffer.detach().clone()

    def rollback():
        with torch.no_grad():
            buffer.copy_(previous)

    try:
        with torch.no_grad():
            buffer.fill_(binding["global_scale"])
        actual = float(buffer.item())
        if not math.isfinite(actual) or actual <= 0:
            raise ValueError("native_mid_lora_serving_ple_scale_not_representable")
    except BaseException:
        rollback()
        raise
    _LOGGER.info("Native existing PLE global scale bound: tensor=%s scale=%s table_sha256=%s adapter_sha256=%s",
                 name, actual, binding["sha256"], manifest.adapter_sha256)
    return rollback


def install(model, profile: str | Path, tp_size: int, pp_size: int) -> dict[str, Any] | None:
    """Attach once, transactionally; return identity, never execution evidence.

    Shared validation/copies precede registration. Routed installation retains
    the quantizer's original packed weights. Any attachment failure rolls back
    hooks, buffers and routed quantizer state; unsupported paths fail closed.
    """
    if hasattr(model, _MARKER):
        raise RuntimeError("native_mid_lora_already_installed_restart_required")
    manifest = load_manifest(profile)
    if manifest is None:
        return None
    if manifest.serving_ple is not None:
        actual_ple = os.environ.get("SGLANG_QWEN4_PLE_NVME_PATH", "")
        if (not actual_ple or Path(actual_ple).resolve() != Path(manifest.serving_ple["model_path"])):
            raise ValueError("native_mid_lora_serving_ple_runtime_path_mismatch")
    if type(tp_size) is not int or type(pp_size) is not int or (tp_size, pp_size) != (1, 1):
        raise ValueError("native_mid_lora_requires_tp1_pp1")
    if (type(model).__name__ != "Qwen4ExpForConditionalGeneration"
            or type(model).__module__ != "sglang.srt.models.qwen4_exp"
            or getattr(model, "is_nextn", False) or getattr(model, "is_draft_worker", False)):
        raise ValueError("native_mid_lora_requires_main_qwen4_model_not_draft")
    manifest = _inference_manifest(manifest)
    core = getattr(model, "model", None)
    layers = getattr(core, "layers", ())
    if (len(layers) != 48 or getattr(core, "start_layer", None) != 0
            or getattr(core, "end_layer", None) != 48):
        raise ValueError("native_mid_lora_requires_complete_main_layer_range")
    original = _json(manifest._base_config_json)["text_config"]
    model_config = getattr(model, "config", None)
    for key in ("hidden_size", "shared_expert_intermediate_size", "num_hidden_layers", "hc_count"):
        if getattr(model_config, key, None) != original[key]:
            raise ValueError(f"native_mid_lora_runtime_geometry_mismatch: {key}")
    staged, routed_layers = [], []
    seen = set()
    full_shared = manifest.schema in (_SCHEMA_SHARED, _SCHEMA_ROUTED, _SCHEMA_ATTENTION, ROUTED_BLOCK_SCHEMA)
    if manifest.routed_rank:
        for key in ("moe_intermediate_size", "num_experts"):
            if getattr(model_config, key, None) != original[key]:
                raise ValueError(f"native_mid_lora_runtime_geometry_mismatch: {key}")
    for layer_id in range(manifest.first_layer, manifest.last_layer + 1):
        layer = layers[layer_id]
        mlp = getattr(layer, "mlp", None)
        prefix = f"model.layers.{layer_id}.mlp.shared_expert"
        if (getattr(layer, "is_nextn", False) or getattr(mlp, "is_nextn", False)
                or getattr(mlp, "num_fused_shared_experts", 0) != 0
                or getattr(mlp, "enable_shared_expert_fusion", False)
                or getattr(mlp, "tp_size", None) != 1):
            raise ValueError(f"native_mid_lora_fused_sharded_or_draft_target: {prefix}")
        shared = getattr(mlp, "shared_expert", None)
        for merged in ((False, True) if full_shared else (False,)):
            attr = "gate_up_proj" if merged else "down_proj"
            name = prefix + "." + attr
            projection = getattr(shared, attr, None)
            inputs, outputs = (2560, 1280) if merged else (640, 2560)
            expected_class = "MergedColumnParallelLinear" if merged else "RowParallelLinear"
            if (projection is None or type(projection).__name__ != expected_class
                    or type(projection).__module__ != "sglang.srt.layers.linear"
                    or getattr(projection, "tp_size", None) != 1
                    or getattr(projection, "tp_rank", None) != 0
                    or getattr(projection, "input_size", None) != inputs
                    or getattr(projection, "output_size", None) != outputs
                    or (not merged and getattr(projection, "input_size_per_partition", None) != inputs)
                    or (merged and (getattr(projection, "output_sizes", None) != [640, 640]
                        or getattr(projection, "output_partition_sizes", None) != [640, 640]))
                    or id(projection) in seen):
                raise ValueError(f"native_mid_lora_projection_geometry_invalid: {name}")
            suffixes = ("_gate", "_up") if merged else ("",)
            buffer_names = tuple(key + suffix for suffix in suffixes
                for key in (_BUFFER_A, _BUFFER_B, _BUFFER_B_BLOCKS))
            if any(hasattr(projection, key) for key in (*buffer_names, _MARKER)):
                raise RuntimeError(f"native_mid_lora_projection_already_adapted: {name}")
            weight = getattr(projection, "weight", None)
            if (not isinstance(weight, torch.Tensor) or weight.device.type not in {"cpu", "cuda"}
                    or tuple(weight.shape) != (outputs, inputs) or weight.dtype != torch.bfloat16):
                raise ValueError(f"native_mid_lora_projection_weight_invalid: {name}")
            seen.add(id(projection))
            buffers = {}
            for suffix in suffixes:
                target = prefix + "." + (suffix[1:] + "_proj" if merged else "down_proj")
                a = manifest._tensors[target + ".lora_A"].to(device=weight.device, copy=True)
                b = manifest._tensors[target + ".lora_B"].to(device=weight.device, copy=True)
                buffers[_BUFFER_A + suffix] = a
                buffers[_BUFFER_B + suffix] = b
                if manifest.rank == 32:
                    buffers[_BUFFER_B_BLOCKS + suffix] = b.reshape(b.shape[0], 4, 8).permute(1, 0, 2).contiguous()
            hook = (_gate_up_hook if merged else _residual_hook)(manifest.alpha / manifest.rank,
                name, manifest.name, manifest.adapter_sha256)
            staged.append((projection, buffers, hook))
        if manifest.routed_rank:
            experts = getattr(mlp, "experts", None)
            if experts is None or id(experts) in seen:
                raise ValueError(f"native_mid_lora_routed_module_invalid: {layer_id}")
            seen.add(id(experts))
            routed_layers.append((layer_id, experts))
    handles, attached, rollbacks = [], [], []
    identity = MappingProxyType(manifest.report())
    try:
        if manifest.serving_ple is not None:
            rollbacks.append(_install_serving_ple_scale(model, manifest))
        if manifest.attention_rank:
            from qwen_exo_booster.native_attention_lora_serving import install_attention_lora
            rollbacks.append(install_attention_lora(layers, original, manifest))
        if routed_layers:
            from qwen_exo_booster.native_routed_lora_serving import install_routed_lora
            for layer_id, experts in routed_layers:
                tensors = _routed_layer_tensors(manifest, layer_id)
                rollbacks.append(install_routed_lora(experts, tensors, rank=manifest.routed_rank,
                    alpha=manifest.routed_alpha, layer_id=layer_id,
                    on_first_apply=_routed_observer(manifest.name, manifest.adapter_sha256,
                        layer_id, manifest.routed_rank, manifest.routed_alpha)))
        for projection, buffers, hook in staged:
            attached.append((projection, []))
            for key, tensor in buffers.items():
                projection.register_buffer(key, tensor, persistent=False)
                attached[-1][1].append(key)
            handles.append(projection.register_forward_hook(hook, with_kwargs=True))
            setattr(projection, _MARKER, identity)
        setattr(model, _MARKER, identity)
    except BaseException:
        for handle in reversed(handles):
            handle.remove()
        for projection, keys in reversed(attached):
            for key in (*keys, _MARKER):
                if hasattr(projection, key):
                    delattr(projection, key)
        for rollback in reversed(rollbacks):
            rollback()
        if hasattr(model, _MARKER):
            delattr(model, _MARKER)
        raise
    return manifest.report()
