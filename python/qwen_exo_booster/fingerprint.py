from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_FINGERPRINT_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


_QWEN_EXO_DENSE_ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
_QWEN_EXO_MOE_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
_QWEN_EXO_QWEN4_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"

_COMMON_TEXT_STRUCTURE = {
    "head_dim": 256,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 262144,
    "vocab_size": 248320,
    "full_attention_interval": 4,
}
_QWEN_EXO_LAYOUTS = {
    _QWEN_EXO_DENSE_ARCHITECTURE: (
        {
            "variant": "dense-27b",
            "model_type": "qwen3_5",
            "text_model_type": "qwen3_5_text",
            "text_structure": {
                **_COMMON_TEXT_STRUCTURE,
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
            },
        },
    ),
    _QWEN_EXO_MOE_ARCHITECTURE: (
        {
            "variant": "moe-35b-a3b",
            "model_type": "qwen3_5_moe",
            "text_model_type": "qwen3_5_moe_text",
            "text_structure": {
                **_COMMON_TEXT_STRUCTURE,
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "intermediate_size": None,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
            },
        },
        {
            "variant": "moe-122b-a10b",
            "model_type": "qwen3_5_moe",
            "text_model_type": "qwen3_5_moe_text",
            "text_structure": {
                **_COMMON_TEXT_STRUCTURE,
                "num_hidden_layers": 48,
                "hidden_size": 3072,
                "intermediate_size": None,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 64,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "shared_expert_intermediate_size": 1024,
            },
        },
    ),
    # NVIDIA config.json, revision fc694b54fb0174e0913e6adf86691ef85a4ead47.
    _QWEN_EXO_QWEN4_ARCHITECTURE: (
        {
            "variant": "qwen4-exp-flash-next",
            "model_type": "qwen4_exp",
            "text_model_type": "qwen4_exp_text",
            "text_structure": {
                **_COMMON_TEXT_STRUCTURE,
                "num_hidden_layers": 48,
                "hidden_size": 2560,
                "num_attention_heads": 24,
                "num_key_value_heads": 2,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "moe_intermediate_size": 640,
                "shared_expert_intermediate_size": 640,
                "hc_count": 4,
                "hc_lowrank": 320,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "indexer_head_dim": 128,
                "indexer_kv_heads": 1,
                "indexer_n_heads": 4,
                "ngram_size": 3,
                "ngram_vocab_size_base": 20_000_000,
                "heads_per_ngram": 8,
                "split_ngram_parts": 128,
                "make_ngram_vocab_size_divisible_by": 128,
                "ple_embed_dim": 2560,
                "ple_conv_kernel_size": 4,
                "ple_layer_ids": [2],
                "number_of_conv_states": 3,
                "mtp_num_hidden_layers": 1,
                "mtp_use_dedicated_embeddings": False,
                "output_gate_type": "sigmoid",
                "norm_topk_prob": True,
            },
        },
    ),
}
_COMPATIBILITY_GUIDANCE = (
    "Directory names and marketing labels are never trusted. Set "
    "QWEN_EXO_MODEL_PATH to a Qwen-series checkpoint with one of the exact "
    "verified Dense 27B, MoE 35B-A3B, MoE 122B-A10B Qwen3_5*, or NVIDIA "
    "Qwen4Exp Flash-Next runtime structures"
)


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _normalize_layer_type(value: Any, *, qwen4: bool = False) -> str:
    raw = getattr(value, "value", value)
    name = str(raw)
    if name.startswith("HybridLayerType."):
        name = name.rsplit(".", 1)[-1]
    return (
        "full_attention"
        if name == "attention"
        or (qwen4 and name in {"qwen_sparse_attention", "sparse_attention"})
        else name
    )


def _qwen4_yarn_x2_extension(text: Any, base_length: int) -> bool:
    """Accept only the verified Qwen4 partial-MRoPE YaRN x2 position extension."""
    rope = _config_value(text, "rope_parameters", None)
    if not isinstance(rope, dict):
        return False
    rope_scaling = _config_value(text, "rope_scaling", None)
    if rope_scaling not in (None, {}) and rope_scaling != rope:
        return False
    factor = _config_value(rope, "factor", None)
    expected = {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000_000,
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": base_length,
    }
    # SGLang's Transformers compatibility normalization may add only the
    # legacy `type="yarn"` alias. It must not change or shadow any other field.
    rope_without_alias = {key: value for key, value in rope.items() if key != "type"}
    alias_ok = rope.get("type", "yarn") == "yarn"
    return (
        type(factor) in (int, float)
        and not isinstance(factor, bool)
        and factor == 2
        and type(_config_value(text, "max_position_embeddings", None)) is int
        and _config_value(text, "max_position_embeddings", None) == base_length * 2
        and type(_config_value(rope, "original_max_position_embeddings", None)) is int
        and alias_ok
        and rope_without_alias == expected
    )


def _layout_mismatches(
    config: Any, text: Any, architecture: str, expected: dict[str, Any]
) -> list[str]:
    layer_types = tuple(
        _normalize_layer_type(value, qwen4=architecture == _QWEN_EXO_QWEN4_ARCHITECTURE)
        for value in (
            _config_value(text, "layer_types", None)
            or _config_value(text, "layers_block_type", ())
            or ()
        )
    )
    mismatches: list[str] = []
    model_type = str(_config_value(config, "model_type", "") or "")
    if model_type != expected["model_type"]:
        mismatches.append(
            f"model_type={model_type!r} (expected {expected['model_type']!r})"
        )
    text_model_type = str(_config_value(text, "model_type", "") or "")
    if text_model_type != expected["text_model_type"]:
        mismatches.append(
            f"text_config.model_type={text_model_type!r} "
            f"(expected {expected['text_model_type']!r})"
        )
    text_structure = expected["text_structure"]
    for name, wanted in text_structure.items():
        observed = _config_value(text, name, None)
        if (
            architecture == _QWEN_EXO_MOE_ARCHITECTURE
            and name == "intermediate_size"
            and observed in {None, 5632}
        ):
            continue
        if observed != wanted:
            if (
                architecture == _QWEN_EXO_QWEN4_ARCHITECTURE
                and name == "max_position_embeddings"
                and type(wanted) is int
                and _qwen4_yarn_x2_extension(text, wanted)
            ):
                continue
            mismatches.append(f"{name}={observed!r} (expected {wanted!r})")

    expected_pattern = tuple(
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(int(text_structure["num_hidden_layers"]))
    )
    if layer_types != expected_pattern:
        mismatches.append("layer_types does not match the verified 3:1 GDN/Full layout")
    if architecture == _QWEN_EXO_QWEN4_ARCHITECTURE:
        mtp = _config_value(text, "mtp", {}) or {}
        for name, wanted in {
            "hybrid": True,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "rope_theta": 10_000_000,
        }.items():
            if _config_value(mtp, name, None) != wanted:
                mismatches.append(f"mtp.{name} does not match the verified Qwen4 layout")
        if _config_value(text, "attn_output_gate", True) is not True:
            mismatches.append("attn_output_gate is disabled")
    elif _config_value(text, "attn_output_gate", None) is not True:
        mismatches.append("attn_output_gate is not enabled")
    rope = _config_value(text, "rope_parameters", None) or _config_value(
        text, "rope_scaling", None
    )
    partial_rotary_factor = _config_value(text, "partial_rotary_factor", None)
    if partial_rotary_factor is None:
        partial_rotary_factor = _config_value(rope or {}, "partial_rotary_factor", 0.0)
    if float(partial_rotary_factor or 0.0) != 0.25:
        mismatches.append("partial_rotary_factor is not 0.25")
    if int(_config_value(rope or {}, "rope_theta", 0) or 0) != 10_000_000:
        mismatches.append("rope_theta is not 10000000")
    return mismatches


def validate_qwen_exo_config(config: Any) -> str:
    """Accept only exact Qwen hybrid tensor layouts verified for QWEN-EXO."""

    architectures = tuple(_config_value(config, "architectures", ()) or ())
    architecture = str(architectures[0]) if len(architectures) == 1 else ""
    layouts = _QWEN_EXO_LAYOUTS.get(architecture)
    if layouts is None:
        observed = repr(architectures) if architectures else "missing"
        raise ValueError(
            "QWEN-EXO rejected the checkpoint architecture "
            f"{observed}. {_COMPATIBILITY_GUIDANCE}"
        )

    text = _config_value(config, "text_config", None) or config
    failures: list[str] = []
    for expected in layouts:
        mismatches = _layout_mismatches(config, text, architecture, expected)
        if not mismatches:
            return str(expected["variant"])
        failures.append(f"{expected['variant']}: " + "; ".join(mismatches))

    raise ValueError(
        f"QWEN-EXO rejected unverified {architecture} structure: "
        + " | ".join(failures)
        + f". {_COMPATIBILITY_GUIDANCE}"
    )


def _load_weight_index(root: Path) -> dict[str, Any]:
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ValueError(f"model weight index was not found: {index_path}")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"model weight index is not valid JSON: {index_path}") from exc
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError(f"model weight index has no weight_map object: {index_path}")
    return index


def _validate_weight_artifacts(root: Path, index: dict[str, Any]) -> None:
    filenames = sorted({str(value) for value in index["weight_map"].values()})
    if not filenames:
        return
    total_size = 0
    for filename in filenames:
        path = (root / filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"model weight path escapes checkpoint root: {filename}")
        if not path.is_file():
            raise ValueError(f"model weight shard is missing: {path}")
        size = path.stat().st_size
        total_size += size
        if size <= 1024 and path.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/v1"
        ):
            raise ValueError(f"model weight shard is still a Git LFS pointer: {path}")
    expected_size = int(index.get("metadata", {}).get("total_size") or 0)
    if expected_size and total_size < expected_size:
        raise ValueError(
            "model weight shards are incomplete: "
            f"found {total_size} bytes, expected at least {expected_size}"
        )


def _external_ple_manifest(root: Path, config: dict[str, Any]) -> str | None:
    declared = config.get("qwen_exo_native_ple")
    if declared is None:
        if (
            config.get("architectures") == [_QWEN_EXO_QWEN4_ARCHITECTURE]
            and (root / "native-ple.json").exists()
        ):
            raise ValueError("external PLE must be explicitly bound in config.json")
        return None
    if (
        config.get("architectures") != [_QWEN_EXO_QWEN4_ARCHITECTURE]
        or not isinstance(declared, dict)
        or declared.get("schema") != 1
        or declared.get("manifest") != "native-ple.json"
    ):
        raise ValueError("unsupported external native PLE model binding")
    path = root / "native-ple.json"
    if _file_sha256(path) != declared.get("manifest_sha256"):
        raise ValueError("external PLE manifest hash does not match model config")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("external PLE manifest is unreadable") from exc
    if manifest.get("schema") != 1 or manifest.get("global_scale") != 1.0:
        raise ValueError("external PLE manifest has an unsupported source scale/schema")
    table_root = Path(str(manifest.get("root", "")))
    shards = manifest.get("shards")
    text = config["text_config"]
    if (
        not table_root.is_absolute()
        or not isinstance(shards, list)
        or not all(isinstance(item, dict) and isinstance(item.get("rows"), int) and item["rows"] > 0 for item in shards)
        or len(shards) != text["split_ngram_parts"]
        or manifest.get("num_shards") != len(shards)
        or manifest.get("embedding_dim") != text["ple_embed_dim"] // ((text["ngram_size"] - 1) * text["heads_per_ngram"])
        or manifest.get("num_embeddings") != sum(int(item.get("rows", 0)) for item in shards)
    ):
        raise ValueError("external PLE source geometry does not match this model")
    table_root = table_root.resolve()
    for item in shards:
        source = (table_root / str(item.get("file", ""))).resolve()
        if not source.is_relative_to(table_root) or not source.is_file():
            raise ValueError("external PLE source shard is missing or escapes its root")
        if source.stat().st_size != item.get("size") or not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64:
            raise ValueError("external PLE source shard provenance is stale")
    return path.name


def validate_qwen_exo_model_path(model_path: Path | str) -> str:
    root = Path(model_path).expanduser().resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(
            f"model config was not found: {config_path}. {_COMPATIBILITY_GUIDANCE}"
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"model config is not valid JSON: {config_path}. {_COMPATIBILITY_GUIDANCE}"
        ) from exc
    if not isinstance(config, dict):
        raise ValueError(
            f"model config must be a JSON object: {config_path}. "
            f"{_COMPATIBILITY_GUIDANCE}"
        )
    variant = validate_qwen_exo_config(config)
    index = _load_weight_index(root)
    _validate_weight_artifacts(root, index)
    _external_ple_manifest(root, config)
    return variant


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    fingerprint: str
    model_path: str
    architecture: str
    model_type: str
    layer_count: int
    full_attention_layers: int
    linear_attention_layers: int
    max_position_embeddings: int
    weight_bytes: int
    file_hashes: dict[str, str | None]

    @classmethod
    def from_path(cls, model_path: Path | str) -> ModelIdentity:
        root = Path(model_path).expanduser().resolve()
        config_path = root / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Model config was not found: {config_path}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        index = _load_weight_index(root)
        _validate_weight_artifacts(root, index)
        text_config = config.get("text_config") or config
        architectures = config.get("architectures") or []
        architecture = str(architectures[0]) if architectures else ""
        raw_layer_types = (
            text_config.get("layer_types") or text_config.get("layers_block_type") or ()
        )
        layer_types = tuple(
            _normalize_layer_type(
                value, qwen4=architecture == _QWEN_EXO_QWEN4_ARCHITECTURE
            )
            for value in raw_layer_types
        )
        layer_count = int(text_config.get("num_hidden_layers") or len(layer_types))
        full_attention_layers = layer_types.count("full_attention")
        linear_attention_layers = layer_types.count("linear_attention")
        file_hashes = {name: _file_sha256(root / name) for name in _FINGERPRINT_FILES}
        ple_manifest = _external_ple_manifest(root, config)
        if ple_manifest is not None:
            file_hashes[ple_manifest] = _file_sha256(root / ple_manifest)
        fingerprint_payload = {
            "architecture": architecture,
            "model_type": config.get("model_type"),
            "text_config": {
                "hidden_size": text_config.get("hidden_size"),
                "head_dim": text_config.get("head_dim"),
                "num_attention_heads": text_config.get("num_attention_heads"),
                "num_key_value_heads": text_config.get("num_key_value_heads"),
                "linear_num_key_heads": text_config.get("linear_num_key_heads"),
                "linear_num_value_heads": text_config.get("linear_num_value_heads"),
                "linear_key_head_dim": text_config.get("linear_key_head_dim"),
                "linear_value_head_dim": text_config.get("linear_value_head_dim"),
                "linear_conv_kernel_dim": text_config.get("linear_conv_kernel_dim"),
                "layer_types": layer_types,
                "max_position_embeddings": text_config.get("max_position_embeddings"),
                "rope_parameters": text_config.get("rope_parameters"),
            },
            "weight_bytes": index.get("metadata", {}).get("total_size"),
            "file_hashes": file_hashes,
        }
        encoded = json.dumps(
            fingerprint_payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        fingerprint = hashlib.sha256(encoded).hexdigest()
        return cls(
            fingerprint=fingerprint,
            model_path=str(root),
            architecture=architecture,
            model_type=str(config.get("model_type") or ""),
            layer_count=layer_count,
            full_attention_layers=full_attention_layers,
            linear_attention_layers=linear_attention_layers,
            max_position_embeddings=int(
                text_config.get("max_position_embeddings") or 0
            ),
            weight_bytes=int(index.get("metadata", {}).get("total_size") or 0),
            file_hashes=file_hashes,
        )

    def validate_qwen_exo_model(self) -> None:
        validate_qwen_exo_model_path(self.model_path)

    def public_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "model_path": self.model_path,
            "architecture": self.architecture,
            "model_type": self.model_type,
            "layer_count": self.layer_count,
            "full_attention_layers": self.full_attention_layers,
            "linear_attention_layers": self.linear_attention_layers,
            "max_position_embeddings": self.max_position_embeddings,
            "weight_bytes": self.weight_bytes,
            "file_hashes": dict(self.file_hashes),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a checkpoint against QWEN-EXO's verified tensor layouts."
    )
    parser.add_argument("model_path", help="Local Hugging Face checkpoint directory")
    parser.add_argument(
        "--print-variant", action="store_true", help="Print only the validated layout ID"
    )
    args = parser.parse_args(argv)
    try:
        variant = validate_qwen_exo_model_path(args.model_path)
    except ValueError as exc:
        parser.exit(2, f"QWEN-EXO startup blocked: {exc}\n")
    if args.print_variant:
        print(variant)
    else:
        print(f"QWEN-EXO model accepted: {variant} ({Path(args.model_path).resolve()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())