"""Canonical Qwen4Exp attention/GDN LoRA geometry, with no torch imports."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence


ATTENTION_LORA_SCHEMA = "native-mid-lora-attention-gdn-v6-fp32-block8"
_ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_GDN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")



def attention_projection_seed(target: str) -> int:
    """Stable per-target CPU initialization, independent of global RNG/cursor."""
    return int.from_bytes(hashlib.sha256(target.encode("utf-8")).digest()[:8], "little") % (2 ** 63)

def _value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def attention_projection_targets(config, layer_types: Sequence[str]) -> list[str]:
    """Return layer-major canonical names, appended after existing MLP targets."""
    if not _value(config, "attention_rank", 0):
        return []
    first, last = _value(config, "first_layer"), _value(config, "last_layer")
    if (isinstance(layer_types, (str, bytes)) or not isinstance(layer_types, Sequence)
            or type(first) is not int or type(last) is not int
            or not 0 <= first <= last < len(layer_types)):
        raise ValueError("mid_lora_attention_layer_types_invalid")
    targets = []
    for layer in range(first, last + 1):
        kind = layer_types[layer]
        if kind in ("full_attention", "qwen_sparse_attention", "indexed_attention"):
            owner, projections = "self_attn", _ATTENTION_PROJECTIONS
        elif kind == "linear_attention":
            owner, projections = "linear_attn", _GDN_PROJECTIONS
        else:
            raise ValueError(f"mid_lora_attention_layer_type_invalid: {kind}")
        targets.extend(f"model.layers.{layer}.{owner}.{name}" for name in projections)
    return targets


def attention_projection_shapes(config, text_config: Mapping) -> dict[str, tuple[int, int]]:
    """Return (output,input) shapes from raw HF text_config, never packed weights."""
    if not _value(config, "attention_rank", 0):
        return {}
    targets = attention_projection_targets(config, text_config.get("layer_types", ()))

    def positive(name):
        value = text_config.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"mid_lora_attention_geometry_invalid: {name}")
        return value

    hidden = positive("hidden_size")
    shapes = {}
    if any(".self_attn." in name for name in targets):
        head = positive("head_dim")
        query = positive("num_attention_heads") * head
        key_value = positive("num_key_value_heads") * head
        # Qwen4Exp packs each query head and its output gate in q_proj.
        shapes.update(q_proj=(2 * query, hidden), k_proj=(key_value, hidden),
                      v_proj=(key_value, hidden), o_proj=(hidden, query))
    if any(".linear_attn." in name for name in targets):
        key = positive("linear_num_key_heads") * positive("linear_key_head_dim")
        heads = positive("linear_num_value_heads")
        value = heads * positive("linear_value_head_dim")
        shapes.update(in_proj_qkv=(2 * key + value, hidden), in_proj_z=(value, hidden),
                      in_proj_a=(heads, hidden), in_proj_b=(heads, hidden), out_proj=(hidden, value))
    return {name: shapes[name.rsplit(".", 1)[1]] for name in targets}
