"""Canonical independent rank-four routed LoRA blocks; stdlib only."""
from __future__ import annotations

import hashlib
import re


ROUTED_BLOCK_SCHEMA = "native-mid-lora-attention-gdn-v7-routed-block4-fp32"
ROUTED_BLOCK_WIDTH = 4
_ROUTED_TARGET_PATTERN = (
    r"model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>gate_proj|up_proj|down_proj)"
    r"(?:\.rank_blocks\.(?P<block>[1-3]))?"
)
_ROUTED_TARGET = re.compile(r"^" + _ROUTED_TARGET_PATTERN + r"$")
ROUTED_PARAMETER = re.compile(r"^" + _ROUTED_TARGET_PATTERN + r"\.lora_(?P<matrix>[AB])$")


def routed_block_count(rank: int) -> int:
    """Reject unsupported effective ranks, including bool and fractional values."""
    if type(rank) is not int or rank not in (4, 8, 16):
        raise ValueError("mid_lora_routed_requires_rank4_8_16")
    return rank // ROUTED_BLOCK_WIDTH


def split_routed_target(target: str) -> tuple[str, int] | None:
    """Separate a canonical virtual target from its physical expert projection."""
    if not isinstance(target, str):
        return None
    match = _ROUTED_TARGET.fullmatch(target)
    if match is None:
        return None
    block = int(match["block"] or 0)
    return (target.rsplit(".rank_blocks.", 1)[0] if block else target, block)


def expand_routed_targets(base_target: str, rank: int) -> tuple[str, ...]:
    """Keep block zero's historical name, then append independent block leaves."""
    count = routed_block_count(rank)
    if split_routed_target(base_target) != (base_target, 0):
        raise ValueError("mid_lora_routed_base_target_invalid")
    return (base_target, *(f"{base_target}.rank_blocks.{block}" for block in range(1, count)))


def routed_projection_seed(target: str) -> int:
    """Stable per-target CPU initialization independent of training RNG/cursor."""
    if split_routed_target(target) is None:
        raise ValueError("mid_lora_routed_target_invalid")
    payload = b"native-pipeline-routed-rank-expansion-v1\0" + target.encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2 ** 63)
