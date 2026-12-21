"""QEXOLR01: fixed Flash-Next v7 adapter layout. Clients need neither torch nor the original profile."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
import struct

from local_iq3s_pack import ModelFiles, _stamp

# Header, SHA256(header + base IDs + payload), ordered GGUF SHA256s, dense FP32,
# routed FP32 or BF16. No checkpoint paths, tokenizer or other private metadata.
MAGIC = b'QEXOLR01'
HEADER = struct.Struct('<8sIIQ32s')
LAYERS = range(16, 48)
ROUTE_ELEMENTS = 512 * 3 * 8 * (2560 + 640)
MLP = ('gate_proj', 'up_proj', 'down_proj')
GDN = (('in_proj_qkv', 2560, 10240), ('in_proj_z', 2560, 6144), ('in_proj_a', 2560, 48),
       ('in_proj_b', 2560, 48), ('out_proj', 6144, 2560))
QSA = (('q_proj', 2560, 12288), ('k_proj', 2560, 512), ('v_proj', 2560, 512), ('o_proj', 6144, 2560))


def dense_projections(layer: int):
    prefix = f'model.layers.{layer}.'
    full = layer % 4 == 3
    for name, inputs, outputs in (QSA if full else GDN):
        yield prefix + ('self_attn.' if full else 'linear_attn.') + name, inputs, outputs, 16
    for name in MLP:
        inputs, outputs = (640, 2560) if name == 'down_proj' else (2560, 640)
        yield prefix + 'mlp.shared_expert.' + name, inputs, outputs, 32


DENSE_ELEMENTS = sum((i + o) * r for l in LAYERS for _, i, o, r in dense_projections(l))


def _hash_stream(file, digest):
    buf = memoryview(bytearray(4 << 20))
    while n := file.readinto(buf):
        digest.update(buf[:n])
    return digest.digest()


def base_hashes(model: ModelFiles) -> tuple[bytes, ...]:
    result = []
    for p, expected in zip(model.shards, model.source_stamp, strict=True):
        with p.open('rb', buffering=0) as f:
            result.append(_hash_stream(f, hashlib.sha256()))
        if _stamp(p) != expected:
            raise ValueError(f'GGUF changed while hashing: {p}')
    return tuple(result)


@dataclass(frozen=True)
class Adapter:
    path: Path
    stamp: list
    digest: str
    source: str
    width: int
    base: tuple[bytes, ...]

    @property
    def routed_bytes(self):
        return self.width * ROUTE_ELEMENTS * len(LAYERS)

    @classmethod
    def inspect(cls, path: Path, model: ModelFiles, *, headers_only: bool):
        path = path.expanduser().resolve(strict=True)
        stamp = _stamp(path)
        with path.open('rb', buffering=0) as f:
            header = f.read(HEADER.size)
            if len(header) != HEADER.size:
                raise ValueError('Truncated QEXO adapter')
            magic, width, count, dense, source = HEADER.unpack(header)
            if (magic != MAGIC or width not in (2, 4) or dense != DENSE_ELEMENTS or
                    count != len(model.shards) or not 1 <= count <= 128):
                raise ValueError('Expected QEXOLR01 for this Flash-Next shard count; not a raw LoRA or GGUF')
            digest = f.read(32)
            base = tuple(f.read(32) for _ in range(count))
            size = f.tell() + 4 * dense + len(LAYERS) * ROUTE_ELEMENTS * width
            if os.fstat(f.fileno()).st_size != size or len(set(base)) != count:
                raise ValueError('Incomplete or malformed adapter payload')
            if not headers_only:
                if _hash_stream(f, hashlib.sha256(header + b''.join(base))) != digest:
                    raise ValueError('Adapter SHA-256 mismatch')
                if base_hashes(model) != base:
                    raise ValueError('Wrong IQ3_S base, PLE or shard order. Do not attach to merged weights.')
        adapter = cls(path, stamp, digest.hex(), source.hex(), width, base)
        adapter.check_files(model)
        return adapter

    def check_files(self, model: ModelFiles):
        if _stamp(self.path) != self.stamp or [_stamp(p) for p in model.shards] != model.source_stamp:
            raise ValueError('Adapter or IQ3_S changed after validation')
