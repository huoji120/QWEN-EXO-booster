"""Validate an optional Flash-Next native row-scaled PLE without repacking it."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

SHARDS = 128
ROWS = 2_500_012
DIM = 160
HASH = {
    'eos_id': 248044, 'vocab_size': 248320, 'ngram_size': 3, 'heads_per_order': 8,
    'multipliers': [23703573157769, 20109073645365, 8052911324071],
    'head_sizes': [20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                   20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171],
    'head_offsets': [0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                     160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275],
}


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate field in PLE metadata')
    return obj


def _shard(path: Path, index: int, entry: dict, verify: bool) -> None:
    with path.open('rb') as f:
        prefix = f.read(8)
        size = int.from_bytes(prefix, 'little')
        payload = ROWS * (DIM + 4)
        if (not 0 < size <= 1 << 20 or path.stat().st_size != 8 + size + payload
                or entry.get('size') != 8 + size + payload):
            raise ValueError(f'Invalid PLE file or header size: {path}')
        raw = f.read(size)
        header = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(header, dict) or set(header) - {'data', 'scale', '__metadata__'}:
            raise ValueError(f'Unexpected PLE tensors: {path}')
        metadata = header.get('__metadata__', {})
        key = metadata.get('source_key') if isinstance(metadata, dict) else None
        if key is not None and not str(key).endswith(f'.ngram_embedding.shard_{index}.weight'):
            raise ValueError(f'PLE source shard mismatch: {path}')
        spans = []
        for name, dtype, shape, length in [('scale', 'F32', [ROWS], ROWS * 4),
                                            ('data', 'F8_E4M3', [ROWS, DIM], ROWS * DIM)]:
            tensor = header.get(name)
            if not isinstance(tensor, dict) or tensor.get('dtype') != dtype or tensor.get('shape') != shape:
                raise ValueError(f'Invalid PLE {name} tensor: {path}')
            offsets = tensor.get('data_offsets')
            if (not isinstance(offsets, list) or len(offsets) != 2 or not all(type(x) is int for x in offsets)
                    or offsets[1] - offsets[0] != length):
                raise ValueError(f'Invalid PLE {name} offsets: {path}')
            spans.append((*offsets, name))
        spans.sort()
        if spans[0][0] or spans[0][1] != spans[1][0] or spans[1][1] != payload:
            raise ValueError(f'Overlapping or incomplete PLE tensors: {path}')
        if not verify:
            return
        import numpy as np
        # Validate scales and finite E4M3FN codes in the same bounded pass as the digest.
        digest = hashlib.sha256(prefix + raw)
        for start, end, name in spans:
            left = end - start
            while left:
                chunk = f.read(min(4 << 20, left))
                if not chunk:
                    raise ValueError(f'Truncated PLE shard: {path}')
                digest.update(chunk)
                if name == 'scale':
                    scales = np.frombuffer(chunk, dtype='<f4')
                    if not (scales.min() > 0 and scales.max() <= np.finfo(np.float32).max / 448):
                        raise ValueError(f'Invalid PLE row scale: {path}')
                elif b'\x7f' in chunk or b'\xff' in chunk:
                    raise ValueError(f'Non-finite E4M3FN code in {path}')
                left -= len(chunk)
        if f.read(1) or digest.hexdigest() != entry['sha256']:
            raise ValueError(f'PLE SHA-256 mismatch: {path}')


@dataclass(frozen=True)
class NativePle:
    table: Path
    digest: str
    size: int

    @classmethod
    def inspect(cls, directory: Path, *, verify: bool) -> NativePle:
        # Preserve mapped drives and hub snapshot paths; validate the actual files below.
        directory = directory.expanduser().absolute()
        manifest = directory / 'native-ple.portable.json'
        if not manifest.is_file():
            manifest = directory / 'native-ple.json'
        if not manifest.is_file() or manifest.stat().st_size > 1 << 20:
            raise ValueError(f'Expected native-ple.portable.json or native-ple.json under {directory}')
        obj = json.loads(manifest.read_bytes(), object_pairs_hook=_unique)
        expected = dict(schema=1, storage='fp8_e4m3_rowscale', num_shards=SHARDS, rows_per_shard=ROWS,
                        num_embeddings=SHARDS * ROWS, embedding_dim=DIM, global_scale=1.0, hash=HASH)
        if not isinstance(obj, dict) or any(obj.get(k) != v for k, v in expected.items()):
            raise ValueError('Incompatible Flash-Next row-scale PLE geometry, global scale or n-gram hash')
        entries = obj.get('shards')
        if not isinstance(entries, list) or len(entries) != SHARDS:
            raise ValueError(f'Expected {SHARDS} ordered PLE shards')
        # A server manifest can contain an absolute source-host path. Never follow it.
        table = directory / 'table'
        digest = hashlib.sha256()
        total = 0
        for index, entry in enumerate(entries):
            name = f'shard_{index}.safetensors'
            if (not isinstance(entry, dict) or entry.get('file') != name or entry.get('rows') != ROWS
                    or entry.get('data_tensor') != 'data' or entry.get('scale_tensor') != 'scale'
                    or not re.fullmatch('[0-9a-f]{64}', str(entry.get('sha256')))):
                raise ValueError(f'Invalid or out-of-order PLE descriptor: {name}')
            _shard(table / name, index, entry, verify)
            digest.update(bytes.fromhex(entry['sha256']))
            total += entry['size']
        return cls(table, digest.hexdigest(), total)
