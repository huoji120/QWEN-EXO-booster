"""Local Flash-Next GGUF intake. No model registry, weight download or quantizer."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass

LAYERS, EXPERTS = 48, 512
PLE = "per_layer_token_embd.weight"
GIB = 1 << 30
_METAL_ALIGN = 16384
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _stamp(path: Path) -> list:
    # A replacement at the same path with the same shapes is a different model.
    stat = path.stat()
    return [str(path), str(path.resolve(strict=True)), stat.st_size, stat.st_mtime_ns,
            stat.st_ctime_ns, stat.st_dev, stat.st_ino]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expert_profile(path: Path) -> bytes:
    """Basalt v1 and Strata STRP have the same little-endian pair and rank tables."""
    count = LAYERS * EXPERTS
    with path.open('rb') as f:
        data = f.read(24 + count * 8 + 1)
    raw = data.removeprefix(b'STRP')
    if len(raw) != 20 + count * 8 or struct.unpack_from('<5I', raw) != (1, LAYERS, EXPERTS, count, count):
        raise ValueError(f'{path}: expected a full 48 x 512 v1 expert profile')
    table = 20 + count * 4
    for rank, (layer, expert) in enumerate(struct.iter_unpack('<HH', memoryview(raw)[20:table])):
        if (layer >= LAYERS or expert >= EXPERTS or
                struct.unpack_from('<i', raw, table + 4 * (layer * EXPERTS + expert))[0] != rank):
            raise ValueError(f'{path}: inconsistent expert ranking at slot {rank}')
    return b'STRP' + raw


@dataclass(frozen=True)
class ModelFiles:
    shards: tuple[Path, ...]
    ple: Path
    expert_bytes: int
    dense_bytes: int
    trunk_bytes: int
    formats: tuple[tuple[int, int], ...]
    context: int
    repack: bool
    source_stamp: list


def inspect_model(first: Path, terminal: Path, metal: bool, *, adapter=False) -> ModelFiles:
    """Only GGUF headers and tensor directories are needed. Keep HF symlink names."""
    import iq_pack

    first = first.expanduser().absolute()
    split = _SHARD.search(first.name)
    if (first.suffix != '.gguf' or not first.is_file() or
            (split and (split[1] != '00001' or not 1 <= int(split[2]) <= 128))):
        raise ValueError('Pass a local IQ3_S GGUF or its first -00001-of-0000N.gguf shard')
    model = iq_pack.Model(first)
    meta = model.files[0].metadata
    geometry = {'general.architecture': 'qwen4exp', 'qwen4exp.block_count': LAYERS,
                'qwen4exp.embedding_length': 2560, 'qwen4exp.expert_count': EXPERTS,
                'qwen4exp.expert_used_count': 10, 'qwen4exp.expert_feed_forward_length': 640}
    for key, value in geometry.items():
        if meta.get(key) != value:
            raise ValueError(f'Not the full Flash-Next geometry: {key} must be {value}')
    if meta.get('qwen4exp.nextn_predict_layers', 0) or meta.get('qwen4exp.strata_experts'):
        raise ValueError('Expected a standalone 48-layer trunk, not an embedded draft or external expert model')
    tokens = meta.get('tokenizer.ggml.tokens')
    template = meta.get('tokenizer.chat_template')
    if (not isinstance(tokens, list) or len(tokens) != 248320 or
            not isinstance(template, str) or not template.strip()):
        raise ValueError('Flash-Next vocabulary and the model’s own chat template are required')
    context = meta.get('qwen4exp.context_length')
    if type(context) is not int or context <= 0:
        raise ValueError('Missing or invalid qwen4exp.context_length')
    for shard in model.files:
        if adapter and ('prism.hadamard.version' in shard.metadata or
                        shard.metadata.get('qwen4exp.dense_rot') in (1, '1')):
            raise ValueError('Independent LoRA requires unrotated GGUF projections')
        if shard.metadata.get('general.architecture', 'qwen4exp') != 'qwen4exp':
            raise ValueError(f'{shard.path}: conflicting architecture')
        end = 0
        for tensor in sorted(shard.tensors, key=lambda x: x.offset):
            if tensor.offset < end or not tensor.shape or min(tensor.shape) <= 0:
                raise ValueError(f'Overlapping or empty GGUF tensor: {tensor.name}')
            end = tensor.offset + tensor.expected_bytes()
    # Flash-Next has a final hyper-connection mixer, not a plain output_norm.
    required = {PLE, 'token_embd.weight', 'output.weight', 'output_hc_norm.weight',
                'output_hc_down.weight', 'output_hc_up.weight', 'blk.1.ple_key.weight',
                'blk.1.ple_value.weight', 'blk.1.ple_conv1d.weight'}
    if missing := required.difference(model.where):
        raise ValueError(f'Missing Flash-Next tensors: {sorted(missing)}')
    for name in ('token_embd.weight', 'output.weight'):
        if model.where[name][1].shape != [2560, len(tokens)]:
            raise ValueError(f'{name}: incompatible Flash-Next vocabulary projection')
    table, ple, _, ple_file = model.where[PLE]
    if ple.shape != [160, 320001536] or ple.type_name not in {'IQ4_NL', 'Q4_0', 'Q5_0', 'Q5_1', 'Q8_0', 'BF16', 'I8'}:
        raise ValueError('Unsupported Flash-Next PLE layout')
    if ple.type_name == 'I8':
        scale = table.metadata.get('strata.ple.scale')
        if (table.metadata.get('strata.ple.format') != 'f8_e4m3' or
                type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0):
            raise ValueError('FP8 PLE requires its original positive strata.ple.scale')
    result = iq_pack.expert_layout(model, first)
    if isinstance(result, str):
        raise ValueError(result)
    layout, _, count, size = result
    if count != EXPERTS or len(layout) != LAYERS:
        raise ValueError('Pruned or incomplete routed expert inventory')
    histogram = Counter()
    formats = set()
    for layer, gu, down, _, _, tensors in layout:
        if model.where[f'blk.{layer}.ffn_gate_inp.weight'][1].shape != [2560, EXPERTS]:
            raise ValueError(f'Wrong router shape at layer {layer}')
        for role, tensor in zip(iq_pack.ROLES, tensors):
            shape = [640, 2560, EXPERTS] if role == 'down' else [2560, 640, EXPERTS]
            if (tensor.name != f'blk.{layer}.ffn_{role}_exps.weight' or tensor.shape != shape or
                    shape[0] % iq_pack.G.BLOCK_GEOMETRY[tensor.type_name][0]):
                raise ValueError(f'Invalid rows for {tensor.name}: {tensor.shape} {tensor.type_name}')
            histogram[tensor.type_name] += tensor.expected_bytes()
        formats.add((gu, down))
    # The published GSQ-RCO IQ3_S recipe is mixed per layer, NOT 144 IQ3_S matrices.
    # A custom IQ3_S export can instead keep every gate/up IQ3_S and down at higher precision.
    reference = json.loads((terminal / 'data/gguf_fingerprints.json').read_text(encoding='utf-8'))
    mixed = dict(histogram) == reference['qwen/IQ3_S']['expert_bytes']
    uniform = all(gu == 21 and down in (20, 8) for gu, down in formats)
    if not mixed and not (uniform and meta.get('general.file_type', 26) == 26):
        raise ValueError('Only Flash-Next IQ3_S is accepted: GSQ-RCO expert layout or IQ3_S gate/up + IQ4_NL or Q8_0 down')
    trunk = [(t, p) for name, (_, t, _, p) in model.where.items() if name != PLE]
    if any(t.name.endswith('.attn_qkv_gate.weight') for t, _ in trunk):
        raise ValueError('Export separate GDN/QSA projection tensors for Strata, not fused llama.cpp tensors')
    repack = metal and any(p != first for _, p in trunk)
    if repack and ple.type_name == 'I8':
        raise ValueError('For Metal with FP8 PLE, export the whole trunk in shard 1 and the table in shard 2')
    dense = sum(t.expected_bytes() for t, _ in trunk if t.type_name in iq_pack.FLOAT)
    return ModelFiles(tuple(model.paths), ple_file, size, dense,
                      sum(t.expected_bytes() for t, _ in trunk), tuple(sorted(formats)),
                      min(262144, context), repack, [_stamp(p) for p in model.paths])


def _contiguous(first: Path, directory: Path, metal: bool) -> None:
    """Gather groups of experts, not whole ~1 GiB layers. No dequantization."""
    import iq_pack
    import numpy as np

    model = iq_pack.Model(first)
    layout, text, count, size = iq_pack.expert_layout(model, first)
    path = Path(str(first) + '.experts') if metal else directory / 'experts.bin'
    offsets = []
    end = _METAL_ALIGN if metal else 0
    for _, _, _, _, blob, tensors in layout:
        offsets.append((end, *(t.expected_bytes() // count for t in tensors)))
        end += count * blob
        if metal:
            end = (end + _METAL_ALIGN - 1) // _METAL_ALIGN * _METAL_ALIGN
    with path.open('xb') as f:
        if metal:
            f.write(struct.pack('<4sIIIQ', b'STRX', 1, LAYERS, count, first.stat().st_size).ljust(64, b'\0'))
            for row in offsets:
                f.write(struct.pack('<4Q', *row))
        # A bounded copy of adjacent gate/up/down rows makes each SSD miss a single read.
        scratch = np.empty(16 << 20, dtype=np.uint8)
        for layer, _, _, _, blob, tensors in layout:
            f.seek(offsets[layer][0])
            parts = [model.bytes(t.name).reshape(count, -1) for t in tensors]
            take = len(scratch) // blob
            for begin in range(0, count, take):
                n = min(take, count - begin)
                out = scratch[:n * blob].reshape(n, blob)
                np.concatenate([v[begin:begin + n] for v in parts], axis=1, out=out)
                f.write(memoryview(out).cast('B'))
        f.truncate(end)
        f.flush()
        os.fsync(f.fileno())
    if not metal:
        if (directory / 'native_experts.txt').read_text(encoding='utf-8') != text:
            raise ValueError('Strata expert directory disagrees with the contiguous expert layout')
        (directory / 'experts.bin.src.json').write_text(
            json.dumps(iq_pack.experts_source(model, text, size)), encoding='utf-8')


@dataclass(frozen=True)
class Pack:
    folder: Path
    native: Path
    ple: Path
    seed: bytes
    identity: dict
    extra_bytes: int
    metal: bool
    contiguous: bool

    @classmethod
    def plan(cls, model: ModelFiles, root: Path, cache: Path, profile: Path,
             metal: bool, contiguous: bool) -> Pack:
        seed = expert_profile(profile)
        tools = [root / 'terminal/tools' / name for name in ('iq_pack.py', 'gguf_reader.py', 'strata_tokenizer.py')]
        if model.repack:
            tools.append(root / 'engine/metal/tools/metal_repack.py')
        identity = {'schema': 1, 'sources': model.source_stamp, 'metal': metal,
                    'repack': model.repack, 'contiguous': contiguous, 'profile': _digest(seed),
                    'tools': {p.name: _digest(p.read_bytes()) for p in tools}}
        key = _digest(json.dumps(identity, sort_keys=True).encode())
        folder = cache / key[:32]
        native = model.shards[0]
        if model.repack:
            native = folder / 'IQ3_S-metal.gguf'
        elif metal and contiguous:
            native = folder / 'source' / native.name
        estimate = model.dense_bytes + (model.trunk_bytes if model.repack else 0)
        if contiguous:
            estimate += model.expert_bytes
        return cls(folder, native, model.ple, seed, identity, estimate, metal, contiguous)

    def _check_sources(self, model: ModelFiles) -> None:
        if [_stamp(p) for p in model.shards] != model.source_stamp:
            raise ValueError('Local GGUF changed during preparation; refusing a mixed checkpoint')

    def _inventory(self, directory: Path) -> dict:
        files = ['index.txt', 'dense.bin', 'native_experts.txt', 'expert-profile.bin',
                 'tokenizer/tokenizer.json', 'tokenizer/vocab.json', 'tokenizer/token_type.json',
                 'tokenizer/merges.txt', 'tokenizer/chat_template.jinja']
        if self.identity['repack']:
            files.append(self.native.name)
        if self.contiguous and not self.metal:
            files.extend(['experts.bin', 'experts.bin.src.json'])
        elif (directory / 'experts.bin').exists():
            raise ValueError('Unexpected expert override in the cache')
        if self.contiguous and self.metal:
            files.append(str(self.native.relative_to(self.folder)) + '.experts')
        inventory = {}
        for name in files:
            path = directory / name
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f'Missing or empty local pack artifact: {name}')
            stat = path.stat()
            inventory[name] = [stat.st_size, stat.st_mtime_ns]
        return inventory

    def prepare(self, model: ModelFiles, root: Path, env: dict[str, str]) -> None:
        self._check_sources(model)
        if self.folder.exists():
            if self.folder.is_symlink():
                raise ValueError('Refusing a symlinked pack directory')
            receipt = json.loads((self.folder / 'ready.json').read_text(encoding='utf-8'))
            if receipt != {'identity': self.identity, 'files': self._inventory(self.folder)}:
                raise ValueError('Stale or incomplete IQ3_S pack; choose a new --cache-dir')
            if self.metal and self.contiguous and not model.repack:
                for p in model.shards:
                    if not (self.native.parent / p.name).samefile(p):
                        raise ValueError('The cached Metal shard does not point to the selected model')
            return
        self.folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if shutil.disk_usage(self.folder.parent).free < self.extra_bytes + GIB:
            raise OSError('Insufficient cache space including 1 GiB reserve; omit --contiguous-experts or change --cache-dir')
        with tempfile.TemporaryDirectory(dir=self.folder.parent, prefix='.iq3s-') as tmp:
            stage = Path(tmp) / 'pack'
            stage.mkdir()
            native = model.shards[0]
            if model.repack:
                native = stage / self.native.name
                subprocess.run([sys.executable, str(root / 'engine/metal/tools/metal_repack.py'),
                                '--shard1', str(model.shards[0]), '--out', str(native), '--verify'],
                               check=True, env=env)
            elif self.metal and self.contiguous:
                # Metal looks next to the native GGUF. Never write into the model directory.
                (stage / 'source').mkdir()
                for p in model.shards:
                    (stage / 'source' / p.name).symlink_to(p.resolve(strict=True))
                native = stage / 'source' / native.name
            subprocess.run([sys.executable, str(root / 'terminal/tools/iq_pack.py'),
                            '--gguf', str(native), '--out', str(stage)], check=True, env=env)
            if self.contiguous:
                _contiguous(native, stage, self.metal)
            (stage / 'expert-profile.bin').write_bytes(self.seed)
            self._check_sources(model)
            receipt = {'identity': self.identity, 'files': self._inventory(stage)}
            (stage / 'ready.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            # A competing process may publish first. Never mix two pack directories.
            stage.rename(self.folder)
