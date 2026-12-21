"""Export one bound Flash-Next NVFP4 + native LoRA profile to standalone BF16.

Without --write, inspect the indexed layout and report disk requirements only.
This is an offline pre-quantization step, not a model start or a GGUF quantizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass

REPO = Path(__file__).resolve().parents[2]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(REPO / 'python'))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_exo_booster.fingerprint import validate_qwen_exo_model_path
from qwen_exo_booster.native_mid_lora_serving import NativeMidLoraManifest, load_manifest
from qwen_exo_booster.native_ple_checkpoint import IndexedCheckpoint
from qwen_exo_booster.native_ple_knowledge import sha256_file
from qwen_exo_booster.native_routed_lora_geometry import (
    ROUTED_BLOCK_SCHEMA, expand_routed_targets, split_routed_target,
)

GIB = 1 << 30
LANG = 'model.language_model.'
PROJECTIONS = ('gate_proj', 'up_proj', 'down_proj')
SUPPORT = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'vocab.json',
           'merges.txt', 'generation_config.json', 'processor_config.json',
           'preprocessor_config.json', 'video_preprocessor_config.json')


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def stamp(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@dataclass(frozen=True)
class Entry:
    name: str
    shape: tuple[int, ...]
    source: str
    part: int = -1

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * (8 if self.source == 'I64' else 2)


def inventory(checkpoint: IndexedCheckpoint, text: dict):
    """Drop only the scale records consumed by the corresponding quantized projection."""
    names = checkpoint.tensor_names()
    consumed = set()
    for branch, layers, kind, suffixes in (
        (LANG, text['num_hidden_layers'], 'U8', ('input_scale', 'weight_scale', 'weight_scale_2')),
        ('mtp.', text['mtp_num_hidden_layers'], 'F8_E4M3', ('weight_scale_inv',)),
    ):
        for layer in range(layers):
            for expert in range(text['num_experts']):
                for proj in PROJECTIONS:
                    prefix = f'{branch}layers.{layer}.mlp.experts.{expert}.{proj}'
                    key = prefix + '.weight'
                    shape = (2560, 640) if proj == 'down_proj' else (640, 2560)
                    require(key in names and checkpoint.metadata(key)['dtype'] == kind
                            and checkpoint.linear_shape(prefix) == shape, f'Wrong expert layout: {key}')
                    consumed.add(key)
                    for suffix in suffixes:
                        scale = prefix + '.' + suffix
                        require(scale in names, f'Missing {scale}')
                        consumed.add(scale)
                    yield Entry(key, shape, 'nvfp4' if kind == 'U8' else 'mtp_fp8')
    for name in sorted(names - consumed):
        info = checkpoint.metadata(name)
        require(info['dtype'] in ('I64', 'BF16') and '.mlp.experts.' not in name
                and '.ngram_embedding.' not in name and not name.endswith(('.weight_scale', '.weight_scale_inv', '.input_scale')),
                f'Unexpected unconsumed tensor: {name} ({info["dtype"]})')
        yield Entry(name, tuple(info['shape']), info['dtype'])


def ple_entries(binding: dict, text: dict):
    identity = binding['base_identity']
    count = text['split_ngram_parts']
    rows, rest = divmod(identity['num_embeddings'], count)
    require(count == 128 and not rest and rows == 2500012 and identity['head_dim'] == 160,
            'Expected the original Flash-Next NGram geometry')
    prefix = f"{LANG}layers.{identity['layer_id']}.ple.ple_embedding.ngram_embedding"
    for i in range(count):
        yield Entry(f'{prefix}.shard_{i}.weight', (rows, identity['head_dim']), 'ple', i)


class PleReader:
    """Bake the selected serving table's scale exactly once, a bounded row block at a time."""
    def __init__(self, profile: Path, manifest: NativeMidLoraManifest):
        self.global_table = manifest.serving_ple
        self.scale = None
        if self.global_table is not None:
            # load_manifest already bound the complete combined file and its scalar.
            self.path = Path(self.global_table['model_path']) / self.global_table['file']
            self.original_stamp = stamp(self.path)
            self.scale = self.global_table['global_scale']
            self.kind = 'nvidia_fp8_global_scale'
        else:
            marker = json.loads((profile / 'native-ple.json').read_bytes())
            require(marker['storage'] == 'fp8_e4m3_rowscale' and marker['global_scale'] == 1.0,
                    'Expected the hash-bound FP8 row-scale PLE table')
            self.root = Path(marker['root']).resolve(strict=True)
            self.parts = marker['shards']
            self.kind = marker['storage']

    def read(self, entry: Entry) -> torch.Tensor:
        rows, width = entry.shape
        if self.global_table is not None:
            path = self.path
            require(stamp(path) == self.original_stamp, 'NVIDIA PLE file changed')
            name, scale_name = entry.name, None
        else:
            desc = self.parts[entry.part]
            path = (self.root / desc['file']).resolve(strict=True)
            require(path.is_relative_to(self.root) and desc['rows'] == rows and
                    sha256_file(path) == desc['sha256'], f'PLE shard identity mismatch: {entry.part}')
            name, scale_name = desc['data_tensor'], desc['scale_tensor']
        before = stamp(path)
        result = torch.empty((rows, width), dtype=torch.bfloat16)
        with safe_open(str(path), framework='pt', device='cpu') as f:
            data = f.get_slice(name)
            require(tuple(data.get_shape()) == entry.shape and data.get_dtype() == 'F8_E4M3',
                    f'Invalid FP8 PLE part: {entry.part}')
            scales = f.get_slice(scale_name) if scale_name is not None else None
            if scales is not None:
                require(scales.get_dtype() == 'F32' and tuple(scales.get_shape()) in ((rows,), (rows, 1)),
                        f'Invalid PLE row scales: {entry.part}')
            for start in range(0, rows, 32768):
                end = min(start + 32768, rows)
                chunk = data[start:end].float()
                scale = self.scale if scales is None else scales[start:end].reshape(-1, 1)
                result[start:end].copy_(chunk.mul_(scale))
        require(stamp(path) == before, f'PLE shard changed during read: {entry.part}')
        return result


def target_groups(manifest: NativeMidLoraManifest, weights: set[str]) -> dict[str, list[str]]:
    groups = {}
    for target in manifest.targets:
        routed = split_routed_target(target)
        base = routed[0] if routed else target
        require(base.startswith('model.layers.'), f'Unexpected adapter target: {target}')
        name = LANG + base.removeprefix('model.') + '.weight'
        require(name in weights, f'No base weight for {target}')
        groups.setdefault(name, []).append(target)
    for targets in groups.values():
        if split_routed_target(targets[0]):
            require(tuple(targets) == expand_routed_targets(targets[0], manifest.routed_rank),
                    f'Incomplete or reordered routed blocks for {targets[0]}')
        else:
            require(len(targets) == 1, f'Duplicate dense target: {targets[0]}')
    return groups


def fold(weight: torch.Tensor, targets: list[str], manifest: NativeMidLoraManifest,
         multiplier: float, stats: Counter) -> torch.Tensor:
    """B @ A in original physical projection order. Never requantize to FP4."""
    target = targets[0]
    if '.mlp.experts.' in target:
        kind, block, scale = 'routed', 4, manifest.routed_alpha / manifest.routed_rank
    elif '.shared_expert.' in target:
        kind, block, scale = 'shared', 8, manifest.alpha / manifest.rank
    else:
        kind = 'gdn' if '.linear_attn.' in target else 'qsa'
        block, scale = 8, manifest.attention_alpha / manifest.attention_rank
    delta = None
    for leaf in targets:
        a = manifest._tensors[leaf + '.lora_A']
        b = manifest._tensors[leaf + '.lora_B']
        require((b.shape[0], a.shape[1]) == tuple(weight.shape) and a.shape[0] == b.shape[1]
                and a.shape[0] % block == 0, f'Invalid projection shape: {leaf}')
        if multiplier != 1.0:
            b = b * multiplier
        for start in range(0, a.shape[0], block):
            term = b[:, start:start + block] @ a[start:start + block]
            if delta is None:
                delta = term
            else:
                delta.add_(term)
    merged = delta.mul_(scale).add_(weight).bfloat16()
    stats[kind + '_projections'] += 1
    stats[kind + '_elements'] += weight.numel()
    stats[kind + '_changed_after_bf16'] += torch.count_nonzero(merged != weight).item()
    return merged


def group_shards(entries: list[Entry], budget: int):
    group, used = [], 0
    for entry in entries:
        if group and used + entry.nbytes > budget:
            yield group
            group, used = [], 0
        group.append(entry)
        used += entry.nbytes
    if group:
        yield group


def check_finite(name: str, value: torch.Tensor) -> None:
    if value.is_floating_point():
        for chunk in value.view(-1).split(4 * 1024 * 1024):
            require(bool(torch.isfinite(chunk).all()), f'Nonfinite BF16 result: {name}')


def write_shard(path: Path, entries: list[Entry], checkpoint: IndexedCheckpoint, ple: PleReader,
                manifest: NativeMidLoraManifest, remaining: dict, multiplier: float, stats: Counter) -> str:
    tensors = {}
    for entry in entries:
        if entry.source == 'ple':
            value = ple.read(entry)
        elif entry.source in ('nvfp4', 'mtp_fp8'):
            # Match the frozen W4A16 reference's BF16 rounding before FP32 merging.
            value = checkpoint.decode_linear(entry.name.removesuffix('.weight'), 'cpu', torch.bfloat16)
        else:
            value = checkpoint.read(entry.name)
        require(tuple(value.shape) == entry.shape and value.numel() * value.element_size() == entry.nbytes,
                f'Wrong decoded geometry: {entry.name}')
        targets = remaining.pop(entry.name, None)
        if targets is not None:
            value = fold(value, targets, manifest, multiplier, stats)
        check_finite(entry.name, value)
        tensors[entry.name] = value
    save_file(tensors, str(path), metadata={'format': 'pt'})
    with safe_open(str(path), framework='pt', device='cpu') as output:
        require(set(output.keys()) == tensors.keys(), f'Shard inventory mismatch: {path.name}')
        for name, expected in tensors.items():
            saved = output.get_tensor(name)
            require(saved.dtype == expected.dtype and torch.equal(saved, expected), f'Readback mismatch: {name}')
    return sha256_file(path)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def export(args) -> dict:
    profile = args.profile.expanduser().resolve(strict=True)
    validate_qwen_exo_model_path(profile)
    config_file = profile / 'config.json'
    config_bytes = config_file.read_bytes()
    config = json.loads(config_bytes)
    binding = config.get('qwen_exo_native_mid_lora')
    require(config['model_type'] == 'qwen4_exp' and isinstance(binding, dict), 'Need an unmerged native Flash-Next LoRA profile')
    text = config['text_config']
    require(binding['schema'] in (1, 2), 'Unsupported native LoRA binding')
    if args.adapter_sha256 is not None:
        require(binding['adapter_sha256'] == args.adapter_sha256, 'Selected adapter does not match --adapter-sha256')
    base = Path(binding['base_profile']).resolve(strict=True)
    index_file = profile / 'model.safetensors.index.json'
    adapter = Path(binding['adapter_path']).resolve(strict=True)
    profile_files = [config_file, index_file, adapter, base / 'config.json',
                     base / 'model.safetensors.index.json', base / 'native-ple.json']
    if binding['schema'] == 1:
        profile_files.append(profile / 'native-ple.json')
        table_root = Path(json.loads((profile / 'native-ple.json').read_bytes())['root'])
    else:
        ple_binding = binding['serving_ple']
        table_root = Path(ple_binding['model_path'])
        profile_files.extend([table_root / 'config.json', table_root / ple_binding['file']])
    for name in SUPPORT:
        path = profile / name
        if path.is_file():
            profile_files.append(path)
        elif name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
            raise ValueError(f'Missing tokenizer asset: {name}')
    index_bytes = index_file.read_bytes()
    require(hashlib.sha256(index_bytes).hexdigest() == binding['base_index_sha256'], 'Wrong base index')
    shards = {profile / name for name in json.loads(index_bytes)['weight_map'].values()}
    del index_bytes
    before = {p: stamp(p) for p in [*profile_files, *shards]}
    with IndexedCheckpoint(profile, packed_cache_bytes=0) as checkpoint:
        entries = [*inventory(checkpoint, text), *ple_entries(binding, text)]
        by_name = {entry.name for entry in entries}
        require(len(by_name) == len(entries), 'Duplicate output weights')
        sizes = Counter()
        for entry in entries:
            sizes[entry.source] += entry.nbytes
        payload = sum(sizes.values())
        groups = list(group_shards(entries, args.shard_mib << 20))
        report = {'adapter_sha256': binding['adapter_sha256'], 'profile_schema': binding['schema'],
                  'payload_bytes': payload, 'payload_by_source': dict(sizes), 'tensors': len(entries),
                  'shards': len(groups), 'largest_shard_payload': max(sum(x.nbytes for x in g) for g in groups),
                  'output_dtype': 'bfloat16', 'rope': args.rope, 'write_requested': args.write}
        if not args.write:
            return report
        require(args.output is not None and args.adapter_sha256 == binding['adapter_sha256'],
                '--write requires --output and --adapter-sha256 matching the selected adapter')
        dest = args.output.expanduser().resolve()
        for protected in (REPO, base, profile, adapter.parent, table_root.resolve(strict=True)):
            require(not dest.is_relative_to(protected), 'Export to a separate location outside the repo and input profiles')
        require(not dest.exists(), f'Refusing existing output: {dest}')
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(shutil.disk_usage(dest.parent).free >= payload + 2 * GIB,
                'Not enough free space for BF16 payload and 2 GiB of metadata/headroom')
        manifest = load_manifest(profile)
        require(manifest is not None and manifest.schema == ROUTED_BLOCK_SCHEMA and
                manifest.adapter_sha256 == args.adapter_sha256 and manifest.inference_multiplier == 1.0 and
                manifest.profile_config_sha256 == hashlib.sha256(config_bytes).hexdigest(),
                'Expected the unchanged, unscaled native v7 routed-block adapter')
        # Only the original builder has a receipt for the NVIDIA shards. A
        # metadata-only training profile may omit it; still record actual hashes.
        source_receipt = base / 'native-ple-profile-receipt.json'
        source_hashes = {p.name: sha256_file(p) for p in sorted(shards)}
        if source_receipt.is_file():
            receipt = json.loads(source_receipt.read_bytes())
            mtp = receipt['recovered_mtp']
            expected = {**receipt['source_main_files'], mtp['file']: mtp['sha256']}
            require(source_hashes == expected, 'Source shard digest differs from original base receipt')
        report.update(source_shards=source_hashes, original_shard_receipt_verified=source_receipt.is_file())
        remaining = target_groups(manifest, by_name)
        ple = PleReader(profile, manifest)
        report.update(base_config_sha256=manifest.base_config_sha256, base_index_sha256=manifest.base_index_sha256,
                      profile_config_sha256=manifest.profile_config_sha256,
                      native_identity=manifest.base_identity_fingerprint, ple_source=ple.kind, ple_global_scale=ple.scale,
                      ple_source_sha256=(manifest.serving_ple['sha256'] if manifest.serving_ple else
                                         binding['base_identity']['native_ple_manifest_sha256']),
                      multiplier=args.multiplier, targets=len(manifest.targets), physical_targets=len(remaining))
        # Use the original model structure, not an EXO execution marker or a runtime LoRA binding.
        original = (base / 'config.json').read_bytes()
        require(hashlib.sha256(original).hexdigest() == manifest.base_config_sha256, 'Original base config changed')
        clean = json.loads(original)
        if args.rope == 'profile':
            for key in ('max_position_embeddings', 'rope_parameters'):
                clean['text_config'][key] = text[key]
        for section in (clean, clean['text_config']):
            for key in list(section):
                if key.startswith('qwen_exo_') or key == 'quantization_config':
                    del section[key]
            section['dtype'] = 'bfloat16'
        stats = Counter()
        with tempfile.TemporaryDirectory(prefix='.flash-next-merge-', dir=dest.parent) as tmp:
            out = Path(tmp) / 'model'
            out.mkdir(mode=0o700)
            weight_map, hashes = {}, {}
            for i, group in enumerate(groups, 1):
                filename = f'model-{i:05d}-of-{len(groups):05d}.safetensors'
                hashes[filename] = write_shard(out / filename, group, checkpoint, ple, manifest,
                                               remaining, args.multiplier, stats)
                weight_map.update((entry.name, filename) for entry in group)
                print(f'BF16 {i}/{len(groups)}: {filename}', file=sys.stderr, flush=True)
            require(not remaining and by_name == weight_map.keys(), 'Incomplete LoRA merge or tensor inventory')
            require(sum(v for k, v in stats.items() if k.endswith('_projections')) == report['physical_targets'],
                    'Target coverage mismatch')
            require(sum(v for k, v in stats.items() if k.endswith('_changed_after_bf16')) > 0,
                    'Adapter made no observable BF16 weight changes')
            write_json(out / 'config.json', clean)
            write_json(out / 'model.safetensors.index.json', {'metadata': {'total_size': payload}, 'weight_map': weight_map})
            for name in SUPPORT:
                if (profile / name) in before:
                    shutil.copyfile(profile / name, out / name)
            for path in out.iterdir():
                if path.name not in hashes:
                    hashes[path.name] = sha256_file(path)
            require(all(stamp(p) == sig for p, sig in before.items()), 'An input changed during export')
            require(not torch.cuda.is_initialized(), 'Unexpected GPU initialization')
            report.update(lora_merged=True, lora_runtime_adapter=False, statistics=dict(stats),
                          output_sha256=hashes, generation_verified=False, iq_quantized=False)
            write_json(out / 'merge-receipt.json', report)
            require(not dest.exists(), 'Output appeared during export')
            out.rename(dest)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--profile', type=Path, required=True, help='Bound EXO inference profile, not the training-state directory')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--adapter-sha256', help='Required for --write; pin the intended native adapter')
    parser.add_argument('--write', action='store_true', help='Actually export; default is read-only planning')
    parser.add_argument('--shard-mib', type=int, default=2048, help='Shard target; a single tensor is never split')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--multiplier', type=float, default=1.0, help='Explicit inference LoRA multiplier, never inferred from the shell')
    parser.add_argument('--rope', choices=('native', 'profile'), default='native', help='Original RoPE for local IQ3_S, or retain serving YaRN')
    args = parser.parse_args()
    if not 128 <= args.shard_mib <= 4096 or not 1 <= args.threads <= 256 or not 0 < args.multiplier <= 2:
        parser.error('Require 128..4096 MiB shards, 1..256 threads, and 0 < multiplier <= 2')
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        result = export(args)
    print(json.dumps({k: v for k, v in result.items() if k != 'output_sha256'}, indent=2))


if __name__ == '__main__':
    main()
