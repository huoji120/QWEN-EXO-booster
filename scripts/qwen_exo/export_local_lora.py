"""Export only a verified v7 LoRA. Never open, merge, or re-quantize the public IQ3_S base."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
from local_lora import DENSE_ELEMENTS, HEADER, LAYERS, MAGIC, MLP, ROUTE_ELEMENTS, dense_projections

REPO = Path(__file__).resolve().parents[2]


def _gguf_heads(name, a, b):
    # Flash-Next GGUF uses tiled value heads (t % 16), HF groups them (v // 3).
    # Out reads those columns; the other projections write the corresponding rows.
    if '.linear_attn.' in name:
        if name.endswith('.out_proj'):
            a = a.reshape(16, 16, 3, 128).transpose(1, 2).reshape_as(a)
        else:
            start = 4096 if name.endswith('.in_proj_qkv') else 0
            tail = b[start:]
            tiled = tail.reshape(16, 3, -1, 16).transpose(0, 1).reshape_as(tail)
            if start:
                b = b.clone()
                b[start:] = tiled
            else:
                b = tiled
    return a, b


def export(opts):
    import torch
    from qwen_exo_booster.native_mid_lora_serving import load_manifest
    from qwen_exo_booster.native_routed_lora_geometry import ROUTED_BLOCK_SCHEMA, expand_routed_targets

    base = tuple(bytes.fromhex(x) for x in opts.base_sha256)
    if not 1 <= len(base) <= 128 or len(set(base)) != len(base):
        raise ValueError('Provide one distinct --base-sha256 per IQ3_S shard in model order')
    profile = opts.profile.expanduser().resolve(strict=True)
    dest = opts.output.expanduser().resolve()
    manifest = load_manifest(profile)
    if (manifest is None or manifest.schema != ROUTED_BLOCK_SCHEMA or
            manifest.adapter_sha256 != opts.adapter_sha256 or manifest.inference_multiplier != 1.0 or
            (manifest.first_layer, manifest.last_layer, manifest.rank, manifest.attention_rank, manifest.routed_rank)
            != (16, 47, 32, 16, 8)):
        raise ValueError('Expected the pinned, unscaled layers 16..47 native v7 rank 32/16/8 adapter')
    for parent in (REPO, profile, manifest.base_profile, manifest.adapter_path.parent):
        if dest.is_relative_to(parent):
            raise ValueError('Write to a separate release directory, outside source and model directories')
    if dest.exists():
        raise FileExistsError(dest)
    width = 2 if opts.routed_dtype == 'bf16' else 4
    header = HEADER.pack(MAGIC, width, len(base), DENSE_ELEMENTS, bytes.fromhex(manifest.adapter_sha256))
    size = len(header) + 32 * (1 + len(base)) + DENSE_ELEMENTS * 4 + len(LAYERS) * ROUTE_ELEMENTS * width
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < size:
        raise OSError(f'Adapter requires {size} bytes')
    tensors = manifest._tensors
    remaining = set(manifest.targets)

    def pair(key, i, o, r):
        remaining.remove(key)
        a, b = tensors[key + '.lora_A'], tensors[key + '.lora_B']
        if tuple(a.shape) != (r, i) or tuple(b.shape) != (o, r):
            raise ValueError(f'Unexpected LoRA shape: {key}')
        return a, b

    digest = hashlib.sha256(header)
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / 'adapter.qxl'
        with output.open('xb') as file:
            file.write(header)
            file.write(bytes(32))
            ids = b''.join(base)
            file.write(ids)
            digest.update(ids)

            def emit(tensor):
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError('Nonfinite adapter after conversion')
                view = memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast('B')
                digest.update(view)
                file.write(view)

            for layer in LAYERS:
                for key, i, o, r in dense_projections(layer):
                    a, b = _gguf_heads(key, *pair(key, i, o, r))
                    emit(a)
                    emit(b * (manifest.alpha / r) if r == 32 else b)
            # Write 16 experts per batch. Blocks are independent rank-four
            # leaves, not 2 experts. The training scale is alpha/effective rank.
            scratch = torch.empty((16, 3, 8 * 3200), dtype=torch.float32)
            for layer in LAYERS:
                for start in range(0, 512, len(scratch)):
                    for j in range(len(scratch)):
                        for p, proj in enumerate(MLP):
                            i, o = (640, 2560) if p == 2 else (2560, 640)
                            buf = scratch[j, p]
                            a, b = buf[:8 * i].view(8, i), buf[8 * i:].view(o, 8)
                            key = f'model.layers.{layer}.mlp.experts.{start + j}.{proj}'
                            for k, leaf in enumerate(expand_routed_targets(key, 8)):
                                aa, bb = pair(leaf, i, o, 4)
                                a[k * 4:k * 4 + 4].copy_(aa)
                                b[:, k * 4:k * 4 + 4].copy_(bb)
                            b.mul_(manifest.routed_alpha / manifest.routed_rank)
                    emit(scratch.bfloat16() if width == 2 else scratch)
            if remaining or file.tell() != size:
                raise ValueError('Incomplete projection coverage or invalid adapter length')
            file.seek(len(header))
            file.write(digest.digest())
            file.flush()
            os.fsync(file.fileno())
        # Never replace an existing release, including a concurrent export.
        os.link(output, dest)
    print(f'{dest}: {size} bytes, adapter ID {digest.hexdigest()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--profile', type=Path, required=True)
    ap.add_argument('--adapter-sha256', required=True)
    ap.add_argument('--base-sha256', required=True, action='append', help='Ordered public IQ3_S GGUF SHA256; repeat per shard')
    ap.add_argument('--routed-dtype', choices=('fp32', 'bf16'), default='fp32')
    ap.add_argument('--output', type=Path, required=True)
    opts = ap.parse_args()
    if not all(re.fullmatch('[0-9a-f]{64}', x) for x in [opts.adapter_sha256, *opts.base_sha256]):
        ap.error('Use lowercase full SHA-256 digests')
    if sys.byteorder != 'little':
        ap.error('Requires a little-endian host')
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1')
    sys.path.insert(0, str(REPO / 'python'))
    export(opts)


if __name__ == '__main__':
    main()
