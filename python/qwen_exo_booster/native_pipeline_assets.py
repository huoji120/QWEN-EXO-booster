"""Verify immutable native weight payloads before distributed model admission."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat


def _digest(path):
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('pipeline_asset_not_regular: ' + str(path))
    with path.open('rb') as f:
        value = hashlib.file_digest(f, 'sha256').hexdigest()
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(before, key) != getattr(after, key) for key in fields):
        raise ValueError('pipeline_asset_changed_during_verification: ' + str(path))
    return value, after.st_size


def verify_pipeline_assets(profile, weight_manifest, expected_manifest_sha256):
    """No receipt-only bypass: every rank hashes its actual weight/PLE bytes."""
    root = Path(profile).resolve()
    path = Path(weight_manifest)
    manifest_sha, _ = _digest(path)
    if manifest_sha != expected_manifest_sha256:
        raise ValueError('pipeline_weight_manifest_hash_mismatch')
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError('pipeline_weight_manifest_empty')
    seen, verified = set(), []
    for item in entries:
        name = item['name']
        if not isinstance(name, str) or Path(name).name != name or name in seen:
            raise ValueError('pipeline_weight_manifest_filename_invalid')
        seen.add(name)
        digest, size = _digest(root / name)
        if size != item['bytes'] or digest != item['sha256']:
            raise ValueError('pipeline_backbone_payload_mismatch: ' + name)
        verified.append(('weight/' + name, size, digest))
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    indexed_files = set(index['weight_map'].values())
    config = json.loads((root / 'config.json').read_text())
    ple_binding = config['qwen_exo_native_ple']
    ple_path = root / ple_binding['manifest']
    ple_digest, _ = _digest(ple_path)
    if ple_digest != ple_binding['manifest_sha256']:
        raise ValueError('pipeline_ple_manifest_hash_mismatch')
    ple = json.loads(ple_path.read_text())
    ple_root = Path(ple['root'])
    ple_names = set()
    for item in ple['shards']:
        name = item['file']
        if not isinstance(name, str) or Path(name).name != name or name in ple_names:
            raise ValueError('pipeline_ple_filename_invalid')
        ple_names.add(name)
        digest, size = _digest(ple_root / name)
        if size != item['size'] or digest != item['sha256']:
            raise ValueError('pipeline_ple_payload_mismatch: ' + name)
        verified.append(('ple/' + name, size, digest))
    # PLE tensor names can point to a logical combined-file name in the index;
    # native PLE rows are served exclusively through the separately verified table.
    missing = indexed_files - seen
    if missing:
        unverified = [name for name, file in index['weight_map'].items()
                      if file in missing and '.ngram_embedding' not in name]
        if unverified:
            raise ValueError('pipeline_unverified_indexed_weight: ' + unverified[0])
    inventory = hashlib.sha256(json.dumps(verified, separators=(',', ':')).encode()).hexdigest()
    return {'weight_manifest_sha256': manifest_sha, 'ple_manifest_sha256': ple_digest,
            'inventory_sha256': inventory, 'files': len(verified),
            'bytes': sum(item[1] for item in verified)}
