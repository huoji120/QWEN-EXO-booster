"""Actual byte-integrity boundaries for distributed frozen-model admission."""
import hashlib
import json
from pathlib import Path

import pytest

from qwen_exo_booster.native_pipeline_assets import verify_pipeline_assets


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assets(tmp_path):
    profile = tmp_path / 'profile'
    table = tmp_path / 'table'
    profile.mkdir()
    table.mkdir()
    weight = profile / 'weights.safetensors'
    shard = table / 'shard_0.safetensors'
    # Payload format parsing belongs to the native loader; this admission gate
    # must hash actual bytes, including changes that preserve every file size.
    weight.write_bytes(bytes(range(256)) * 4)
    shard.write_bytes(bytes(reversed(range(256))) * 4)
    ple = profile / 'native-ple.json'
    ple.write_text(json.dumps({'root': str(table), 'shards': [
        {'file': shard.name, 'size': shard.stat().st_size, 'sha256': _sha(shard)}]}))
    (profile / 'config.json').write_text(json.dumps({'qwen_exo_native_ple': {
        'manifest': ple.name, 'manifest_sha256': _sha(ple)}}))
    (profile / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
        'model.language_model.layers.0.weight': weight.name,
        'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight': 'logical-ple.safetensors'}}))
    manifest = tmp_path / 'weights.json'
    manifest.write_text(json.dumps([{'name': weight.name, 'bytes': weight.stat().st_size,
                                    'sha256': _sha(weight)}]))
    return profile, manifest, _sha(manifest), weight, shard


@pytest.mark.parametrize('changed', ['backbone', 'ple'])
def test_same_size_payload_corruption_is_rejected(tmp_path, changed):
    profile, manifest, digest, weight, shard = _assets(tmp_path)
    receipt = verify_pipeline_assets(profile, manifest, digest)
    assert receipt['bytes'] == 2048
    target = weight if changed == 'backbone' else shard
    original_size = target.stat().st_size
    with target.open('r+b') as stream:
        stream.seek(97)
        stream.write(b'X')
    assert target.stat().st_size == original_size
    with pytest.raises(ValueError, match='payload_mismatch'):
        verify_pipeline_assets(profile, manifest, digest)


def test_replacing_expected_hashes_cannot_bypass_pinned_manifest(tmp_path):
    profile, manifest, digest, weight, _ = _assets(tmp_path)
    weight.write_bytes(b'Q' * weight.stat().st_size)
    records = json.loads(manifest.read_text())
    records[0]['sha256'] = _sha(weight)
    manifest.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='manifest_hash_mismatch'):
        verify_pipeline_assets(profile, manifest, digest)


def test_uncovered_indexed_backbone_is_rejected(tmp_path):
    profile, manifest, digest, _, _ = _assets(tmp_path)
    index = profile / 'model.safetensors.index.json'
    rows = json.loads(index.read_text())
    rows['weight_map']['model.language_model.layers.2.weight'] = 'unverified.safetensors'
    index.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='unverified_indexed_weight'):
        verify_pipeline_assets(profile, manifest, digest)
