"""Exercise the launcher's native PLE checks without downloading model weights."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock


_source = Path(__file__).resolve().parents[3] / 'scripts/qwen_exo/local_ple.py'
_spec = importlib.util.spec_from_file_location('qexo_ple_test_module', _source)
ple = importlib.util.module_from_spec(_spec)
with mock.patch.dict(sys.modules, {_spec.name: ple}):
    _spec.loader.exec_module(ple)


class NativePlePackageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.table = self.root / 'table'
        self.table.mkdir()
        geometry = mock.patch.multiple(ple, ROWS=2, SHARDS=2)
        geometry.start()
        self.addCleanup(geometry.stop)
        self.manifest = self.root / 'native-ple.portable.json'
        self.config = dict(schema=1, storage='fp8_e4m3_rowscale', num_embeddings=4, rows_per_shard=2,
                           num_shards=2, embedding_dim=160, global_scale=1, hash=dict(ple.HASH),
                           root='table', shards=[None, None])
        self.shard(0)
        self.shard(1)

    def shard(self, index, *, scale=0.25, code=0x38, overlap=False):
        data = bytes([code]) * 320
        scales = struct.pack('<ff', scale, 0.125)
        arrays = [('data', 'F8_E4M3', [2, 160], data), ('scale', 'F32', [2], scales)]
        if index:
            arrays.reverse()
        header, payload = {}, b''
        for name, dtype, shape, blob in arrays:
            offset = 0 if overlap else len(payload)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + len(blob)])
            payload += blob
        raw = json.dumps(header).encode()
        packed = struct.pack('<Q', len(raw)) + raw + payload
        path = self.table / f'shard_{index}.safetensors'
        path.write_bytes(packed)
        self.config['shards'][index] = dict(file=path.name, rows=2, size=len(packed),
                                             data_tensor='data', scale_tensor='scale',
                                             sha256=hashlib.sha256(packed).hexdigest())

    def inspect(self, verify=True):
        self.manifest.write_text(json.dumps(self.config), encoding='utf-8')
        return ple.NativePle.inspect(self.root, verify=verify)

    def test_relocatable_and_both_tensor_orders(self):
        info = self.inspect()
        self.manifest.rename(self.root / 'native-ple.json')
        self.manifest = self.root / 'native-ple.json'
        self.config['root'] = '/unavailable/model-host/table'
        self.assertEqual(info, self.inspect())
        self.assertEqual(info.table, self.table)
        self.assertEqual(info.size, sum(p.stat().st_size for p in self.table.iterdir()))

    def test_no_silent_fallback_or_second_scale(self):
        self.config['global_scale'] = 2
        with self.assertRaisesRegex(ValueError, 'global scale'):
            self.inspect(False)
        self.config['global_scale'] = 1
        self.config['shards'].reverse()
        with self.assertRaisesRegex(ValueError, 'order'):
            self.inspect(False)
        self.config['shards'].reverse()
        self.config['hash']['multipliers'] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.inspect(False)

    def test_payload_corruption_and_truncation(self):
        shard = self.table / 'shard_1.safetensors'
        raw = shard.read_bytes()
        shard.write_bytes(raw[:-1] + b'\x01')
        self.inspect(False)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.inspect()
        shard.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, 'size'):
            self.inspect(False)
        shard.unlink()
        with self.assertRaises(FileNotFoundError):
            self.inspect(False)

    def test_reject_invalid_values_even_with_matching_digest(self):
        for scale in (0, -1, float('inf'), float('nan')):
            self.shard(0, scale=scale)
            with self.assertRaisesRegex(ValueError, 'scale'):
                self.inspect()
        for code in (0x7f, 0xff):
            self.shard(0, code=code)
            with self.assertRaisesRegex(ValueError, 'E4M3FN'):
                self.inspect()
        self.shard(0, overlap=True)
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.inspect(False)
