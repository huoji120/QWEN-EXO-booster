import json
import hashlib
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from sglang.srt.environ import envs
from sglang.srt.models.qwen4_ple_nvme import NVMePLEEmbedding, PLEFileReader, PLEManifest, PLEShard


def load_checkpoint_scale(table, scale):
    from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model.model.ple = torch.nn.Module()
    model.model.ple.ple_embedding = torch.nn.Module()
    model.model.ple.ple_embedding.ngram_embedding = table
    name = "model.ple.ple_embedding.ngram_embedding.weight_scale"
    model._load_qwen4_exp_ple_buffer(
        name, torch.tensor([scale], dtype=torch.bfloat16), dict(model.named_buffers()), set()
    )


class TestOptionalNativeAdapterLoad(unittest.TestCase):
    def make_model(self, **outer_fields):
        from sglang.srt.models import qwen4_exp

        config = SimpleNamespace(
            _name_or_path="Qwen/adapter-free-repository",
            text_config=SimpleNamespace(
                num_experts=None, tie_word_embeddings=False, language_only=True
            ),
            **outer_fields,
        )

        def init_vl(model, outer_config, *args):
            torch.nn.Module.__init__(model)
            # Match Qwen3VL's ownership: self.config is the nested text config.
            model.config = outer_config.text_config
            model.model = torch.nn.Module()
            model.model.start_layer = model.model.end_layer = 0
            model.visual = None
            model.logits_processor = torch.nn.Module()
            model.pp_group = SimpleNamespace(world_size=1)

        with (
            patch.object(qwen4_exp.Qwen3VLForConditionalGeneration, "__init__", init_vl),
            patch.object(qwen4_exp, "enforce_sm120_profile_runtime"),
            patch.object(qwen4_exp, "enforce_sm121_dense_profile_runtime"),
        ):
            model = qwen4_exp.Qwen4ExpForConditionalGeneration(config)
        self.assertIs(model.config, config.text_config)
        model.weight = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        return model

    def test_adapter_free_repo_load_needs_no_local_path_or_server_context(self):
        model = self.make_model()
        with (
            patch("sglang.srt.models.qwen4_exp.get_server_args",
                  side_effect=AssertionError("adapter-free load accessed server context")),
            patch("qwen_exo_booster.native_mid_lora_serving.install") as install,
        ):
            loaded = model.load_weights([("weight", torch.ones(2))])
        install.assert_not_called()
        self.assertIn("weight", loaded)
        torch.testing.assert_close(model.weight, torch.ones(2))

    def test_invalid_present_outer_declaration_is_rejected(self):
        for declaration in (None, False, "", {}, {"schema": 2}):
            with self.subTest(declaration=declaration), tempfile.TemporaryDirectory() as root:
                (Path(root) / "config.json").write_text(json.dumps({
                    "qwen_exo_native_mid_lora": declaration,
                }))
                model = self.make_model(qwen_exo_native_mid_lora=declaration)
                with (
                    patch("sglang.srt.models.qwen4_exp.get_server_args",
                          return_value=SimpleNamespace(model_path=root, enable_qwen_exo=True)),
                    patch("sglang.srt.models.qwen4_exp.get_parallel",
                          return_value=SimpleNamespace(tp_size=1)),
                    self.assertRaisesRegex(ValueError, "native_mid_lora_manifest_schema_invalid"),
                ):
                    model.load_weights([])
                self.assertFalse(hasattr(model, "_qwen_exo_native_mid_lora"))

    def test_declared_adapter_requires_exo_before_install(self):
        model = self.make_model(qwen_exo_native_mid_lora={})
        with (
            patch("sglang.srt.models.qwen4_exp.get_server_args",
                  return_value=SimpleNamespace(enable_qwen_exo=False)),
            patch("qwen_exo_booster.native_mid_lora_serving.install") as install,
            self.assertRaisesRegex(RuntimeError, "QWEN-EXO profile state isolation"),
        ):
            model.load_weights([])
        install.assert_not_called()

    def test_loaded_declaration_cannot_disappear_from_profile(self):
        model = self.make_model(qwen_exo_native_mid_lora={})
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "config.json").write_text("{}")
            with (
                patch("sglang.srt.models.qwen4_exp.get_server_args",
                      return_value=SimpleNamespace(model_path=root, enable_qwen_exo=True)),
                patch("sglang.srt.models.qwen4_exp.get_parallel",
                      return_value=SimpleNamespace(tp_size=1)),
                self.assertRaisesRegex(ValueError, "declared_profile_missing_manifest"),
            ):
                model.load_weights([])


class TestNativePLEDisk(unittest.TestCase):
    def test_loader_releases_replaced_parameters_without_cyclic_gc(self):
        import gc
        import weakref
        from types import SimpleNamespace
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration

        model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(num_experts=None, tie_word_embeddings=False)
        model.weight = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        original = weakref.ref(model.weight)
        enabled = gc.isenabled()
        gc.disable()
        try:
            loaded = model.load_weights([("weight", torch.ones(2))])
            self.assertIn("weight", loaded)
            torch.testing.assert_close(model.weight, torch.ones(2))
            model.weight = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
            self.assertIsNone(original())
        finally:
            if enabled:
                gc.enable()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        self.first = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], dtype=torch.float8_e4m3fn)
        self.last = torch.tensor([[9., 10., 11., 12.]], dtype=torch.float8_e4m3fn)
        # Physical order in a combined shard is not necessarily numerical order.
        save_file({f"{self.prefix}.shard_1.weight": self.last,
                   f"{self.prefix}.shard_0.weight": self.first}, str(self.root / "weights.safetensors"))
        self.index = {"weight_map": {
            f"{self.prefix}.shard_0.weight": "weights.safetensors",
            f"{self.prefix}.shard_1.weight": "weights.safetensors",
        }}
        self.write_index()

    def write_index(self):
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index))

    def test_lookup_preserves_order_duplicates_and_short_final_shard(self):
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=3, embedding_dim=4, expected_shards=2)
            self.addCleanup(table.close)
            ids = torch.tensor([[2, 0], [1, 2]])
            actual = table(ids)
            expected = torch.tensor([[[9., 10., 11., 12.], [1., 2., 3., 4.]],
                                     [[5., 6., 7., 8.], [9., 10., 11., 12.]]], dtype=torch.bfloat16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pending_gathers_keep_independent_decoded_rows(self):
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=3, embedding_dim=4, expected_shards=2)
            self.addCleanup(table.close)
            first = table.start_gather(torch.tensor([2, 0]))
            second = table.start_gather(torch.tensor([1]))
            actual_second = table.finish_gather(second, torch.device("cpu"))
            actual_first = table.finish_gather(first, torch.device("cpu"))
            torch.testing.assert_close(actual_second, self.first[1:].to(torch.bfloat16), rtol=0, atol=0)
            torch.testing.assert_close(actual_first, torch.cat([self.last.to(torch.bfloat16), self.first[:1].to(torch.bfloat16)]), rtol=0, atol=0)
            empty = table(torch.empty((2, 0), dtype=torch.int64))
            self.assertEqual(empty.shape, (2, 0, 4))

    def test_cached_pending_gathers_survive_input_change_and_reverse_finish(self):
        with patch.dict(os.environ, {"QWEN_EXO_PLE_RAW_CACHE_BYTES": "8"}), \
                envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=3, embedding_dim=4, expected_shards=2)
        self.addCleanup(table.close)
        ids = torch.tensor([2, 0])
        first = table.start_gather(ids)
        ids.copy_(torch.tensor([1, 2]))
        second = table.start_gather(ids)
        # A second request can replace both row-cache entries before the
        # first pending output is consumed; payload ownership is independent.
        actual_second = table.finish_gather(second, torch.device("cpu"))
        actual_first = table.finish_gather(first, torch.device("cpu"))
        source = torch.cat([self.first.to(torch.bfloat16), self.last.to(torch.bfloat16)])
        torch.testing.assert_close(actual_first, source[[2, 0]], rtol=0, atol=0)
        torch.testing.assert_close(actual_second, source[[1, 2]], rtol=0, atol=0)
        self.assertEqual(table.reader._raw_cache_limit, 8)
        self.assertLessEqual(table.reader._raw_cache_size, 8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_pinned_staging_waits_for_copies_on_different_streams_and_close(self):
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=3, embedding_dim=4, expected_shards=2)
            self.addCleanup(table.close)
            device = torch.device("cuda", torch.cuda.current_device())
            first_stream, second_stream = torch.cuda.Stream(), torch.cuda.Stream()
            first_pending = table.start_gather(torch.tensor([2, 0]))
            second_pending = table.start_gather(torch.tensor([1]))
            with torch.cuda.stream(first_stream):
                torch.cuda._sleep(50_000_000)
            first = table.finish_gather(first_pending, device, stream=first_stream)
            second = table.finish_gather(second_pending, device, stream=second_stream)
            table.close()
            torch.testing.assert_close(first.cpu(), torch.cat([self.last.to(torch.bfloat16), self.first[:1].to(torch.bfloat16)]), rtol=0, atol=0)
            torch.testing.assert_close(second.cpu(), self.first[1:].to(torch.bfloat16), rtol=0, atol=0)

    def test_original_fp8_checkpoint_retains_global_scale(self):
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=3, embedding_dim=4, expected_shards=2)
            self.addCleanup(table.close)
            load_checkpoint_scale(table, 0.25)
            actual = table(torch.tensor([0])) * table.weight_scale
            expected = torch.tensor([[0.25, 0.5, 0.75, 1.0]], dtype=torch.bfloat16)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_native_bf16_snapshot_uses_two_byte_rows(self):
        values = torch.tensor([[0.125, -2.0, 7.0, 32.0]], dtype=torch.bfloat16)
        save_file({f"{self.prefix}.shard_0.weight": values}, str(self.root / "bf16.safetensors"))
        self.index["weight_map"] = {f"{self.prefix}.shard_0.weight": "bf16.safetensors"}
        self.write_index()
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(self.root, num_embeddings=1, embedding_dim=4, expected_shards=1)
            self.addCleanup(table.close)
            load_checkpoint_scale(table, 0.00019931793212890625)
            torch.testing.assert_close(table(torch.tensor([0])) * table.weight_scale, values, rtol=0, atol=0)

    def test_rejects_truncated_tensor_payload_before_lookup(self):
        path = self.root / "weights.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete native FP8"):
            PLEManifest.from_snapshot(self.root, expected_shards=2)

    def test_rejects_checkpoint_path_escape(self):
        self.index["weight_map"][f"{self.prefix}.shard_1.weight"] = "../weights.safetensors"
        self.write_index()
        with self.assertRaisesRegex(ValueError, "escapes"):
            PLEManifest.from_snapshot(self.root, expected_shards=2)

    def test_rejects_out_of_range_rows_not_padding_to_zero(self):
        manifest = PLEManifest.from_snapshot(self.root, expected_shards=2)
        for row in (-1, 3):
            with self.assertRaises(IndexError):
                manifest.locate(row)


class TestPLEFileReader(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.backends = ["mmap"] + (["pread"] if hasattr(os, "pread") else [])

    def _fixture(self, storage, scale_mode):
        dtype = {"bf16": torch.bfloat16, "f16": torch.float16, "fp8_e4m3": torch.float8_e4m3fn}[storage]
        values = torch.tensor([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], dtype=dtype)
        raw = values.view(torch.uint8).numpy().tobytes()
        row_bytes = 3 * values.element_size()
        path = self.root / "rows.bin"
        payload = bytearray(b"header!")
        shards = [None, None]
        # Reversed physical order, shared file, independent data/scale offsets.
        for index, start, end in ((1, 2, 3), (0, 0, 2)):
            offset = len(payload)
            payload.extend(raw[start * row_bytes:end * row_bytes])
            payload.extend(b"gap")
            scale_offset, scale_row_bytes = -1, 0
            if scale_mode == "row" or scale_mode == "global" or (scale_mode == "mixed" and index == 0):
                scale_offset, scale_row_bytes = len(payload), 4
                scale_values = [2., 3., 4.][start:end] if scale_mode == "row" else [float(index + 2)]
                payload.extend(struct.pack("<" + "f" * len(scale_values), *scale_values))
            shards[index] = PLEShard(path, start, end, offset, row_bytes, scale_offset, scale_row_bytes)
            payload.extend(b"tail")
        path.write_bytes(payload)
        manifest = PLEManifest("fixture", 3, 3, 2, tuple(shards), storage=storage,
                               scale_is_per_row=scale_mode == "row")
        scales = {"row": [2., 3., 4.], "global": [2., 2., 3.], "mixed": [2., 2., 1.]}.get(scale_mode)
        return manifest, raw, scales

    def test_raw_bytes_and_scales_preserve_order_across_storage_and_backends(self):
        ids = [2, 0, 1, 2, 1, 0]
        for storage in ("bf16", "f16", "fp8_e4m3"):
            for scale_mode in ("none", "row", "global", "mixed"):
                manifest, raw, scales = self._fixture(storage, scale_mode)
                row_bytes = manifest.shards[0].row_bytes
                expected = b"".join(raw[row * row_bytes:(row + 1) * row_bytes] for row in ids)
                expected_scales = b"" if scales is None else struct.pack("<6f", *(scales[row] for row in ids))
                for backend in self.backends:
                    with self.subTest(storage=storage, scale_mode=scale_mode, backend=backend):
                        reader = PLEFileReader(manifest, backend)
                        try:
                            self.assertEqual(reader.read_rows(ids), (expected, expected_scales))
                            self.assertEqual(reader.read_rows([]), (b"", b""))
                            for invalid in (-1, 3, 1 << 80):
                                with self.assertRaises(IndexError):
                                    reader.read_rows([0, invalid])
                        finally:
                            reader.close()

    def test_small_and_vectorized_mmap_paths_preserve_identical_records(self):
        for count in (1, 8, 32, 128, 129, 256):
            ids = ([2, 0, 1, 2] * ((count + 3) // 4))[:count]
            for storage in ("bf16", "f16", "fp8_e4m3"):
                for scale_mode in ("none", "row", "global", "mixed"):
                    manifest, raw, scales = self._fixture(storage, scale_mode)
                    width = manifest.shards[0].row_bytes
                    expected = b"".join(raw[row * width:(row + 1) * width] for row in ids)
                    expected_scales = b"" if scales is None else struct.pack(
                        f"<{count}f", *(scales[row] for row in ids)
                    )
                    reader = PLEFileReader(manifest, "mmap")
                    try:
                        with self.subTest(count=count, storage=storage, scale_mode=scale_mode):
                            self.assertEqual(reader.read_rows(ids), (expected, expected_scales))
                            for invalid in (-1, 3, 1 << 80):
                                with self.assertRaises(IndexError):
                                    reader.read_rows(ids[:-1] + [invalid])
                    finally:
                        reader.close()

    def test_mmap_chunk_boundary_preserves_duplicates_and_scale_alignment(self):
        manifest, raw, scales = self._fixture("bf16", "row")
        ids = [2, 0, 1, 2] * 400_000
        expected = b"".join(raw[row * 6:(row + 1) * 6] for row in [2, 0, 1, 2]) * 400_000
        expected_scales = struct.pack("<4f", *(scales[row] for row in [2, 0, 1, 2])) * 400_000
        reader = PLEFileReader(manifest, "mmap")
        try:
            self.assertEqual(reader.read_rows(ids), (expected, expected_scales))
        finally:
            reader.close()

    def test_truncated_rows_and_scales_raise_and_release_mapping_views(self):
        for backend in self.backends:
            for scale in (False, True):
                with self.subTest(backend=backend, scale=scale):
                    path = self.root / "short.bin"
                    path.write_bytes(b"\x01\x02\x03" + (b"\x00\x00" if scale else b""))
                    shard = PLEShard(path, 0, 1, 0, 3 if scale else 4,
                                     scale_offset=3 if scale else -1,
                                     scale_row_bytes=4 if scale else 0)
                    manifest = PLEManifest("short", 3, 1, 1, (shard,), scale_is_per_row=True)
                    reader = PLEFileReader(manifest, backend)
                    try:
                        with self.assertRaisesRegex(OSError, "incomplete PLE row"):
                            reader.read_rows([0])
                    finally:
                        reader.close()

    def test_raw_cache_matches_independent_bytes_and_original_lookup(self):
        for storage in ("bf16", "f16", "fp8_e4m3"):
            for scale_mode in ("none", "row", "global", "mixed"):
                manifest, raw, scales = self._fixture(storage, scale_mode)
                reader = PLEFileReader(manifest, "mmap", raw_cache_bytes=64)
                original = PLEFileReader(manifest, "mmap")
                try:
                    with patch.object(reader, "_read_mmap_record", wraps=reader._read_mmap_record) as reads:
                        for ids in ([2, 0, 1, 2], [1, 2, 0], [0, 0], []):
                            width = manifest.shards[0].row_bytes
                            expected = b"".join(raw[row * width:(row + 1) * width] for row in ids)
                            expected_scales = b"" if scales is None else struct.pack(
                                f"<{len(ids)}f", *(scales[row] for row in ids)
                            )
                            result = reader.read_rows(ids)
                            self.assertEqual(result, (expected, expected_scales))
                            self.assertEqual(result, original.read_rows(ids))
                        # Every later duplicate or changed-order hit eliminates
                        # one mapped record/scale lookup, not a GPU transfer.
                        self.assertEqual(reads.call_count, 3)
                        for invalid in (-1, 3, 1 << 80, 0.5):
                            with self.assertRaises(IndexError):
                                reader.read_rows([0, invalid])
                        self.assertEqual(reads.call_count, 3)
                finally:
                    reader.close()
                    original.close()

    def test_random_mmap_advice_preserves_order_scales_and_cache_ownership(self):
        import mmap
        if not hasattr(mmap.mmap, "madvise") or not hasattr(mmap, "MADV_RANDOM"):
            self.skipTest("MADV_RANDOM is unavailable")
        manifest, _, _ = self._fixture("fp8_e4m3", "row")
        original = PLEFileReader(manifest, "mmap")
        candidate = PLEFileReader(manifest, "mmap", raw_cache_bytes=64, mmap_advice="random")
        try:
            for rows in ([2, 0, 1, 2], [0, 2], [1] * 129, []):
                self.assertEqual(candidate.read_rows(rows), original.read_rows(rows))
            payload = candidate.read_rows([2])
            candidate.close()
            self.assertEqual(payload, original.read_rows([2]))
        finally:
            candidate.close()
            original.close()
        with self.assertRaises(ValueError):
            PLEFileReader(manifest, "mmap", mmap_advice="invalid")
        if hasattr(os, "pread"):
            with self.assertRaises(ValueError):
                PLEFileReader(manifest, "pread", mmap_advice="random")

    def test_raw_cache_eviction_bypass_and_owned_payloads(self):
        manifest, raw, scales = self._fixture("fp8_e4m3", "row")
        reader = PLEFileReader(manifest, "mmap", raw_cache_bytes=14)
        original = PLEFileReader(manifest, "mmap")
        try:
            first = reader.read_rows([0, 1])
            saved_first = tuple(bytes(part) for part in first)
            with patch.object(reader, "_read_mmap_record", wraps=reader._read_mmap_record) as reads:
                # Touch row 0, then evict row 1. A later row 1 must be read.
                reader.read_rows([0, 2])
                self.assertEqual(list(reader._raw_cache), [0, 2])
                reader.read_rows([1])
                self.assertEqual(reads.call_count, 2)
                self.assertLessEqual(reader._raw_cache_size, 14)
                self.assertEqual(first, saved_first)
                # Returned bytes cannot poison future cache hits.
                first[0][:] = b"\x00" * len(first[0])
                first[1][:] = b"\x00" * len(first[1])
                self.assertEqual(reader.read_rows([1, 0]), original.read_rows([1, 0]))
                before = (list(reader._raw_cache), reads.call_count)
                ids = [2, 1, 0] * 43
                self.assertEqual(reader.read_rows(ids), original.read_rows(ids))
                self.assertEqual((list(reader._raw_cache), reads.call_count), before)
        finally:
            reader.close()
            original.close()

    def test_raw_cache_close_invalidates_replaced_snapshot(self):
        manifest, raw, scales = self._fixture("fp8_e4m3", "row")
        reader = PLEFileReader(manifest, "mmap", raw_cache_bytes=64)
        first = reader.read_rows([0, 2])
        saved = tuple(bytes(part) for part in first)
        reader.close()
        reader.close()
        self.assertEqual(reader._raw_cache_size, 0)
        self.assertFalse(reader._raw_cache)
        shard = manifest.shards[0]
        replacement = bytearray(shard.path.read_bytes())
        replacement[shard.offset:shard.offset + 3] = b"\x80\xff\x00"
        replacement[shard.scale_offset:shard.scale_offset + 4] = struct.pack("<f", -0.0)
        shard.path.write_bytes(replacement)
        original = PLEFileReader(manifest, "mmap")
        try:
            current = reader.read_rows([0, 2])
            self.assertEqual(current, original.read_rows([0, 2]))
            self.assertNotEqual(current, saved)
            self.assertEqual(first, saved)
        finally:
            reader.close()
            original.close()

    def test_raw_cache_limits_and_all_fp8_encodings_are_byte_exact(self):
        path = self.root / "encodings.bin"
        # Include signed zero, infinity and NaN scale encodings without doing
        # floating-point arithmetic in either the candidate or the oracle.
        raw = bytes(range(256)) * 17
        scale_bytes = struct.pack("<4I", 0x80000000, 0x7f800000, 0x7fc00001, 0x3f800000) * 1088
        path.write_bytes(raw + scale_bytes)
        count = len(raw)
        manifest = PLEManifest("encodings", 1, count, count,
                               (PLEShard(path, 0, count, 0, 1, count, 4),),
                               storage="fp8_e4m3_rowscale", scale_is_per_row=True)
        reader = PLEFileReader(manifest, "mmap", raw_cache_bytes=8 * 1024 * 1024)
        try:
            for start in range(0, count, 128):
                ids = list(range(start, min(start + 128, count)))
                self.assertEqual(reader.read_rows(ids),
                                 (raw[start:start + len(ids)], scale_bytes[start * 4:(start + len(ids)) * 4]))
            self.assertEqual(len(reader._raw_cache), 4096)
            self.assertEqual(reader._raw_cache_size, 4096 * 5)
        finally:
            reader.close()
        for budget in (-1, 8 * 1024 * 1024 + 1, 1.5):
            with self.assertRaises(ValueError):
                PLEFileReader(manifest, "mmap", raw_cache_bytes=budget)
        if hasattr(os, "pread"):
            with self.assertRaisesRegex(ValueError, "mmap"):
                PLEFileReader(manifest, "pread", raw_cache_bytes=64)
        for budget in (0, 4):
            uncached = PLEFileReader(manifest, "mmap", raw_cache_bytes=budget)
            try:
                self.assertEqual(uncached.read_rows([1, 1]), (raw[1:2] * 2, scale_bytes[4:8] * 2))
                self.assertFalse(uncached._raw_cache)
            finally:
                uncached.close()

    def test_raw_cache_never_stores_truncated_record(self):
        manifest, raw, scales = self._fixture("fp8_e4m3", "row")
        shard = manifest.shards[0]
        shard.path.write_bytes(shard.path.read_bytes()[:shard.scale_offset + 2])
        reader = PLEFileReader(manifest, "mmap", raw_cache_bytes=64)
        try:
            with self.assertRaisesRegex(OSError, "incomplete PLE row scale"):
                reader.read_rows([0])
            self.assertFalse(reader._raw_cache)
            self.assertEqual(reader._raw_cache_size, 0)
        finally:
            reader.close()



class TestNativePLEMarkerFormats(unittest.TestCase):
    def _write_marker(self, storage, rows, dim=3, scale=None):
        root = Path(self.directory.name) / storage
        root.mkdir()
        descriptors = []
        for index, values in enumerate(rows):
            path = root / f"shard_{index}.safetensors"
            tensors = {"data": values}
            if scale is not None:
                tensors["scale"] = scale[index]
            save_file(tensors, str(path))
            descriptors.append({
                "file": path.name,
                "rows": values.shape[0],
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "data_tensor": "data",
                **({"scale_tensor": "scale"} if scale is not None else {}),
            })
        marker = {
            "schema": 1,
            "storage": storage,
            "root": str(root),
            "num_shards": len(rows),
            "rows_per_shard": rows[0].shape[0],
            "num_embeddings": sum(item.shape[0] for item in rows),
            "embedding_dim": dim,
            "global_scale": 1.0,
            "hash": {
                "vocab_size": 17,
                "eos_id": 2,
                "ngram_size": 3,
                "heads_per_order": 2,
                "multipliers": [3, 5, 7],
                "head_sizes": [11, 13],
                "head_offsets": [0, 11],
            },
            "shards": descriptors,
        }
        (root / "native-ple.json").write_text(json.dumps(marker))
        return root

    def _lookup(self, root, expected):
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(root, num_embeddings=expected.shape[0],
                                     embedding_dim=expected.shape[-1], expected_shards=2)
            self.addCleanup(table.close)
            ids = torch.tensor([2, 0, 1, 2, 1])
            actual = table(ids)
            load_checkpoint_scale(table, 0.00019931793212890625)
            actual = actual * table.weight_scale
        torch.testing.assert_close(actual, expected.index_select(0, ids), rtol=0, atol=0)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def test_fp8_per_row_decodes_scale_and_deduplicates_rows(self):
        rows = [
            torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float8_e4m3fn),
            torch.tensor([[7., 8., 9.]], dtype=torch.float8_e4m3fn),
        ]
        scales = [torch.tensor([2., 3.]), torch.tensor([4.])]
        root = self._write_marker("fp8_e4m3_rowscale", rows, scale=scales)
        expected = torch.cat([rows[0].float() * scales[0].view(-1, 1),
                              rows[1].float() * scales[1].view(-1, 1)]).to(torch.bfloat16)
        self._lookup(root, expected)
        with patch.dict(os.environ, {"QWEN_EXO_PLE_RAW_CACHE_BYTES": "64"}):
            self._lookup(root, expected)

    def _fp8_cuda_fixture(self):
        rows = [
            torch.tensor([[0., -0., 1., -2., 448., -448., 0.001953125],
                          [2., 4., 8., 16., 32., 64., 128.]], dtype=torch.float8_e4m3fn),
            torch.tensor([[3., 6., 9., 12., 15., 18., 21.]], dtype=torch.float8_e4m3fn),
        ]
        scales = [torch.tensor([0.75, -2.]), torch.tensor([2.0**-20])]
        root = self._write_marker("fp8_e4m3_rowscale", rows, dim=7, scale=scales)
        with envs.SGLANG_QWEN4_PLE_NVME_BACKEND.override("mmap"):
            table = NVMePLEEmbedding(root, num_embeddings=3, embedding_dim=7, expected_shards=2)
        self.addCleanup(table.close)
        expected = torch.cat(rows).float().mul_(torch.cat(scales)[:, None]).to(torch.bfloat16)
        return table, expected


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp8_cuda_threshold_and_reverse_cpu_strided_finishes(self):
        table, source = self._fp8_cuda_fixture()
        device = torch.device("cuda", torch.cuda.current_device())
        for count in (1023, 1024, 1025):
            ids = (torch.arange(count, device=device) % 3).flip(0)
            expected = source.index_select(0, ids.cpu())
            actual = table(ids)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

        ids = torch.arange(1025, device=device) % 3
        first = table.start_gather(ids)
        second = table.start_gather(ids.flip(0))
        cpu_out = torch.empty((1025, 14), dtype=torch.bfloat16)[:, ::2]
        table.finish_gather(second, torch.device("cpu"), out=cpu_out)
        torch.testing.assert_close(cpu_out, source.index_select(0, ids.flip(0).cpu()), rtol=0, atol=0)
        strided = torch.empty((1025, 14), dtype=torch.bfloat16, device=device)[:, ::2]
        table.finish_gather(first, device, out=strided)
        torch.testing.assert_close(strided.cpu(), source.index_select(0, ids.cpu()), rtol=0, atol=0)
        empty = table(torch.empty((2, 0), dtype=torch.long, device=device))
        self.assertEqual(empty.shape, (2, 0, 7))
        pending = table.start_gather(ids)
        for out in (torch.empty((1025, 6), dtype=torch.bfloat16, device=device),
                    torch.empty((1025, 7), dtype=torch.float32, device=device),
                    torch.empty((1025, 7), dtype=torch.bfloat16)):
            with self.assertRaisesRegex(ValueError, "invalid native PLE output"):
                table.finish_gather(pending, device, out=out)


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp8_cuda_raw_leases_wait_across_streams_growth_and_close(self):
        table, source = self._fp8_cuda_fixture()
        device = torch.device("cuda", torch.cuda.current_device())
        first_ids = torch.arange(1024, device=device) % 3
        second_ids = (torch.arange(1025, device=device) + 1) % 3
        first_pending = table.start_gather(first_ids)
        second_pending = table.start_gather(second_ids)
        first_stream, second_stream = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(first_stream):
            torch.cuda._sleep(50_000_000)
        first = table.finish_gather(first_pending, device, stream=first_stream)
        second = table.finish_gather(second_pending, device, stream=second_stream)
        table.close()
        table.close()
        torch.testing.assert_close(first.cpu(), source.index_select(0, first_ids.cpu()), rtol=0, atol=0)
        torch.testing.assert_close(second.cpu(), source.index_select(0, second_ids.cpu()), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_changed_rows_preserve_prior_output_readers_across_streams(self):
        table, source = self._fp8_cuda_fixture()
        device = torch.device("cuda", torch.cuda.current_device())
        compute = torch.cuda.Stream(device=device)
        copies = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
        counts = (1023, 1024, 1025, 2049, 1024, 1023)
        compute.wait_stream(torch.cuda.current_stream(device))
        observations = []
        with torch.cuda.stream(compute):
            output = torch.empty((max(counts), source.shape[1]),
                                 dtype=torch.bfloat16, device=device)
            # Warm real disk/decode kernels before introducing the delayed
            # reader; JIT compilation must not hide the missing dependency.
            for count in counts:
                ids = torch.arange(count, device=device) % 3
                table.finish_gather(table.start_gather(ids), device, out=output[:count])
            compute.synchronize()
            for iteration, count in enumerate(counts * 4):
                cpu_ids = (torch.arange(count) + iteration) % 3
                pending = table.start_gather(cpu_ids.to(device))
                pending.future.result()  # Do not mask the race with disk latency.
                view = output[:count]
                sentinel = -16.0 - iteration
                view.fill_(sentinel)
                torch.cuda._sleep(50_000_000)
                previous = view.clone()  # Queued old reader, not yet executed.
                table.finish_gather(pending, device, out=view,
                                    stream=copies[iteration % len(copies)])
                compute.wait_stream(copies[iteration % len(copies)])
                current = view.clone()
                observations.append((previous, current, sentinel, cpu_ids))
        compute.synchronize()
        for previous, current, sentinel, cpu_ids in observations:
            torch.testing.assert_close(previous.cpu(),
                                       torch.full_like(previous, sentinel, device="cpu"),
                                       rtol=0, atol=0)
            torch.testing.assert_close(current.cpu().view(torch.int16),
                                       source.index_select(0, cpu_ids).view(torch.int16),
                                       rtol=0, atol=0)


    def test_bf16_uses_scalar_source_scale_and_two_byte_stride(self):
        rows = [torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.bfloat16),
                torch.tensor([[7., 8., 9.]], dtype=torch.bfloat16)]
        scales = [torch.tensor([2.]), torch.tensor([3.])]
        root = self._write_marker("bf16", rows, scale=scales)
        expected = torch.cat([rows[0].float() * 2, rows[1].float() * 3]).to(torch.bfloat16)
        self._lookup(root, expected)

    def test_f16_defaults_to_source_scale_one(self):
        rows = [torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float16),
                torch.tensor([[7., 8., 9.]], dtype=torch.float16)]
        root = self._write_marker("f16", rows)
        expected = torch.cat(rows).to(torch.bfloat16)
        self._lookup(root, expected)

    def test_marker_rejects_global_scale_round_trip(self):
        rows = [torch.ones((2, 3), dtype=torch.bfloat16), torch.ones((1, 3), dtype=torch.bfloat16)]
        root = self._write_marker("bf16", rows)
        marker_path = root / "native-ple.json"
        marker = json.loads(marker_path.read_text())
        marker["global_scale"] = 0.00019931793212890625
        marker_path.write_text(json.dumps(marker))
        with self.assertRaisesRegex(ValueError, "global_scale"):
            PLEManifest.from_snapshot(root, expected_shards=2)

class TestPLEAcceptedBoundary(unittest.TestCase):
    def test_rejected_draft_tail_does_not_enter_live_or_tracked_state(self):
        from types import SimpleNamespace
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.mem_cache.ple_state_pool import ShortConvPool, NGramPool

        conv = ShortConvPool(
            size=5, state_shape=(8, 3), layer_ids=[1], dtype=torch.bfloat16,
            device="cpu", spec_state_size=2, speculative_num_draft_tokens=4,
        )
        ngram = NGramPool(
            size=5, context_len=2, eos_token_id=248044, device="cpu",
            spec_state_size=2, speculative_num_draft_tokens=4,
        )
        for row in range(2):
            for step in range(4):
                conv.intermediate_conv_state[:, row, step].fill_(row * 10 + step)
                ngram.intermediate_context[row, step] = torch.tensor(
                    [row * 10 + step, row * 10 + step + 1]
                )
        physical_slots = torch.tensor([0, 2, 1])
        pool = SimpleNamespace(
            short_conv_pool=conv, ngram_pool=ngram,
            get_mamba_indices=lambda requests: physical_slots.index_select(0, requests),
        )
        Qwen4ExpForConditionalGeneration.update_conv_state_after_mtp_verify(
            None, pool, torch.tensor([1, 2]), torch.tensor([0, 2]),
            torch.tensor([3, 4]), torch.tensor([-1, 1]),
        )
        torch.testing.assert_close(conv.conv_state[0, 2], torch.zeros(8, 3, dtype=torch.bfloat16))
        torch.testing.assert_close(conv.conv_state[0, 1], torch.full((8, 3), 12, dtype=torch.bfloat16))
        self.assertEqual(ngram.context[2].tolist(), [0, 1])
        self.assertEqual(ngram.context[1].tolist(), [12, 13])
        self.assertEqual(ngram.context[3].tolist(), [248044, 248044])
        self.assertEqual(ngram.context[4].tolist(), [11, 12])


if __name__ == "__main__":
    unittest.main()
