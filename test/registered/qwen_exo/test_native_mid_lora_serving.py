"""CPU contract tests; actual checkpoints and GPU acceptance run separately."""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from qwen_exo_booster import native_mid_lora_serving as serving


class AdapterValidationTests(unittest.TestCase):
    def test_fast_execution_marker_preserves_original_training_identity(self):
        from copy import deepcopy
        from qwen_exo_booster.sm120_profile import SM120_PROFILE_KEY, SM120_PROFILE_MARKER
        original = {"model_type": "qwen4_exp", "text_config": {"hidden_size": 2560}}
        candidate = deepcopy(original)
        candidate[serving._FIELD] = {"adapter_sha256": "a" * 64}
        candidate[SM120_PROFILE_KEY] = dict(SM120_PROFILE_MARKER)
        candidate["text_config"][SM120_PROFILE_KEY] = dict(SM120_PROFILE_MARKER)
        untouched = deepcopy(candidate)
        self.assertEqual(serving._execution_base_config(candidate), original)
        self.assertEqual(candidate, untouched)
        candidate["text_config"]["hidden_size"] = 1280
        self.assertNotEqual(serving._execution_base_config(candidate), original)
        candidate["text_config"][SM120_PROFILE_KEY]["precision"] = "unapproved"
        with self.assertRaises(ValueError):
            serving._execution_base_config(candidate)

    def test_yarn_extension_preserves_original_adapter_identity_and_rope_geometry(self):
        from copy import deepcopy
        original = {"model_type": "qwen4_exp", "text_config": {
            "hidden_size": 2560, "max_position_embeddings": 262144,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                "partial_rotary_factor": 0.25, "mrope_interleaved": True,
                "mrope_section": [11, 11, 10]}}}
        candidate = deepcopy(original)
        candidate[serving._FIELD] = {"adapter_sha256": "a" * 64}
        candidate["text_config"]["max_position_embeddings"] = 524288
        candidate["text_config"]["rope_parameters"].update(
            rope_type="yarn", factor=2.0, original_max_position_embeddings=262144)
        untouched = deepcopy(candidate)
        self.assertEqual(serving._execution_base_config(candidate, original), original)
        self.assertEqual(candidate, untouched)
        self.assertNotEqual(serving._execution_base_config(candidate), original)
        mutations = (
            lambda t: t.update(max_position_embeddings=500000),
            lambda t: t.update(hidden_size=1280),
            lambda t: t["rope_parameters"].update(factor=True),
            lambda t: t["rope_parameters"].update(factor=1.0),
            lambda t: t["rope_parameters"].update(factor=float("inf")),
            lambda t: t["rope_parameters"].update(original_max_position_embeddings=131072),
            lambda t: t["rope_parameters"].update(rope_theta=10000),
            lambda t: t["rope_parameters"].update(mrope_section=[10, 11, 11]),
            lambda t: t["rope_parameters"].update(partial_rotary_factor=0.5),
            lambda t: t["rope_parameters"].update(attn_factor=1.1),
        )
        for mutation in mutations:
            changed = deepcopy(candidate)
            mutation(changed["text_config"])
            with self.subTest(mutation=mutation):
                self.assertNotEqual(serving._execution_base_config(changed, original), original)
        scaled_original = deepcopy(original)
        scaled_original["text_config"]["rope_parameters"]["rope_type"] = "yarn"
        self.assertNotEqual(serving._execution_base_config(candidate, scaled_original), scaled_original)

    def test_serving_ple_preserves_identity_and_reads_its_own_scalar(self):
        from copy import deepcopy
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original = {"architectures": ["Qwen4ExpForConditionalGeneration"],
                "model_type": "qwen4_exp", "text_config": {"split_ngram_parts": 1},
                "qwen_exo_native_ple": {"schema": 1, "manifest": "native-ple.json"}}
            serving_config = {key: value for key, value in original.items() if key != "qwen_exo_native_ple"}
            (root / "config.json").write_text(json.dumps(serving_config))
            table = root / "existing.safetensors"
            prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
            scale_name = prefix + ".weight_scale"

            def write_table(scale):
                header = {prefix + ".shard_0.weight": {
                    "dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]}}
                payload = b"\x38" * 4
                if scale is not None:
                    header[scale_name] = {"dtype": "BF16", "shape": [1], "data_offsets": [4, 6]}
                    payload += struct.pack("<H", struct.unpack("<I", struct.pack("<f", scale))[0] >> 16)
                encoded = json.dumps(header).encode()
                encoded += b" " * (-len(encoded) % 8)
                table.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
                return serving._digest(table.read_bytes())

            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                prefix + ".shard_0.weight": table.name, scale_name: table.name}}))
            scale = 0.00019931793212890625
            binding = {"backend": "nvidia_fp8_global_scale", "model_path": str(root),
                "file": table.name, "sha256": write_table(scale)}
            config = {serving._FIELD: {"schema": 2, "serving_ple": binding}}
            identity = {"num_embeddings": 2, "head_dim": 2, "layer_id": 1, "reader_sha256": "reader"}
            before = deepcopy(original)
            with patch.object(serving, "native_reader_sha256", return_value="reader"):
                actual = serving._validate_serving_ple(config, original, identity)
                self.assertEqual(actual["global_scale"], scale)
                self.assertEqual(actual["scale_tensor"], scale_name)
                self.assertEqual(original, before)
                binding["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "serving_ple_identity_mismatch"):
                    serving._validate_serving_ple(config, original, identity)
                for invalid in (None, 0.0, -1.0, float("nan"), float("inf")):
                    binding["sha256"] = write_table(invalid)
                    with self.subTest(scale=invalid), self.assertRaisesRegex(ValueError, "global_scale"):
                        serving._validate_serving_ple(config, original, identity)
                binding["sha256"] = write_table(scale)
                (root / "config.json").write_text(json.dumps(dict(serving_config, model_type="other")))
                with self.assertRaisesRegex(ValueError, "serving_ple_config_mismatch"):
                    serving._validate_serving_ple(config, original, identity)

    def test_serving_ple_scalar_is_installed_in_place_and_rolled_back(self):
        from sglang.srt.models.qwen4_ple_nvme import NVMePLEEmbedding, PLESourceIdentity
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = root / "table.safetensors"
            table.write_bytes(b"owned-table-path")
            embedding = object.__new__(NVMePLEEmbedding)
            torch.nn.Module.__init__(embedding)
            embedding.source_identity = PLESourceIdentity.CHECKPOINT_FP8
            embedding.manifest = SimpleNamespace(shards=[SimpleNamespace(path=table)])
            embedding.register_buffer("weight_scale", torch.ones(1, dtype=torch.bfloat16))
            model = torch.nn.Module()
            model.add_module("model", torch.nn.Module())
            model.model.add_module("ngram_embedding", embedding)
            scale = 0.00019931793212890625
            manifest = SimpleNamespace(adapter_sha256="b" * 64,
                serving_ple={"model_path": str(root), "file": table.name,
                    "sha256": "a" * 64, "scale_tensor": "model.language_model.ngram_embedding.weight_scale",
                    "global_scale": scale})
            original_buffer = embedding.weight_scale
            rollback = serving._install_serving_ple_scale(model, manifest)
            self.assertIs(embedding.weight_scale, original_buffer)
            self.assertEqual(float(embedding.weight_scale.item()), scale)
            rollback()
            self.assertEqual(float(embedding.weight_scale.item()), 1.0)
            manifest.serving_ple["global_scale"] = 1e-100
            with self.assertRaisesRegex(ValueError, "not_representable"):
                serving._install_serving_ple_scale(model, manifest)
            self.assertEqual(float(embedding.weight_scale.item()), 1.0)

    def test_serving_ple_runtime_path_cannot_be_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = SimpleNamespace(serving_ple={"model_path": str(Path(directory).resolve())})
            with patch.object(serving, "load_manifest", return_value=manifest), \
                    patch.dict(os.environ, {"SGLANG_QWEN4_PLE_NVME_PATH": ""}):
                with self.assertRaisesRegex(ValueError, "serving_ple_runtime_path_mismatch"):
                    serving.install(object(), directory, 1, 1)

    def test_unknown_manifest_schema_and_schema1_extra_backend_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for declaration in ({"schema": 3}, {"schema": 2.0}, {"schema": True},
                                {"schema": 1, "serving_ple": {}}):
                (root / "config.json").write_text(json.dumps({serving._FIELD: declaration}))
                with self.assertRaisesRegex(ValueError, "manifest_schema_invalid"):
                    serving.load_manifest(root)

    def fixture(self, root, schema, mutate=None, reduced_routed=False, last_layer=31,
                header_only=False):
        text = dict(hidden_size=2, shared_expert_intermediate_size=3,
                    num_hidden_layers=48, num_experts=512, moe_intermediate_size=640,
                    layer_types=["linear_attention" if i % 4 else "full_attention" for i in range(48)],
                    num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                    attn_output_gate=True, linear_num_key_heads=1, linear_num_value_heads=2,
                    linear_key_head_dim=2, linear_value_head_dim=2)
        if header_only:
            text.update(hidden_size=2560, shared_expert_intermediate_size=640, hc_count=4)
        rank = 8 if schema == serving._SCHEMA else 32
        config = dict(first_layer=16, last_layer=last_layer, rank=rank, alpha=16.,
                      gradient_checkpointing=True, checkpoint_group_size=1, offload_checkpoints=False)
        if schema in (serving._SCHEMA_SHARED, serving._SCHEMA_ROUTED, serving._SCHEMA_ATTENTION):
            config["target_modules"] = list(serving._PROJECTIONS)
        if schema in (serving._SCHEMA_ROUTED, serving._SCHEMA_ATTENTION):
            config.update(routed_rank=4, routed_alpha=8.)
        if schema == serving._SCHEMA_ATTENTION:
            config.update(attention_rank=16, attention_alpha=16.)
        targets = serving._adapter_targets(schema, config, text)
        if reduced_routed:
            # Exercise byte/parser contracts without allocating a 1.3GB fixture.
            targets = tuple(name for name in targets if
                            (f".layers.{last_layer}." in name or
                             (schema == serving._SCHEMA_ATTENTION and f".layers.{last_layer - 3}." in name))
                            and (".shared_expert." in name or ".experts.0." in name or ".mlp." not in name))
        attention_shapes = serving.attention_projection_shapes(config, text) if schema == serving._SCHEMA_ATTENTION else {}
        shapes = {}
        for name in targets:
            routed = ".experts." in name
            width, r = (640, 4) if routed else (text["shared_expert_intermediate_size"], rank)
            hidden = text["hidden_size"]
            inputs, outputs = (width, hidden) if name.endswith("down_proj") else (hidden, width)
            if name in attention_shapes:
                outputs, inputs = attention_shapes[name]
                r = 16
            shapes[name + ".lora_A"] = [r, inputs]
            shapes[name + ".lora_B"] = [outputs, r]
        metadata = dict(schema=schema, identity={"fixture": "identity"}, config=config,
                        targets=list(targets), shapes=shapes, adapter_dtype="torch.float32",
                        weight_reference=serving._REFERENCE)
        header, data, data_size = {}, bytearray(), 0
        for name, shape in shapes.items():
            start = data_size
            data_size += 4 * shape[0] * shape[1]
            if not header_only:
                data.extend(bytes(data_size - start))
            header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, data_size])
        if mutate:
            mutate(metadata, header, data)
        header["__metadata__"] = {"native_mid_lora": json.dumps(metadata)}
        if header_only:
            return header, data_size, metadata["identity"], text, targets
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        payload = struct.pack("<Q", len(encoded)) + encoded + data
        path = root / "adapter.safetensors"
        path.write_bytes(payload)
        return path, hashlib.sha256(payload).hexdigest(), metadata["identity"], text, targets

    def load_fixture(self, schema, mutate=None, reduced_routed=False, last_layer=31):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory), schema, mutate, reduced_routed, last_layer)
            if reduced_routed:
                with patch.object(serving, "_adapter_targets", return_value=args[-1]):
                    return serving._adapter(*args[:4])
            return serving._adapter(*args[:4])

    def test_legacy_and_full_shared_schemas(self):
        for schema, count in ((serving._SCHEMA, 32), (serving._SCHEMA_BLOCK8, 32),
                              (serving._SCHEMA_SHARED, 96)):
            with self.subTest(schema=schema):
                tensors, metadata = self.load_fixture(schema)
                self.assertEqual(len(tensors), count)
                self.assertEqual(metadata["schema"], schema)
                self.assertTrue(all(t.dtype == torch.float32 and not t.requires_grad for t in tensors.values()))

    def test_routed_schema_parser_and_exact_inventory(self):
        targets = serving._adapter_targets(serving._SCHEMA_ROUTED)
        self.assertEqual(len(targets), 24624)
        self.assertEqual(len(set(targets)), len(targets))
        self.assertEqual(sum(".shared_expert." in name for name in targets), 48)
        for layer in range(16, 32):
            self.assertEqual(sum(name.startswith(f"model.layers.{layer}.mlp.experts.") for name in targets), 1536)
        tensors, metadata = self.load_fixture(serving._SCHEMA_ROUTED, reduced_routed=True)
        self.assertEqual(len(tensors), 12)
        self.assertEqual(metadata["config"]["routed_rank"], 4)

    def test_v6_parser_attention_inventory_and_rejections(self):
        tensors, metadata = self.load_fixture(serving._SCHEMA_ATTENTION, reduced_routed=True)
        self.assertEqual(len(tensors), 42)
        self.assertEqual(metadata["config"]["attention_rank"], 16)
        self.assertIn("model.layers.31.linear_attn.in_proj_a.lora_B", tensors)
        self.assertIn("model.layers.31.linear_attn.in_proj_b.lora_B", tensors)
        for mutation in (lambda m, h, d: m["config"].update(attention_rank=8),
                         lambda m, h, d: m["config"].update(attention_rank=True),
                         lambda m, h, d: m["config"].update(attention_alpha=True),
                         lambda m, h, d: m["config"].pop("attention_alpha"),
                         lambda m, h, d: m["targets"].pop(),
                         lambda m, h, d: m["targets"].remove("model.layers.31.linear_attn.in_proj_a"),
                         lambda m, h, d: m.update(schema=serving._SCHEMA_ROUTED)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.load_fixture(serving._SCHEMA_ATTENTION, mutation, reduced_routed=True)

    def test_reject_metadata_rank_target_and_offsets(self):
        mutations = [
            lambda m, h, d: m["config"].update(rank=8),
            lambda m, h, d: m["targets"].reverse(),
            lambda m, h, d: m["config"].update(alpha=True),
            lambda m, h, d: h[next(iter(h))].update(shape=[True, 3]),
            lambda m, h, d: h[next(iter(h))].update(data_offsets=[0, 4]),
            lambda m, h, d: h[next(iter(h))].update(dtype="BF16"),
            lambda m, h, d: d.extend(b"\0\0\0\0"),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.load_fixture(serving._SCHEMA_SHARED, mutation)

    def test_reject_routed_config_and_nonfinite(self):
        for mutation in (lambda m, h, d: m["config"].update(routed_rank=True),
                         lambda m, h, d: m["config"].update(routed_alpha=4.),
                         lambda m, h, d: d.__setitem__(slice(0, 4), struct.pack("<f", float("nan")))):
            with self.assertRaises(ValueError):
                self.load_fixture(serving._SCHEMA_ROUTED, mutation, reduced_routed=True)

    def test_hash_header_bound_and_owned_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory), serving._SCHEMA)
            with self.assertRaisesRegex(ValueError, "sha256_mismatch"):
                serving._adapter(args[0], "0" * 64, *args[2:4])
            with patch.object(serving, "_MAX_HEADER_BYTES", 8), self.assertRaisesRegex(ValueError, "header_invalid"):
                serving._adapter(*args[:4])
            with patch.object(serving, "_MAX_ADAPTER_BYTES", 8), self.assertRaisesRegex(ValueError, "file_size_invalid"):
                serving._adapter(*args[:4])
            tensors, _ = serving._adapter(*args[:4])
            args[0].write_bytes(b"changed after validation")
            self.assertTrue(all(bool((tensor == 0).all()) for tensor in tensors.values()))

    def test_header_above_one_megabyte_is_accepted_within_bound(self):
        def enlarge(metadata, _header, _data):
            metadata["identity"]["padding"] = "x" * (1024 * 1024)
        tensors, _ = self.load_fixture(serving._SCHEMA_BLOCK8, enlarge)
        self.assertEqual(len(tensors), 32)

    def test_expanded_v6_complete_header_inventory_and_bounds(self):
        for last in (31, 35, 39, 43, 47):
            with self.subTest(last_layer=last):
                header, size, identity, text, targets = self.fixture(
                    Path("."), serving._SCHEMA_ATTENTION, last_layer=last, header_only=True)
                metadata, shapes, ranges = serving._adapter_header(header, identity, text, size)
                count = last - 15
                self.assertEqual(len(targets), count * 1539 + count // 4 * 19)
                self.assertEqual(len(shapes), 2 * len(targets))
                self.assertEqual(len(ranges), len(shapes))
                self.assertEqual(metadata["config"]["last_layer"], last)
                self.assertIn(f"model.layers.{last}.mlp.experts.511.down_proj.lora_B", shapes)
                encoded_size = len(json.dumps(header, separators=(",", ":")).encode())
                self.assertLess(encoded_size + 7, serving._MAX_HEADER_BYTES)
                self.assertLess(size + encoded_size + 15, serving._MAX_ADAPTER_BYTES)
                if last == 47:
                    self.assertEqual(len(shapes), 98800)
                    self.assertGreater(size, 1536 * 1024 * 1024)

    def test_expanded_header_rejects_missing_late_expert_and_bad_offset(self):
        late = "model.layers.47.mlp.experts.511.down_proj"
        def remove_target(metadata, header, _data):
            metadata["targets"].remove(late)
            for suffix in ("A", "B"):
                key = late + ".lora_" + suffix
                metadata["shapes"].pop(key)
                header.pop(key)
        mutations = (
            remove_target,
            lambda m, h, d: h.pop(late + ".lora_B"),
            lambda m, h, d: h[late + ".lora_B"].update(data_offsets=[0, 4]),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                header, size, identity, text, _ = self.fixture(Path("."), serving._SCHEMA_ATTENTION,
                    mutate=mutation, last_layer=47, header_only=True)
                with self.assertRaises(ValueError):
                    serving._adapter_header(header, identity, text, size)

    def test_expanded_range_is_closed_and_legacy_remains_fixed(self):
        for schema in (serving._SCHEMA, serving._SCHEMA_BLOCK8, serving._SCHEMA_SHARED,
                       serving._SCHEMA_ROUTED, serving._SCHEMA_ATTENTION):
            ends = (30, 32, 46, 48, True, 47.0) if schema == serving._SCHEMA_ATTENTION else (35, 47)
            for last in ends:
                with self.subTest(schema=schema, last_layer=last), self.assertRaisesRegex(
                        ValueError, "unsupported_adapter_config: last_layer"):
                    serving._adapter_targets(schema, {"first_layer": 16, "last_layer": last}, {})
        for first in (0, 15, 17, True, 16.0):
            with self.subTest(first_layer=first), self.assertRaisesRegex(
                    ValueError, "unsupported_adapter_config: first_layer"):
                serving._adapter_targets(serving._SCHEMA_ATTENTION,
                    {"first_layer": first, "last_layer": 47}, {})

    def test_expanded_late_tensor_finiteness_and_header_bound(self):
        late = "model.layers.47.mlp.experts.0.down_proj.lora_B"
        for value in (float("nan"), float("inf"), -float("inf")):
            def corrupt(_metadata, header, data):
                offset = header[late]["data_offsets"][0]
                struct.pack_into("<f", data, offset, value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "tensor_invalid"):
                self.load_fixture(serving._SCHEMA_ATTENTION, corrupt, reduced_routed=True, last_layer=47)
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory), serving._SCHEMA_ATTENTION,
                                reduced_routed=True, last_layer=47)
            with patch.object(serving, "_MAX_HEADER_BYTES", 8), self.assertRaisesRegex(
                    ValueError, "header_invalid"):
                serving._adapter(*args[:4])
            with patch.object(Path, "open") as opened:
                opened.return_value.__enter__.return_value.seek.return_value = serving._MAX_ADAPTER_BYTES + 1
                with self.assertRaisesRegex(ValueError, "file_size_invalid"):
                    serving._adapter(*args[:4])
                opened.return_value.__enter__.return_value.readinto.assert_not_called()

    def test_load_manifest_propagates_validated_expanded_range(self):
        header, size, _, text, targets = self.fixture(Path("."), serving._SCHEMA_ATTENTION,
                                                     last_layer=47, header_only=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base, candidate = root / "base", root / "candidate"
            base.mkdir()
            candidate.mkdir()
            original = dict(architectures=["Qwen4ExpForConditionalGeneration"],
                            model_type="qwen4_exp", text_config=text)
            base_bytes = json.dumps(original).encode()
            (base / "config.json").write_bytes(base_bytes)
            (base / "weights.safetensors").write_bytes(b"fixture-original-shard")
            os.link(base / "weights.safetensors", candidate / "weights.safetensors")
            index_bytes = json.dumps({"weight_map": {
                "model.language_model." + target[len("model."):] + ".weight": "weights.safetensors"
                for target in targets}}).encode()
            for profile in (base, candidate):
                (profile / "model.safetensors.index.json").write_bytes(index_bytes)
            config_hash, index_hash = serving._digest(base_bytes), serving._digest(index_bytes)
            identity = dict(model_config_sha256=config_hash, index_sha256=index_hash)
            metadata = json.loads(header["__metadata__"]["native_mid_lora"])
            metadata["identity"] = identity
            header["__metadata__"]["native_mid_lora"] = json.dumps(metadata)
            validated, _, _ = serving._adapter_header(header, identity, text, size)
            adapter = root / "adapter.safetensors"
            adapter.write_bytes(b"fixture-adapter")
            config = dict(original)
            config[serving._FIELD] = dict(schema=1, name="expanded-fresh-profile",
                adapter_path=str(adapter), adapter_sha256=serving._digest(adapter.read_bytes()),
                base_profile=str(base), base_config_sha256=config_hash,
                base_index_sha256=index_hash, base_identity=identity)
            (candidate / "config.json").write_text(json.dumps(config), encoding="utf-8")
            def profile_identity(profile):
                result = dict(identity, model_config_sha256=serving._digest((profile / "config.json").read_bytes()))
                return SimpleNamespace(to_dict=lambda: dict(result), fingerprint=lambda: "fixture-fingerprint")
            # Isolate profile provenance/range propagation from bulk payload allocation;
            # the complete real-size canonical header above is validated without mocks.
            with patch.object(serving, "_external_ple_manifest"), \
                    patch.object(serving.NativePLEIdentity, "from_profile", side_effect=profile_identity), \
                    patch.object(serving, "_adapter", return_value=({}, validated)) as parsed:
                manifest = serving.load_manifest(candidate)
            parsed.assert_called_once_with(adapter, config[serving._FIELD]["adapter_sha256"], identity, text)
            self.assertEqual((manifest.first_layer, manifest.last_layer), (16, 47))
            self.assertEqual(manifest.targets, targets)
            self.assertEqual(manifest.report()["routed_layer_count"], 32)
            self.assertEqual(manifest.profile, candidate)


class SharedHookTests(unittest.TestCase):
    def test_merged_gate_up_before_nonlinearity_ordered_block8(self):
        torch.manual_seed(73)
        module = torch.nn.Module()
        inputs = torch.randn(2, 2560, dtype=torch.bfloat16)
        base = torch.randn(2, 1280, dtype=torch.bfloat16)
        expected = []
        for suffix, projection in (("_gate", "gate_proj"), ("_up", "up_proj")):
            a, b = torch.randn(32, 2560) * .03, torch.randn(640, 32) * .03
            blocks = b.reshape(640, 4, 8).permute(1, 0, 2).contiguous()
            for key, value in ((serving._BUFFER_A, a), (serving._BUFFER_B, b), (serving._BUFFER_B_BLOCKS, blocks)):
                module.register_buffer(key + suffix, value)
            delta = F.linear(F.linear(inputs.float(), a[:8]), blocks[0])
            for block in range(1, 4):
                delta = delta + F.linear(F.linear(inputs.float(), a[block * 8:(block + 1) * 8]), blocks[block])
            expected.append(delta.bfloat16() * .5)
        hook = serving._gate_up_hook(.5, "layer16.gate_up_proj", "trial", "a" * 64)
        with self.assertLogs(serving._LOGGER, level="INFO") as logs:
            output, bias = hook(module, (inputs,), {}, (base, None))
            hook(module, (inputs,), {}, (base, None))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("a" * 64, logs.output[0])
        gate, up = base.chunk(2, -1)
        wanted = torch.cat((gate + expected[0], up + expected[1]), -1)
        self.assertTrue(torch.equal(output, wanted))
        self.assertTrue(torch.equal(F.silu(output[..., :640]) * output[..., 640:],
                                    F.silu(gate + expected[0]) * (up + expected[1])))
        self.assertIsNone(bias)

    def test_down_legacy_and_block32_preserve_cast_before_scale(self):
        for rank in (8, 32):
            module = torch.nn.Module()
            a, b = torch.randn(rank, 7), torch.randn(5, rank)
            module.register_buffer(serving._BUFFER_A, a)
            module.register_buffer(serving._BUFFER_B, b)
            blocks = b.reshape(5, 4, 8).permute(1, 0, 2).contiguous() if rank == 32 else None
            if blocks is not None:
                module.register_buffer(serving._BUFFER_B_BLOCKS, blocks)
            inputs, base = torch.randn(3, 7).bfloat16(), torch.randn(3, 5).bfloat16()
            delta = serving._block_delta(inputs.float(), a, b, blocks)
            output, _ = serving._residual_hook(16. / rank, "down", "trial", "b" * 64)(module, (), {"input_": inputs}, (base, None))
            self.assertTrue(torch.equal(output, base + delta.bfloat16() * (16. / rank)))


class InstallationTests(unittest.TestCase):
    def model_and_manifest(self, last_layer=31):
        def projection(merged):
            cls = type("MergedColumnParallelLinear" if merged else "RowParallelLinear", (torch.nn.Module,),
                       {"__module__": "sglang.srt.layers.linear"})
            obj = cls()
            obj.tp_size, obj.tp_rank = 1, 0
            obj.input_size, obj.output_size = (2560, 1280) if merged else (640, 2560)
            obj.input_size_per_partition = obj.input_size
            obj.output_sizes = obj.output_partition_sizes = [640, 640] if merged else [2560]
            obj.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16).expand(obj.output_size, obj.input_size))
            return obj
        config = dict(hidden_size=2560, shared_expert_intermediate_size=640, num_hidden_layers=48,
                      hc_count=4, num_experts=512, moe_intermediate_size=640)
        schema = serving._SCHEMA_ROUTED if last_layer == 31 else serving._SCHEMA_ATTENTION
        adapter_config = dict(first_layer=16, last_layer=last_layer, attention_rank=16)
        if schema == serving._SCHEMA_ATTENTION:
            config.update(layer_types=["linear_attention" if i % 4 else "full_attention" for i in range(48)],
                          num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                          attn_output_gate=True, linear_num_key_heads=1, linear_num_value_heads=2,
                          linear_key_head_dim=2, linear_value_head_dim=2)
        layers = []
        tensors = {}
        for i in range(48):
            shared = SimpleNamespace(down_proj=projection(False), gate_up_proj=projection(True))
            experts = torch.nn.Module()
            experts.quant_method = SimpleNamespace(apply=lambda: None)
            layers.append(SimpleNamespace(mlp=SimpleNamespace(shared_expert=shared, experts=experts, tp_size=1)))
            if 16 <= i <= last_layer:
                for name in serving._PROJECTIONS:
                    inputs, outputs = (640, 2560) if name == "down_proj" else (2560, 640)
                    for kind, shape in (("A", (32, inputs)), ("B", (outputs, 32))):
                        tensors[f"model.layers.{i}.mlp.shared_expert.{name}.lora_{kind}"] = torch.zeros(shape)
                    for expert in range(512):
                        tensors[f"model.layers.{i}.mlp.experts.{expert}.{name}.lora_A"] = torch.zeros(1).expand(4, inputs)
                        tensors[f"model.layers.{i}.mlp.experts.{expert}.{name}.lora_B"] = torch.zeros(1).expand(outputs, 4)
        if schema == serving._SCHEMA_ATTENTION:
            for target, (outputs, inputs) in serving.attention_projection_shapes(adapter_config, config).items():
                tensors[target + ".lora_A"] = torch.zeros(1).expand(16, inputs)
                tensors[target + ".lora_B"] = torch.zeros(1).expand(outputs, 16)
        cls = type("Qwen4ExpForConditionalGeneration", (torch.nn.Module,), {"__module__": "sglang.srt.models.qwen4_exp"})
        model = cls()
        model.model = SimpleNamespace(layers=layers, start_layer=0, end_layer=48)
        model.config = SimpleNamespace(**config)
        manifest = serving.NativeMidLoraManifest("fixture", Path("adapter"), "c" * 64, Path("profile"),
            "d" * 64, Path("base"), "e" * 64, "f" * 64, "identity",
            serving._adapter_targets(schema, adapter_config, config),
            32, 16., schema, 4, 8., json.dumps({"text_config": config}), tensors,
            attention_rank=16 if schema == serving._SCHEMA_ATTENTION else 0, last_layer=last_layer)
        return model, manifest

    def test_routed_install_rolls_back_on_late_shared_hook_failure(self):
        model, manifest = self.model_and_manifest()
        original = [model.model.layers[i].mlp.experts.quant_method.apply for i in range(16, 32)]
        calls, undone = [], []
        def install_routed(layer, tensors, *, rank, alpha, layer_id, on_first_apply):
            self.assertEqual((rank, alpha, len(tensors)), (4, 8., 512))
            self.assertEqual(set(tensors[0]), {"gate_a", "gate_b", "up_a", "up_b", "down_a", "down_b"})
            old = layer.quant_method.apply
            layer.quant_method.apply = lambda: "adapted"
            calls.append(layer_id)
            def undo():
                layer.quant_method.apply = old
                undone.append(layer_id)
            return undo
        fake = SimpleNamespace(install_routed_lora=install_routed)
        failing = model.model.layers[17].mlp.shared_expert.gate_up_proj
        with patch.object(serving, "load_manifest", return_value=manifest), patch.dict(sys.modules,
                {"qwen_exo_booster.native_routed_lora_serving": fake}), patch.object(failing,
                "register_forward_hook", side_effect=RuntimeError("injected attachment failure")):
            with self.assertRaisesRegex(RuntimeError, "injected attachment failure"):
                serving.install(model, ".", 1, 1)
        self.assertEqual(calls, list(range(16, 32)))
        self.assertEqual(undone, list(reversed(calls)))
        self.assertFalse(hasattr(model, serving._MARKER))
        for index, layer in enumerate(model.model.layers[16:32]):
            self.assertIs(layer.mlp.experts.quant_method.apply, original[index])
            for projection in (layer.mlp.shared_expert.down_proj, layer.mlp.shared_expert.gate_up_proj):
                self.assertFalse(projection._forward_hooks)
                self.assertEqual(set(projection._buffers), {"weight"})
                self.assertFalse(hasattr(projection, serving._MARKER))

    def test_success_installs_every_target_once_without_base_replacement(self):
        model, manifest = self.model_and_manifest()
        weights = {id(projection): projection.weight for layer in model.model.layers[16:32]
                   for projection in (layer.mlp.shared_expert.down_proj, layer.mlp.shared_expert.gate_up_proj)}
        calls = []
        def routed(layer, tensors, **kwargs):
            calls.append(kwargs["layer_id"])
            self.assertEqual(len(tensors), 512)
            return lambda: None
        with patch.object(serving, "load_manifest", return_value=manifest), patch.dict(sys.modules,
                {"qwen_exo_booster.native_routed_lora_serving": SimpleNamespace(install_routed_lora=routed)}):
            report = serving.install(model, ".", 1, 1)
            with self.assertRaisesRegex(RuntimeError, "already_installed"):
                serving.install(model, ".", 1, 1)
        self.assertEqual(calls, list(range(16, 32)))
        self.assertEqual(report["shared_target_count"], 48)
        self.assertEqual(report["routed_target_count"], 24576)
        for layer in model.model.layers[16:32]:
            for projection in (layer.mlp.shared_expert.down_proj, layer.mlp.shared_expert.gate_up_proj):
                self.assertIs(projection.weight, weights[id(projection)])
                self.assertEqual(len(projection._forward_hooks), 1)
                self.assertEqual(getattr(projection, serving._MARKER)["adapter_sha256"], "c" * 64)

    def test_manifest_counts_and_draft_rejection(self):
        model, manifest = self.model_and_manifest()
        report = manifest.report()
        self.assertEqual(report["tensor_count"], 49248)
        self.assertEqual(report["shared_tensor_count"], 96)
        self.assertEqual(report["routed_tensor_count"], 49152)
        model.is_nextn = True
        with patch.object(serving, "load_manifest", return_value=manifest):
            with self.assertRaisesRegex(ValueError, "not_draft"):
                serving.install(model, ".", 1, 1)

    def test_expanded_install_packs_late_shared_and_routes_every_expert(self):
        model, manifest = self.model_and_manifest(last_layer=47)
        late_prefix = "model.layers.47.mlp.shared_expert."
        for name in serving._PROJECTIONS:
            b = manifest._tensors[late_prefix + name + ".lora_B"]
            b.copy_(torch.arange(b.numel(), dtype=torch.float32).reshape_as(b))
        calls, attention = [], []
        def routed(layer, tensors, **kwargs):
            layer_id = kwargs["layer_id"]
            calls.append(layer_id)
            self.assertEqual(set(tensors), set(range(512)))
            for expert in (0, 511):
                for projection in serving._PROJECTIONS:
                    key = projection.removesuffix("_proj") + "_b"
                    self.assertIs(tensors[expert][key], manifest._tensors[
                        f"model.layers.{layer_id}.mlp.experts.{expert}.{projection}.lora_B"])
            return lambda: None
        def install_attention(layers, text, supplied):
            attention.append(supplied)
            self.assertIs(layers, model.model.layers)
            self.assertIn("model.layers.47.linear_attn.out_proj.lora_B", supplied._tensors)
            return lambda: None
        with patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": "1"}), \
                patch.object(serving, "load_manifest", return_value=manifest), patch.dict(sys.modules, {
                    "qwen_exo_booster.native_routed_lora_serving": SimpleNamespace(install_routed_lora=routed),
                    "qwen_exo_booster.native_attention_lora_serving": SimpleNamespace(install_attention_lora=install_attention)}):
            report = serving.install(model, ".", 1, 1)
        self.assertEqual(calls, list(range(16, 48)))
        self.assertEqual(attention, [manifest])
        self.assertEqual((report["first_layer"], report["last_layer"], report["routed_layer_count"]), (16, 47, 32))
        self.assertEqual(report["tensor_count"], 98800)
        self.assertEqual(report["shared_tensor_count"], 192)
        self.assertEqual(report["routed_tensor_count"], 98304)
        self.assertEqual(report["attention_tensor_count"], 304)
        shared = model.model.layers[47].mlp.shared_expert
        for projection, suffix, target in ((shared.down_proj, "", "down_proj"),
                (shared.gate_up_proj, "_gate", "gate_proj"), (shared.gate_up_proj, "_up", "up_proj")):
            self.assertEqual(len(projection._forward_hooks), 1)
            original = manifest._tensors[late_prefix + target + ".lora_B"]
            actual = getattr(projection, serving._BUFFER_B + suffix)
            self.assertTrue(torch.equal(actual, original))
            self.assertNotEqual(actual.data_ptr(), original.data_ptr())
            blocks = getattr(projection, serving._BUFFER_B_BLOCKS + suffix)
            self.assertTrue(blocks.is_contiguous())
            for block in range(4):
                self.assertTrue(torch.equal(blocks[block], original[:, block * 8:(block + 1) * 8]))
        self.assertFalse(model.model.layers[15].mlp.shared_expert.down_proj._forward_hooks)

    def test_expanded_late_geometry_failure_attaches_nothing(self):
        model, manifest = self.model_and_manifest(last_layer=47)
        model.model.layers[47].mlp.shared_expert.down_proj.tp_size = 2
        with patch.object(serving, "load_manifest", return_value=manifest):
            with self.assertRaisesRegex(ValueError, "projection_geometry_invalid"):
                serving.install(model, ".", 1, 1)
        for layer in model.model.layers:
            self.assertFalse(layer.mlp.shared_expert.down_proj._forward_hooks)
            self.assertFalse(layer.mlp.shared_expert.gate_up_proj._forward_hooks)
        self.assertFalse(hasattr(model, serving._MARKER))


class InferenceMultiplierTests(unittest.TestCase):
    def fixture(self):
        targets = {
            "model.layers.16.mlp.shared_expert.down_proj": 32,
            "model.layers.16.mlp.experts.0.gate_proj": 4,
            "model.layers.19.self_attn.q_proj": 16,
            "model.layers.16.linear_attn.in_proj_qkv": 16,
        }
        tensors = {}
        for target, rank in targets.items():
            tensors[target + ".lora_A"] = torch.arange(rank * 8, dtype=torch.float32).reshape(rank, 8) / 64
            tensors[target + ".lora_B"] = torch.arange(5 * rank, dtype=torch.float32).reshape(5, rank) / 32
        return serving.NativeMidLoraManifest(
            "fixture", Path("adapter"), "c" * 64, Path("profile"), "d" * 64,
            Path("base"), "e" * 64, "f" * 64, "identity", tuple(targets),
            32, 16., serving._SCHEMA_ATTENTION, 4, 8., "{}",
            serving.MappingProxyType(tensors), 16, 16.)

    def test_uniform_strength_changes_all_families_without_mutating_source(self):
        original = self.fixture()
        before = {name: tensor.clone() for name, tensor in original._tensors.items()}
        with patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": "1.25"}):
            effective = serving._inference_manifest(original)
        inputs = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 32
        for target in original.targets:
            a, b = original._tensors[target + ".lora_A"], original._tensors[target + ".lora_B"]
            aa, bb = effective._tensors[target + ".lora_A"], effective._tensors[target + ".lora_B"]
            self.assertIs(aa, a)
            self.assertNotEqual(bb.data_ptr(), b.data_ptr())
            torch.testing.assert_close(F.linear(F.linear(inputs, aa), bb),
                                       F.linear(F.linear(inputs, a), b) * 1.25)
        for name, tensor in original._tensors.items():
            self.assertTrue(torch.equal(tensor, before[name]))
        self.assertEqual(effective.adapter_sha256, original.adapter_sha256)
        self.assertEqual(effective.report()["inference_multiplier"], 1.25)
        with patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": "1.25"}):
            with self.assertRaisesRegex(ValueError, "already_applied"):
                serving._inference_manifest(effective)

    def test_identity_multiplier_preserves_original_buffers(self):
        original = self.fixture()
        with patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": "1"}):
            self.assertIs(serving._inference_manifest(original), original)

    def test_invalid_strength_and_overflow_fail_without_source_mutation(self):
        original = self.fixture()
        for value in ("", "bad", "nan", "inf", "-inf", "0", "-1", "2.01"):
            with self.subTest(value=value), patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": value}):
                with self.assertRaisesRegex(ValueError, "multiplier_invalid"):
                    serving._inference_manifest(original)
        tensor = original._tensors[original.targets[0] + ".lora_B"]
        tensor.fill_(torch.finfo(torch.float32).max)
        with patch.dict("os.environ", {"QWEN_EXO_NATIVE_LORA_MULTIPLIER": "2"}):
            with self.assertRaisesRegex(ValueError, "scaled_tensor_nonfinite"):
                serving._inference_manifest(original)
        self.assertTrue(torch.isfinite(tensor).all())


if __name__ == "__main__":
    unittest.main()
