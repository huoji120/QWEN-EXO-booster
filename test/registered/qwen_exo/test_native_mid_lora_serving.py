"""CPU contract tests; actual checkpoints and GPU acceptance run separately."""
import hashlib
import json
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

    def fixture(self, root, schema, mutate=None, reduced_routed=False):
        text = dict(hidden_size=2, shared_expert_intermediate_size=3,
                    num_hidden_layers=48, num_experts=512, moe_intermediate_size=640,
                    layer_types=["linear_attention" if i % 4 else "full_attention" for i in range(48)],
                    num_attention_heads=2, num_key_value_heads=1, head_dim=2,
                    attn_output_gate=True, linear_num_key_heads=1, linear_num_value_heads=2,
                    linear_key_head_dim=2, linear_value_head_dim=2)
        rank = 8 if schema == serving._SCHEMA else 32
        config = dict(first_layer=16, last_layer=31, rank=rank, alpha=16.,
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
                            (".layers.16." in name or (schema == serving._SCHEMA_ATTENTION and ".layers.17." in name))
                            and (".shared_expert." in name or ".experts.0." in name or ".mlp." not in name))
        attention_shapes = serving.attention_projection_shapes(config, text) if schema == serving._SCHEMA_ATTENTION else {}
        shapes = {}
        for name in targets:
            routed = ".experts." in name
            width, r = (640, 4) if routed else (3, rank)
            inputs, outputs = (width, 2) if name.endswith("down_proj") else (2, width)
            if name in attention_shapes:
                outputs, inputs = attention_shapes[name]
                r = 16
            shapes[name + ".lora_A"] = [r, inputs]
            shapes[name + ".lora_B"] = [outputs, r]
        metadata = dict(schema=schema, identity={"fixture": "identity"}, config=config,
                        targets=list(targets), shapes=shapes, adapter_dtype="torch.float32",
                        weight_reference=serving._REFERENCE)
        header, data = {}, bytearray()
        for name, shape in shapes.items():
            start = len(data)
            data.extend(bytes(4 * shape[0] * shape[1]))
            header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])
        if mutate:
            mutate(metadata, header, data)
        header["__metadata__"] = {"native_mid_lora": json.dumps(metadata)}
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        payload = struct.pack("<Q", len(encoded)) + encoded + data
        path = root / "adapter.safetensors"
        path.write_bytes(payload)
        return path, hashlib.sha256(payload).hexdigest(), metadata["identity"], text, targets

    def load_fixture(self, schema, mutate=None, reduced_routed=False):
        with tempfile.TemporaryDirectory() as directory:
            args = self.fixture(Path(directory), schema, mutate, reduced_routed)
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
        self.assertIn("model.layers.17.linear_attn.in_proj_a.lora_B", tensors)
        self.assertIn("model.layers.17.linear_attn.in_proj_b.lora_B", tensors)
        for mutation in (lambda m, h, d: m["config"].update(attention_rank=8),
                         lambda m, h, d: m["config"].update(attention_rank=True),
                         lambda m, h, d: m["config"].update(attention_alpha=True),
                         lambda m, h, d: m["config"].pop("attention_alpha"),
                         lambda m, h, d: m["targets"].pop(),
                         lambda m, h, d: m["targets"].remove("model.layers.17.linear_attn.in_proj_a"),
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
    def model_and_manifest(self):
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
        layers = []
        tensors = {}
        for i in range(48):
            shared = SimpleNamespace(down_proj=projection(False), gate_up_proj=projection(True))
            experts = torch.nn.Module()
            experts.quant_method = SimpleNamespace(apply=lambda: None)
            layers.append(SimpleNamespace(mlp=SimpleNamespace(shared_expert=shared, experts=experts, tp_size=1)))
            if 16 <= i <= 31:
                for name in serving._PROJECTIONS:
                    inputs, outputs = (640, 2560) if name == "down_proj" else (2560, 640)
                    for kind, shape in (("A", (32, inputs)), ("B", (outputs, 32))):
                        tensors[f"model.layers.{i}.mlp.shared_expert.{name}.lora_{kind}"] = torch.zeros(shape)
                    for expert in range(512):
                        tensors[f"model.layers.{i}.mlp.experts.{expert}.{name}.lora_A"] = torch.zeros(1).expand(4, inputs)
                        tensors[f"model.layers.{i}.mlp.experts.{expert}.{name}.lora_B"] = torch.zeros(1).expand(outputs, 4)
        cls = type("Qwen4ExpForConditionalGeneration", (torch.nn.Module,), {"__module__": "sglang.srt.models.qwen4_exp"})
        model = cls()
        model.model = SimpleNamespace(layers=layers, start_layer=0, end_layer=48)
        model.config = SimpleNamespace(**config)
        manifest = serving.NativeMidLoraManifest("fixture", Path("adapter"), "c" * 64, Path("profile"),
            "d" * 64, Path("base"), "e" * 64, "f" * 64, "identity", serving._adapter_targets(serving._SCHEMA_ROUTED),
            32, 16., serving._SCHEMA_ROUTED, 4, 8., json.dumps({"text_config": config}), tensors)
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


if __name__ == "__main__":
    unittest.main()
