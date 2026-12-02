"""Numerical CPU projection and real GDN-dispatch contracts; no GPU import.

GPU gate (separate, never implied by these tests): actual v6 checkpoint hash/load;
all target eager observations; BF16 and SM120 INT8 prefill/decode M=1,8,9,1025;
zero-B exact v5 parity; nonzero each-family residual vs training ordered-block8;
CUDA graph replay twice plus EAGLE accepted-token target parity. Check isolated
TP1/PP1 with the training base/config; do not deploy from CPU-only evidence.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

from qwen_exo_booster import native_attention_lora_serving as serving
from qwen_exo_booster.native_attention_lora_geometry import attention_projection_shapes


def projection(kind, inputs, outputs, splits=None):
    def forward(self, input_):
        return F.linear(input_, self.weight), None
    cls = type(kind, (nn.Module,), {"__module__": "sglang.srt.layers.linear", "forward": forward})
    module = cls()
    module.tp_size, module.tp_rank = 1, 0
    module.input_size = module.input_size_per_partition = inputs
    module.output_size = outputs
    module.output_sizes = module.output_partition_sizes = splits
    module.bias = None
    quant_cls = type("UnquantizedLinearMethod", (), {"__module__": "sglang.srt.layers.quantization.unquant"})
    module.quant_method = quant_cls()
    module.register_buffer("weight", torch.randn(outputs, inputs).bfloat16() * .1)
    return module


def fixture(zero_b=False, *, last_layer=31, full_attention_offset=0):
    text = dict(hidden_size=6, num_hidden_layers=48, num_attention_heads=2,
                num_key_value_heads=1, head_dim=2, attn_output_gate=True,
                linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=2, linear_value_head_dim=2,
                layer_types=["qwen_sparse_attention" if i % 4 == full_attention_offset else "linear_attention" for i in range(48)])
    config = dict(first_layer=16, last_layer=last_layer, attention_rank=16, attention_alpha=16.)
    shapes = attention_projection_shapes(config, text)
    tensors = {}
    for target, (outputs, inputs) in shapes.items():
        tensors[target + ".lora_A"] = torch.randn(16, inputs) * .1
        tensors[target + ".lora_B"] = torch.zeros(outputs, 16) if zero_b else torch.randn(outputs, 16) * .1
    layers = [None] * 48
    for i in range(16, last_layer + 1):
        full = text["layer_types"][i] == "qwen_sparse_attention"
        cls = type("Qwen4ExpAttentionDecoderLayer" if full else "Qwen4ExpLinearDecoderLayer", (nn.Module,),
                   {"__module__": "sglang.srt.models.qwen4_exp"})
        layer = cls()
        layer.attn_tp_size = 1
        if full:
            layer.q_size, layer.kv_size, layer.attn_output_gate = 4, 2, True
            layer.qkv_proj = projection("QKVParallelLinear", 6, 12)
            layer.o_proj = projection("RowParallelLinear", 4, 6)
        else:
            cls = type("Qwen3_5GatedDeltaNet", (nn.Module,), {"__module__": "sglang.srt.models.qwen3_5"})
            gdn = cls()
            gdn._qwen_exo_native_attention_input_contract = 1
            gdn.attn_tp_size, gdn.attn_tp_rank = 1, 0
            gdn.key_dim, gdn.value_dim, gdn.num_v_heads = 2, 4, 2
            gdn.num_k_heads, gdn.head_k_dim, gdn.head_v_dim = 1, 2, 2
            gdn.in_proj_qkvz = projection("MergedColumnParallelLinear", 6, 12, [2, 2, 4, 4])
            gdn.in_proj_ba = projection("MergedColumnParallelLinear", 6, 4, [2, 2])
            gdn.out_proj = projection("RowParallelLinear", 4, 6)
            layer.linear_attn = gdn
        layers[i] = layer
    manifest = SimpleNamespace(attention_rank=16, attention_alpha=16., name="fixture",
                               adapter_sha256="d" * 64, targets=tuple(shapes), _tensors=tensors,
                               first_layer=16, last_layer=last_layer)
    return layers, text, manifest


def reference(hidden, base, tensors, name):
    a, b = tensors[name + ".lora_A"], tensors[name + ".lora_B"]
    delta = F.linear(F.linear(hidden.float(), a[:8]), b[:, :8].contiguous())
    delta = delta + F.linear(F.linear(hidden.float(), a[8:]), b[:, 8:].contiguous())
    return base + delta.bfloat16()


def real_gdn_method(name, namespace):
    # Exercise repository code, not a separately rewritten copy of the branches.
    path = Path(__file__).resolve().parents[3] / "python/sglang/srt/models/qwen3_5.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen3_5GatedDeltaNet")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


class AttentionServingTests(unittest.TestCase):
    def _assert_projection_reference(self, last_layer, full_attention_offset):
        torch.manual_seed(41)
        layers, text, manifest = fixture(last_layer=last_layer, full_attention_offset=full_attention_offset)
        for layer in layers[16:last_layer + 1]:
            if hasattr(layer, "linear_attn"):
                del layer.attn_tp_size
        undo = serving.install_attention_lora(layers, text, manifest)
        hidden = torch.randn(3, 6).bfloat16()
        for i in range(manifest.first_layer, manifest.last_layer + 1):
            layer = layers[i]
            if text["layer_types"][i] == "qwen_sparse_attention":
                base = F.linear(hidden, layer.qkv_proj.weight)
                parts = base.split([8, 2, 2], -1)
                wanted = torch.cat([reference(hidden, part, manifest._tensors,
                    f"model.layers.{i}.self_attn.{name}_proj") for part, name in zip(parts, ("q", "k", "v"))], -1)
                self.assertTrue(torch.equal(layer.qkv_proj(hidden)[0], wanted))
                module, name = layer.o_proj, f"model.layers.{i}.self_attn.o_proj"
            else:
                gdn = layer.linear_attn
                qkvz = F.linear(hidden, gdn.in_proj_qkvz.weight)
                ba = F.linear(hidden, gdn.in_proj_ba.weight)
                actual_qkvz, actual_ba = getattr(gdn, serving._INPUT)(hidden, qkvz, ba)
                for actual, base, widths, names in (
                        (actual_qkvz, qkvz, [8, 4], ("in_proj_qkv", "in_proj_z")),
                        (actual_ba, ba, [2, 2], ("in_proj_b", "in_proj_a"))):
                    wanted = torch.cat([reference(hidden, part, manifest._tensors,
                        f"model.layers.{i}.linear_attn.{name}") for part, name in zip(base.split(widths, -1), names)], -1)
                    self.assertTrue(torch.equal(actual, wanted))
                self.assertEqual(len(gdn.in_proj_ba._forward_hooks), 0)
                module, name = gdn.out_proj, f"model.layers.{i}.linear_attn.out_proj"
            hidden_out = torch.randn(3, 4).bfloat16()
            wanted = reference(hidden_out, F.linear(hidden_out, module.weight), manifest._tensors, name)
            self.assertTrue(torch.equal(module(hidden_out)[0], wanted))
        installed = [module for layer in layers[16:last_layer + 1] for module in layer.modules()
                     if isinstance(module, serving.ProjectionResidual)]
        self.assertEqual({module.target for module in installed}, set(manifest.targets))
        self.assertEqual(len(installed), len(manifest.targets))
        for module in installed:
            self.assertEqual(module.identity, (manifest.name, manifest.adapter_sha256))
            self.assertTrue(module.observed)
        undo()
        for layer in layers[16:last_layer + 1]:
            for module in layer.modules():
                self.assertFalse(hasattr(module, serving._INPUT))
                self.assertFalse(hasattr(module, serving._RESIDUAL))
                self.assertEqual(len(module._forward_hooks), 0)

    def test_every_projection_matches_independent_ordered_reference(self):
        self._assert_projection_reference(31, 0)

    def test_expanded_and_recovery_ranges_match_ordered_reference(self):
        # Actual Qwen4 topology ends each four-layer group in QSA: GDN46/QSA47.
        for last_layer in (31, 35, 39, 43, 47):
            with self.subTest(last_layer=last_layer):
                self._assert_projection_reference(last_layer, 3)

    def test_expanded_range_rejects_missing_or_out_of_range_targets(self):
        for mutation in ("missing_final", "metadata_shorter", "metadata_longer"):
            with self.subTest(mutation=mutation):
                last = 43 if mutation == "metadata_longer" else 47
                layers, text, manifest = fixture(last_layer=last, full_attention_offset=3)
                if mutation == "missing_final":
                    manifest.targets = manifest.targets[:-1]
                else:
                    manifest.last_layer = 47 if mutation == "metadata_longer" else 43
                with self.assertRaisesRegex(ValueError, "target_inventory_mismatch"):
                    serving.install_attention_lora(layers, text, manifest)
                for layer in layers[16:last + 1]:
                    self.assertFalse(any(hasattr(module, serving._RESIDUAL)
                                         or hasattr(module, serving._INPUT)
                                         for module in layer.modules()))

    def test_only_authorized_manifest_ranges_are_accepted(self):
        layers, text, manifest = fixture(last_layer=47, full_attention_offset=3)
        for first, last in ((15, 47), (16, 32), (16, 46), (16, 48), (16, 47.0), (16.0, 47)):
            with self.subTest(first=first, last=last):
                manifest.first_layer, manifest.last_layer = first, last
                with self.assertRaisesRegex(ValueError, "unsupported_layer_range"):
                    serving.install_attention_lora(layers, text, manifest)
        manifest.first_layer, manifest.last_layer = 16, 47
        with self.assertRaisesRegex(ValueError, "runtime_layer_range_mismatch"):
            serving.install_attention_lora(layers[:47], text, manifest)

    def test_late_topology_mismatch_leaves_all_layers_unmodified(self):
        for mutate in (
                lambda layers: setattr(layers[46].linear_attn, "attn_tp_size", 2),
                lambda layers: setattr(layers[46].linear_attn, "attn_tp_rank", 1),
                lambda layers: setattr(layers[46].linear_attn, "num_v_heads", 3),
                lambda layers: setattr(layers[47].qkv_proj, "tp_size", 2)):
            layers, text, manifest = fixture(last_layer=47, full_attention_offset=3)
            mutate(layers)
            with self.assertRaises(ValueError):
                serving.install_attention_lora(layers, text, manifest)
            for layer in layers[16:48]:
                for module in layer.modules():
                    self.assertFalse(hasattr(module, serving._INPUT))
                    self.assertFalse(hasattr(module, serving._RESIDUAL))
                    self.assertEqual(len(module._forward_hooks), 0)

    def test_expanded_zero_b_and_final_qsa_attachment_rollback(self):
        layers, text, manifest = fixture(zero_b=True, last_layer=47, full_attention_offset=3)
        hidden = torch.randn(2, 6).bfloat16()
        base = layers[47].qkv_proj(hidden)[0]
        undo = serving.install_attention_lora(layers, text, manifest)
        self.assertTrue(torch.equal(layers[47].qkv_proj(hidden)[0], base))
        undo()
        with patch.object(layers[47].o_proj, "register_forward_hook", side_effect=RuntimeError("late failure")):
            with self.assertRaisesRegex(RuntimeError, "late failure"):
                serving.install_attention_lora(layers, text, manifest)
        for layer in layers[16:48]:
            for module in layer.modules():
                self.assertFalse(hasattr(module, serving._INPUT))
                self.assertFalse(hasattr(module, serving._RESIDUAL))
                self.assertEqual(len(module._forward_hooks), 0)

    def test_zero_b_exact_identity_and_late_attachment_rollback(self):
        layers, text, manifest = fixture(zero_b=True)
        hidden = torch.randn(2, 6).bfloat16()
        base = layers[16].qkv_proj(hidden)[0]
        undo = serving.install_attention_lora(layers, text, manifest)
        self.assertTrue(torch.equal(layers[16].qkv_proj(hidden)[0], base))
        undo()
        with patch.object(layers[31].linear_attn.out_proj, "register_forward_hook", side_effect=RuntimeError("late failure")):
            with self.assertRaisesRegex(RuntimeError, "late failure"):
                serving.install_attention_lora(layers, text, manifest)
        for layer in layers[16:32]:
            for module in layer.modules():
                self.assertFalse(hasattr(module, serving._INPUT))
                self.assertFalse(hasattr(module, serving._RESIDUAL))
                self.assertEqual(len(module._forward_hooks), 0)

    def test_reject_missing_boundary_sharding_reordering_and_quantizer(self):
        for mutate in (
                lambda layers: setattr(layers[17].linear_attn, "_qwen_exo_native_attention_input_contract", 0),
                lambda layers: setattr(layers[16].qkv_proj, "tp_size", 2),
                lambda layers: setattr(layers[17].linear_attn.in_proj_qkvz, "output_sizes", [4, 4, 2, 2]),
                lambda layers: setattr(layers[16].qkv_proj, "quant_method", object())):
            layers, text, manifest = fixture()
            mutate(layers)
            with self.assertRaises(ValueError):
                serving.install_attention_lora(layers, text, manifest)
            self.assertFalse(hasattr(layers[16].qkv_proj, serving._RESIDUAL))

    def _assert_real_gdn_paths(self, layer_id, last_layer, full_attention_offset):
        layers, text, manifest = fixture(last_layer=last_layer, full_attention_offset=full_attention_offset)
        gdn = layers[layer_id].linear_attn
        del layers[layer_id].attn_tp_size
        serving.install_attention_lora(layers, text, manifest)
        namespace = dict(torch=torch, _is_cpu=False, _is_npu=False,
                         check_cuda_graph_backend=lambda *args: False,
                         Phase=SimpleNamespace(PREFILL=0), Backend=SimpleNamespace(TC_PIECEWISE=0),
                         bf16_gemm_dispatch=lambda x, weight, bias: F.linear(x, weight),
                         apply_sm120_int8_linear=lambda module, x: F.linear(x, module.weight),
                         _GDN_FUSED_QKVZBA_RATIOS=set(), UnquantizedLinearMethod=object)
        input_forward = real_gdn_method("_forward_input_proj", namespace)
        gdn._forward_input_proj = lambda hidden: input_forward(gdn, hidden)
        ordering = real_gdn_method("fix_query_key_value_ordering", namespace)
        gdn.fix_query_key_value_ordering = lambda qkvz, ba: ordering(gdn, qkvz, ba)
        forward = real_gdn_method("forward", namespace)
        gdn.hidden_size, gdn.alt_stream = 6, None
        gdn._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
        gdn._sm120_fused_output = True
        namespace["try_fused_gdn_output"] = lambda *args, **kwargs: None
        gdn.norm = lambda core, z: core * torch.sigmoid(z)
        gdn.attn = lambda batch, mixed_qkv, a, b: (mixed_qkv[:, 4:].reshape(-1, 2, 2)
                    * (a + 2 * b).unsqueeze(-1))
        fused = torch.cat((gdn.in_proj_qkvz.weight, gdn.in_proj_ba.weight), 0)
        hidden = torch.randn(3, 6).bfloat16()
        outputs = []
        for mode in ("plain", "bf16_fused", "sm120_fused"):
            gdn._fused_in_proj_weight = fused if mode == "bf16_fused" else None
            gdn._fused_in_proj_qkvz_width = 12
            gdn._sm120_fused_in_proj = SimpleNamespace(weight=fused, first_width=12) if mode == "sm120_fused" else None
            with patch.object(getattr(gdn, serving._INPUT), "forward", wraps=getattr(gdn, serving._INPUT).forward) as callback:
                outputs.append(forward(gdn, hidden, None))
                self.assertEqual(callback.call_count, 1)
        self.assertTrue(all(torch.equal(outputs[0], output) for output in outputs[1:]))
        qkvz, ba = getattr(gdn, serving._INPUT)(hidden, F.linear(hidden, gdn.in_proj_qkvz.weight), F.linear(hidden, gdn.in_proj_ba.weight))
        value, z = qkvz[:, 4:8].reshape(-1, 2), qkvz[:, 8:].reshape(-1, 2)
        b, a = ba.chunk(2, -1)
        normalized = (value * (a + 2 * b).reshape(-1, 1) * torch.sigmoid(z)).reshape(-1, 4)
        wanted = reference(normalized, F.linear(normalized, gdn.out_proj.weight), manifest._tensors,
                           f"model.layers.{layer_id}.linear_attn.out_proj")
        self.assertTrue(torch.equal(outputs[0], wanted))

        # Simulate eligible dispatch with the original normalized BF16 input;
        # verify the GDN early return does not also execute the projection hook.
        def fused_output(core, z, norm, projection, **kwargs):
            normalized = norm(core, z).reshape(-1, 4)
            base = F.linear(normalized, projection.weight)
            return getattr(projection, serving._RESIDUAL)(normalized, base)

        namespace["try_fused_gdn_output"] = fused_output
        residual = getattr(gdn.out_proj, serving._RESIDUAL)
        with patch.object(residual, "forward", wraps=residual.forward) as callback:
            actual = forward(gdn, hidden, None)
        self.assertEqual(callback.call_count, 1)
        self.assertTrue(torch.equal(actual, wanted))

        # SM121 candidates reach the same native-only dispatch with the fast
        # profile disabled; a rejected hardware/flag gate uses the normal hook.
        gdn._sm120_fused_output = False
        for eligible in (False, True):
            namespace["is_sm121_gdn_lora_candidate"] = lambda device: eligible
            dispatch = Mock(side_effect=fused_output)
            namespace["try_fused_gdn_output"] = dispatch
            with patch.object(residual, "forward", wraps=residual.forward) as callback:
                actual = forward(gdn, hidden, None)
            self.assertEqual(dispatch.call_count, int(eligible))
            self.assertEqual(callback.call_count, 1)
            self.assertTrue(torch.equal(actual, wanted))

    def test_real_gdn_fused_and_unfused_paths_apply_both_a_and_b_once(self):
        self._assert_real_gdn_paths(17, 31, 0)

    def test_late_gdn46_fused_and_unfused_paths_apply_both_a_and_b_once(self):
        self._assert_real_gdn_paths(46, 47, 3)


    def test_sm121_native_candidate_requires_flag_and_hardware(self):
        path = Path(__file__).resolve().parents[3] / "python/sglang/jit_kernel/native_gdn_lora.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.FunctionDef) and node.name == "is_sm121_gdn_lora_candidate")
        node.decorator_list = []
        namespace = dict(torch=torch, sm121_kernel_candidates_enabled=lambda: True)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     str(path), "exec"), namespace)
        candidate = namespace["is_sm121_gdn_lora_candidate"]
        with patch.object(torch.cuda, "is_available", return_value=True) as available, \
                patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)) as capability:
            self.assertFalse(candidate(torch.device("cpu")))
            capability.assert_not_called()
            self.assertTrue(candidate(torch.device("cuda:0")))
            for hardware in ((12, 0), (9, 0), (12, 2)):
                capability.return_value = hardware
                self.assertFalse(candidate(torch.device("cuda:0")))
            capability.return_value = (12, 1)
            available.return_value = False
            self.assertFalse(candidate(torch.device("cuda:0")))
            available.return_value = True
            namespace["sm121_kernel_candidates_enabled"] = lambda: False
            self.assertFalse(candidate(torch.device("cuda:0")))

    def test_gdn_fusion_preserves_all_non_native_hooks(self):
        layers, text, manifest = fixture()
        serving.install_attention_lora(layers, text, manifest)
        projection = layers[17].linear_attn.out_proj
        norm = nn.Identity()
        adapter = getattr(projection, serving._RESIDUAL)
        allowed = lambda: adapter.allows_fused_gdn_output(norm, projection)
        self.assertTrue(allowed())
        for module in (norm, projection, adapter):
            for register in (module.register_forward_pre_hook, module.register_forward_hook,
                             module.register_full_backward_pre_hook, module.register_full_backward_hook):
                handle = register(lambda *args: None)
                try:
                    self.assertFalse(allowed())
                finally:
                    handle.remove()
                self.assertTrue(allowed())
        for register in (serving.module_hooks.register_module_forward_pre_hook,
                         serving.module_hooks.register_module_forward_hook,
                         serving.module_hooks.register_module_full_backward_pre_hook,
                         serving.module_hooks.register_module_full_backward_hook):
            handle = register(lambda *args: None)
            try:
                self.assertFalse(allowed())
            finally:
                handle.remove()
            self.assertTrue(allowed())
        key = next(iter(projection._forward_hooks))
        with patch.dict(projection._forward_hooks, {key: lambda *args: None}, clear=True):
            self.assertFalse(allowed())
        with patch.dict(projection._forward_hooks, {}, clear=True):
            self.assertFalse(allowed())
        with patch.dict(projection._forward_hooks_with_kwargs, {}, clear=True):
            self.assertFalse(allowed())

    def test_normalized_bf16_input_preserves_ordered_rank16_rounding(self):
        generator = torch.Generator().manual_seed(7183)
        a = torch.randn(16, 48, generator=generator) * .2
        b = torch.randn(24, 16, generator=generator) * .2
        for rows in (1, 4, 8, 9, 128, 1024):
            normalized = torch.randn(rows, 48, generator=generator).bfloat16()
            base = torch.randn(rows, 24, generator=generator).bfloat16()
            for scale in (1., .375):
                adapter = serving.ProjectionResidual(a, b, scale, "out_proj", ("fixture", "0" * 64))
                self.assertEqual(adapter.fused_gdn_output_contract, 1)
                first = (normalized.float() @ a[:8].T) @ b[:, :8].contiguous().T
                second = (normalized.float() @ a[8:].T) @ b[:, 8:].contiguous().T
                expected = base + (first + second).bfloat16() * scale
                self.assertTrue(torch.equal(adapter(normalized, base), expected))
                self.assertFalse(torch.equal(expected, base))
                # CPU oracle substitutes only the CUDA elementwise epilogue;
                # execute the production four-GEMM fused entry unchanged.
                cpu_kernel = SimpleNamespace(gdn_lora_epilogue=lambda base, left, right, scale:
                                             base + (left + right).bfloat16() * scale)
                with patch.dict("sys.modules", {"sglang.jit_kernel.native_gdn_lora": cpu_kernel}):
                    actual = adapter.forward_fused_gdn_output(normalized, base)
                self.assertTrue(torch.equal(actual, expected))
            zero = serving.ProjectionResidual(a, torch.zeros_like(b), 1., "out_proj", ("fixture", "0" * 64))
            self.assertTrue(torch.equal(zero(normalized, base), base))


if __name__ == "__main__":
    unittest.main()
