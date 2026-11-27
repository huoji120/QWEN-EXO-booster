"""CPU contracts for native shared LoRA fusion; GPU acceptance is separate."""
import ast
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from qwen_exo_booster import native_mid_lora_serving as serving
from qwen_exo_booster import native_shared_lora as fusion


class DispatchActivation(nn.Module):
    """CPU stand-in for exercising the production class-identity predicate."""
    def __init__(self):
        super().__init__()
        self._forward_method = self.forward_cuda

    def forward(self, x):
        return self._forward_method(x)

    def forward_native(self, x):
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    def forward_cuda(self, x):
        gate, up = x.float().chunk(2, dim=-1)
        return (gate / (1 + torch.exp(-gate)) * up).to(x.dtype)


class NativeSharedLoraTests(unittest.TestCase):
    def test_rank32_keeps_four_left_associated_rank8_products(self):
        x = torch.ones(1, 1)
        a = torch.zeros(32, 1)
        a[::8] = 1
        b = torch.zeros(1, 32)
        b[0, ::8] = torch.tensor([1e20, -1e20, 3., 4.])
        blocks = b.reshape(1, 4, 8).permute(1, 0, 2).contiguous()
        self.assertEqual(serving._block_delta(x, a, b, blocks).item(), 7.)
        self.assertEqual(((torch.tensor(1e20) - 1e20) + (3. + 4.)).item(), 7.)
        self.assertNotEqual((torch.tensor(1e20) + (-1e20 + torch.tensor(7.))).item(), 7.)

    def test_reference_keeps_cast_before_scale_and_add(self):
        base = torch.tensor([[4., 1.]], dtype=torch.bfloat16)
        gate_delta = torch.tensor([[0.0313]])
        up_delta = torch.tensor([[0.]])
        result = fusion.shared_lora_silu_reference(base, gate_delta, up_delta, .5)
        gate = (base[:, :1] + gate_delta.bfloat16() * .5).float()
        up = (base[:, 1:] + up_delta.bfloat16() * .5).float()
        expected = (gate / (1 + torch.exp(-gate)) * up).bfloat16()
        self.assertTrue(torch.equal(result, expected))
        wrong = ((base[:, :1].float() + gate_delta * .5)
                 / (1 + torch.exp(-(base[:, :1].float() + gate_delta * .5)))
                 * (base[:, 1:].float() + up_delta * .5)).bfloat16()
        self.assertFalse(torch.equal(result, wrong))

    def test_registered_hook_fused_branch_matches_nonzero_adapter(self):
        torch.manual_seed(34)
        module = nn.Module()
        hidden = torch.randn(1, 2560).bfloat16()
        base = torch.randn(1, 1280).bfloat16()
        for suffix in ("_gate", "_up"):
            a = torch.randn(32, 2560) * .03
            b = torch.randn(640, 32) * .03
            module.register_buffer(serving._BUFFER_A + suffix, a)
            module.register_buffer(serving._BUFFER_B + suffix, b)
            module.register_buffer(serving._BUFFER_B_BLOCKS + suffix,
                b.reshape(640, 4, 8).permute(1, 0, 2).contiguous())
        hook = serving._gate_up_hook(.5, "test", "test", "test")
        plain, bias = hook(module, (hidden,), {}, (base, None))
        fake_kernel = SimpleNamespace(shared_lora_silu=fusion.shared_lora_silu_reference)
        with patch.dict(sys.modules, {"sglang.jit_kernel.native_shared_lora": fake_kernel}):
            actual = getattr(hook, fusion.FUSED_HOOK_ATTRIBUTE)(module, (hidden,), {}, (base, None))
        gate, up = plain.float().chunk(2, dim=-1)
        expected = (gate / (1 + torch.exp(-gate)) * up).bfloat16()
        self.assertTrue(torch.equal(actual, expected))
        self.assertIsNone(bias)
        self.assertFalse(torch.equal(plain, base))

    def test_dispatch_consumes_gate_once_and_keeps_down_hook(self):
        calls = []
        class Projection(nn.Module):
            def forward(self, x):
                calls.append("base")
                return x + 1, None
        gate = Projection()
        down = Projection()
        gate.register_forward_hook(lambda *_: calls.append("must-not-double-apply"))
        down.register_forward_hook(lambda *_: calls.append("down-lora"))
        shared = SimpleNamespace(gate_up_proj=gate, down_proj=down)
        def fused(module, args, kwargs, output):
            calls.append("gate-lora-silu")
            return output[0] * 2
        with patch.object(fusion, "native_shared_lora_hook", return_value=fused):
            actual = fusion.try_native_shared_lora(shared, torch.ones(1))
        self.assertEqual(calls, ["base", "gate-lora-silu", "base", "down-lora"])
        self.assertEqual(actual.item(), 5.)

    def test_activation_requires_exact_cuda_dispatch_without_hooks(self):
        activation = DispatchActivation()
        stub = SimpleNamespace(SiluAndMul=DispatchActivation)
        with patch.dict(sys.modules, {"sglang.srt.layers.activation": stub}):
            self.assertTrue(fusion.uses_cuda_silu_without_hooks(activation))
            activation._forward_method = activation.forward_native
            self.assertFalse(fusion.uses_cuda_silu_without_hooks(activation))
            activation._forward_method = activation.forward_cuda
            x = torch.tensor([[1., 1.0078125]], dtype=torch.bfloat16)
            self.assertFalse(torch.equal(activation.forward_cuda(x), activation.forward_native(x)))
            registrations = (
                lambda: activation.register_forward_hook(lambda *_: None),
                lambda: activation.register_forward_pre_hook(lambda *_: None),
                lambda: activation.register_full_backward_hook(lambda *_: None),
                lambda: activation.register_full_backward_pre_hook(lambda *_: None),
            )
            for register in registrations:
                handle = register()
                self.assertFalse(fusion.uses_cuda_silu_without_hooks(activation))
                handle.remove()
            activation._forward_method = lambda x: activation.forward_cuda(x)
            self.assertFalse(fusion.uses_cuda_silu_without_hooks(activation))

    def test_model_fallback_preserves_native_dispatch_and_activation_hook(self):
        # Exercise the actual model forward without importing its model stack.
        source = Path(__file__).resolve().parents[3] / "python/sglang/srt/models/qwen2_moe.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "Qwen2MoeMLP")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                      and node.name == "forward")
        scope = {}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
        calls = []
        class Projection(nn.Module):
            def forward(self, x):
                calls.append("projection")
                return x, None
        gate, down = Projection(), Projection()
        setattr(gate, serving._MARKER, True)
        def hook(module, args, kwargs, output):
            return output
        def forbidden(*args):
            raise AssertionError("unsupported activation must decline before projection")
        setattr(hook, fusion.FUSED_HOOK_ATTRIBUTE, forbidden)
        gate.register_forward_hook(hook, with_kwargs=True)
        activation = DispatchActivation()
        shared = SimpleNamespace(gate_up_proj=gate, down_proj=down, act_fn=activation)
        x = torch.tensor([[1., 1.0078125]], dtype=torch.bfloat16)
        stub = SimpleNamespace(SiluAndMul=DispatchActivation)
        with patch.dict(sys.modules, {"sglang.srt.layers.activation": stub}), torch.no_grad():
            activation._forward_method = activation.forward_native
            self.assertIsNone(fusion.native_shared_lora_hook(shared, x))
            actual = scope["forward"](shared, x)
            self.assertTrue(torch.equal(actual, activation.forward_native(x)))
            activation._forward_method = activation.forward_cuda
            def replace_output(module, args, output):
                calls.append("activation-hook")
                return output + 3
            activation.register_forward_hook(replace_output)
            self.assertIsNone(fusion.native_shared_lora_hook(shared, x))
            actual = scope["forward"](shared, x)
            self.assertTrue(torch.equal(actual, activation.forward_cuda(x) + 3))
        self.assertEqual(calls, ["projection", "projection", "projection", "activation-hook", "projection"])

    def test_unsupported_and_observed_modules_fall_back_without_work(self):
        class Projection(nn.Module):
            def forward(self, x):
                self.fail("predicate must not execute projection")
        gate = Projection()
        shared = SimpleNamespace(gate_up_proj=gate)
        x = torch.zeros(1, 2560, dtype=torch.bfloat16)
        self.assertIsNone(fusion.try_native_shared_lora(shared, x))
        hook = serving._gate_up_hook(.5, "test", "test", "test")
        gate.register_forward_hook(hook, with_kwargs=True)
        with torch.no_grad():
            self.assertIsNone(fusion.try_native_shared_lora(shared, x))
        gate.register_forward_hook(lambda *_: None)
        with torch.no_grad():
            self.assertIsNone(fusion.native_shared_lora_hook(shared, x))
        self.assertFalse(hasattr(serving._gate_up_hook(2., "t", "t", "t"), fusion.FUSED_HOOK_ATTRIBUTE))


if __name__ == "__main__":
    unittest.main()
