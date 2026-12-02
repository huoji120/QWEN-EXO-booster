"""Keep native BF16 branch accumulation when matching CP projection shapes."""
import copy

import torch
from torch import nn

from qwen_exo_booster.native_context_reference import token_partition_reference


class LoRALinear(nn.Linear):
    def __init__(self):
        super().__init__(32, 24, bias=False, dtype=torch.bfloat16)
        self.weight.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(4, 32))
        self.b = nn.Parameter(torch.randn(24, 4))

    def forward(self, inputs):
        base = nn.functional.linear(inputs, self.weight)
        delta = nn.functional.linear(nn.functional.linear(inputs.float(), self.a), self.b)
        return base + delta.to(inputs.dtype)


class Reference(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        layer = nn.Module()
        layer.mlp = nn.Identity()
        layer.projections = nn.ModuleList([LoRALinear() for _ in range(3)])
        self.model.layers = nn.ModuleList([layer])


def test_partition_reference_preserves_shared_bf16_lora_input_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(381)
        baseline = Reference()
        reference = copy.deepcopy(baseline)
        inputs = torch.randn(1, 16, 32).bfloat16()
        upstream = [torch.randn(1, 16, 24).bfloat16() for _ in range(3)]
        parts = [inputs[:, offset:offset + 4].clone().requires_grad_()
                 for offset in range(0, 16, 4)]
        expected_loss = sum((projection(part) * direction[:, rank * 4:(rank + 1) * 4]).float().sum()
                            for projection, direction in zip(baseline.model.layers[0].projections, upstream)
                            for rank, part in enumerate(parts))
        expected_loss.backward()
        expected = torch.cat([part.grad for part in parts], dim=1)
        full = inputs.clone().requires_grad_()
        with token_partition_reference(reference, (4, 4, 4, 4)):
            with torch.no_grad():
                reference.model.layers[0].projections[0](full)
            loss = sum((projection(full) * direction).float().sum()
                       for projection, direction in zip(reference.model.layers[0].projections, upstream))
            loss.backward()
        torch.testing.assert_close(full.grad, expected, rtol=0, atol=0)
