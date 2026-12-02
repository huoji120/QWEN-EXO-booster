"""Causal CE boundaries for uneven context partitions, including empty labels."""
import torch

from qwen_exo_booster.native_context_collectives import ContextLayout
from qwen_exo_booster.native_context_model import _IndexedContextCE


def test_cross_partition_labels_and_empty_supervision_keep_full_gradient():
    generator = torch.Generator().manual_seed(381)
    hidden = torch.randn(1, 53, 7, generator=generator, requires_grad=True)
    weight = torch.randn(19, 7, generator=generator)
    labels = torch.full((1, 53), -100, dtype=torch.int64)
    # Include every internal next-token boundary; one rank has no local targets.
    labels[0, [14, 27, 41, 50, 52]] = torch.tensor([3, 5, 7, 11, 13])
    logits = torch.nn.functional.linear(hidden[:, :-1], weight)
    expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten())
    expected_grad = torch.autograd.grad(expected, hidden)[0]
    losses, gradients = [], []
    global_count = int((labels[:, 1:] != -100).sum())
    for rank in range(4):
        layout = ContextLayout.from_total(53, rank, 4)
        start, end = layout.offset, layout.offset + layout.local_length
        local = hidden.detach()[:, start:end].clone().requires_grad_(True)
        target = torch.full((1, layout.local_length), -100, dtype=torch.int64)
        count = min(end, 52) - start
        if count > 0:
            target[:, :count] = labels[:, start + 1:start + count + 1]
        value = _IndexedContextCE.apply(local, weight, target, global_count, 3, False)
        losses.append(value.detach())
        gradients.append(torch.autograd.grad(value, local)[0])
    torch.testing.assert_close(torch.stack(losses).sum(), expected.detach(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(torch.cat(gradients, dim=1), expected_grad, rtol=1e-6, atol=1e-7)
    assert not gradients[-1][:, -1].any()


def test_no_local_labels_still_produces_backward_tensor():
    hidden = torch.randn(1, 9, 7, requires_grad=True)
    value = _IndexedContextCE.apply(hidden, torch.randn(19, 7),
        torch.full((1, 9), -100, dtype=torch.int64), 5, 4, False)
    assert value.item() == 0
    gradient = torch.autograd.grad(value, hidden)[0]
    assert torch.equal(gradient, torch.zeros_like(hidden))
