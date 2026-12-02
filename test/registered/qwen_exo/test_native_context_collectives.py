"""Real four-process CPU coverage for uneven context exchanges and adjoints."""
from datetime import timedelta
from pathlib import Path
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from qwen_exo_booster.native_context_collectives import ContextLayout


def _noncontiguous_leaf(x):
    return x.transpose(-1, -2).contiguous().transpose(-1, -2).detach().requires_grad_()


def _worker(rank, directory):
    torch.set_num_threads(1)
    root = Path(directory)
    dist.init_process_group(
        'gloo', init_method=(root / 'rendezvous').as_uri(), rank=rank,
        world_size=4, timeout=timedelta(seconds=60),
    )
    try:
        layout = ContextLayout((5, 4, 3, 6), rank)
        start, stop = layout.offset, layout.offset + layout.local_length
        batch, total, heads, dim = 2, layout.total_length, 8, 3
        full = torch.arange(batch * total * heads * dim, dtype=torch.float64).reshape(
            batch, total, heads, dim,
        )
        head_start, head_stop = rank * 2, (rank + 1) * 2

        # Check exchange independently of its inverse: the two must not conceal
        # an identically wrong head/token permutation. B>1 catches batch packing.
        local = _noncontiguous_leaf(full[:, start:stop])
        actual = layout.sequence_to_heads(local)
        assert torch.equal(actual, full[:, :, head_start:head_stop])
        (actual.square().sum() * (rank + 1)).backward()
        owner_weights = torch.arange(1, 5, dtype=torch.float64).repeat_interleave(2)
        assert torch.equal(local.grad, 2 * local.detach() * owner_weights[None, None, :, None])

        sharded_heads = _noncontiguous_leaf(full[:, :, head_start:head_stop])
        actual = layout.heads_to_sequence(sharded_heads)
        assert torch.equal(actual, full[:, start:stop])
        (actual.square().sum() * (rank + 1)).backward()
        token_weights = torch.cat([
            torch.full((length,), r + 1, dtype=torch.float64)
            for r, length in enumerate(layout.lengths)
        ])
        assert torch.equal(
            sharded_heads.grad,
            2 * sharded_heads.detach() * token_weights[None, :, None, None],
        )

        local = _noncontiguous_leaf(full[:, start:stop])
        roundtrip = layout.heads_to_sequence(layout.sequence_to_heads(local))
        assert torch.equal(roundtrip, local)
        roundtrip.square().sum().backward()
        assert torch.equal(local.grad, 2 * local.detach())

        # Every rank consumes the gathered result differently. A slice-only
        # backward would miss all three remote consumers' contributions.
        features = full[:, :, 0, :]
        local_features = features[:, start:stop].clone().requires_grad_()
        gathered = layout.gather_sequence(local_features)
        assert torch.equal(gathered, features)
        (gathered.square().sum() * (rank + 1)).backward()
        assert torch.equal(local_features.grad, 20 * local_features.detach())
        detached = layout.gather_sequence_no_grad(local_features)
        assert torch.equal(detached, features)
        assert not detached.requires_grad
        indices = torch.arange(total, dtype=torch.int64).expand(batch, total)
        assert torch.equal(layout.gather_sequence_no_grad(indices[:, start:stop]), indices)

        # All ranks backpropagate, including rank0's zero prefix and the last
        # rank's empty send. Tail gradients must return to the left owner.
        width = 2
        local_features = features[:, start:stop].clone().requires_grad_()
        halo = layout.halo(local_features, width)
        expected_prefix = features[:, start-width:start] if rank else torch.zeros(
            batch, width, dim, dtype=torch.float64,
        )
        assert torch.equal(halo, torch.cat((expected_prefix, features[:, start:stop]), dim=1))
        (halo.sum() * (rank + 1)).backward()
        expected_grad = torch.full_like(local_features, rank + 1)
        if rank < 3:
            expected_grad[:, -width:] += rank + 2
        assert torch.equal(local_features.grad, expected_grad)

        # A real causal depthwise convolution straddles uneven boundaries.
        # Compare complete input gradients to an unsharded serial computation.
        kernel = torch.arange(1, dim * (width + 1) + 1, dtype=torch.float64).reshape(
            dim, 1, width + 1,
        )
        reference = features.clone().requires_grad_()
        expected = F.conv1d(
            F.pad(reference.transpose(1, 2), (width, 0)), kernel, groups=dim,
        ).transpose(1, 2)
        (expected.square() * token_weights[None, :, None]).sum().backward()
        local_features = features[:, start:stop].clone().requires_grad_()
        actual = F.conv1d(
            layout.halo(local_features, width).transpose(1, 2), kernel, groups=dim,
        ).transpose(1, 2)
        assert torch.equal(actual, expected.detach()[:, start:stop])
        (actual.square().sum() * (rank + 1)).backward()
        assert torch.equal(local_features.grad, reference.grad[:, start:stop])
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason='Gloo is required')
def test_four_rank_uneven_exchanges_gather_and_causal_halo(tmp_path):
    context = mp.spawn(_worker, args=(str(tmp_path),), nprocs=4, join=False)
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError('four-rank context collective acceptance did not finish')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)


def test_layout_remainder_and_single_rank_autograd():
    layouts = [ContextLayout.from_total(19, rank, 4) for rank in range(4)]
    assert [layout.lengths for layout in layouts] == [(5, 5, 5, 4)] * 4
    assert [layout.offset for layout in layouts] == [0, 5, 10, 15]
    assert [layout.local_length for layout in layouts] == [5, 5, 5, 4]
    assert all(layout.total_length == 19 and layout.world_size == 4 for layout in layouts)
    layout = ContextLayout.from_total(5, 0, 1)
    x = torch.arange(30, dtype=torch.float64).reshape(1, 5, 2, 3).requires_grad_()
    assert layout.sequence_to_heads(x) is x
    assert layout.heads_to_sequence(x) is x
    assert layout.gather_sequence(x) is x
    assert layout.halo(x, 0) is x
    halo = layout.halo(x, 2)
    assert torch.equal(halo[:, :2], torch.zeros_like(x[:, :2]))
    assert torch.equal(halo[:, 2:], x)
    halo.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert not layout.gather_sequence_no_grad(x).requires_grad


@pytest.mark.parametrize('lengths, rank', [
    ((), 0), ((0, 3), 0), ((2, -1), 0), ((2, 3), -1), ((2, 3), 2),
    ((True, 3), 0), ([2, 3], 0),
])
def test_layout_rejects_invalid_partitions(lengths, rank):
    with pytest.raises(ValueError):
        ContextLayout(lengths, rank)


@pytest.mark.parametrize('total, world', [(3, 4), (0, 1), (4, 0), (4.0, 2)])
def test_layout_rejects_invalid_totals(total, world):
    with pytest.raises(ValueError):
        ContextLayout.from_total(total, 0, world)


def test_collectives_reject_invalid_shapes_before_communication():
    layout = ContextLayout((3, 2), 0)
    with pytest.raises(ValueError, match='local_length'):
        layout.sequence_to_heads(torch.empty(1, 2, 4, 3))
    with pytest.raises(ValueError, match='divisible'):
        layout.sequence_to_heads(torch.empty(1, 3, 3, 2))
    with pytest.raises(ValueError, match='total_length'):
        layout.heads_to_sequence(torch.empty(1, 4, 2, 3))
    with pytest.raises(ValueError, match='local_length'):
        layout.gather_sequence(torch.empty(1, 4, 3))
    for width in (-1, 3, 1.5):
        with pytest.raises(ValueError, match='halo width'):
            layout.halo(torch.empty(1, 3, 2), width)
