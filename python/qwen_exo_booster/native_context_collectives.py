"""Uneven Ulysses sequence/head exchange and bounded causal context halos.

Every rank must enter each collective, including its autograd backward, in the
same order. Only low-dimensional index features should use ``gather_sequence``;
HC/MLP activations remain sequence-sharded. No sequence padding is performed.
"""
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


class _AllToAll(torch.autograd.Function):
    """Variable-row all-to-all with the transpose exchange as its adjoint."""

    @staticmethod
    def forward(ctx, x, input_splits, output_splits, group):
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        ctx.group = group
        output = x.new_empty((sum(output_splits), *x.shape[1:]))
        dist.all_to_all_single(
            output, x.contiguous(),
            output_split_sizes=list(output_splits),
            input_split_sizes=list(input_splits), group=group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = _AllToAll.apply(
            grad_output, ctx.output_splits, ctx.input_splits, ctx.group,
        )
        return grad_input, None, None, None


@dataclass(frozen=True)
class ContextLayout:
    """Positive contiguous token partitions; ``rank`` is group-local."""

    lengths: tuple[int, ...]
    rank: int
    group: Any = None

    def __post_init__(self):
        if not isinstance(self.lengths, tuple) or not self.lengths:
            raise ValueError('context lengths must be a nonempty tuple')
        if any(type(length) is not int or length <= 0 for length in self.lengths):
            raise ValueError('context lengths must be positive integers')
        if type(self.rank) is not int or not 0 <= self.rank < self.world_size:
            raise ValueError('context rank is outside the layout')

    @classmethod
    def from_total(cls, total: int, rank: int, world: int, group=None):
        """Distribute remainder tokens to the first ranks, without padding."""
        if type(world) is not int or world <= 0:
            raise ValueError('context world size must be positive')
        if type(total) is not int or total < world:
            raise ValueError('context total must provide at least one token per rank')
        quotient, remainder = divmod(total, world)
        return cls(tuple(quotient + (r < remainder) for r in range(world)), rank, group)

    @property
    def world_size(self) -> int:
        return len(self.lengths)

    @property
    def local_length(self) -> int:
        return self.lengths[self.rank]

    @property
    def total_length(self) -> int:
        return sum(self.lengths)

    @property
    def offset(self) -> int:
        return sum(self.lengths[:self.rank])

    def _check_group(self):
        if not dist.is_initialized():
            raise RuntimeError('context collectives require an initialized process group')
        if (dist.get_world_size(self.group) != self.world_size
                or dist.get_rank(self.group) != self.rank):
            raise ValueError('context layout does not match its process group')

    def _check_sequence(self, x):
        if x.ndim < 2 or x.shape[1] != self.local_length:
            raise ValueError('context input must have shape [B, local_length, ...]')

    def _exchange(self, x, input_splits, output_splits):
        self._check_group()
        return _AllToAll.apply(x, input_splits, output_splits, self.group)

    def sequence_to_heads(self, x: torch.Tensor) -> torch.Tensor:
        """[B, Llocal, H, D] -> [B, N, H/world, D], differentiably."""
        self._check_sequence(x)
        if x.ndim != 4 or x.shape[2] <= 0 or x.shape[2] % self.world_size:
            raise ValueError('context heads must be positive and divisible by world size')
        if self.world_size == 1:
            return x
        batch, local, heads, dim = x.shape
        per_rank = heads // self.world_size
        # Destination-major rows; B is a payload dimension, never a split axis.
        packed = x.reshape(batch, local, self.world_size, per_rank, dim)
        packed = packed.permute(2, 1, 0, 3, 4).reshape(
            self.world_size * local, batch, per_rank, dim,
        )
        received = self._exchange(
            packed, (local,) * self.world_size, self.lengths,
        )
        return received.permute(1, 0, 2, 3)

    def heads_to_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, h, D] -> [B, Llocal, h*world, D], inverse exchange."""
        if x.ndim != 4 or x.shape[1] != self.total_length or x.shape[2] <= 0:
            raise ValueError('context head input must have shape [B, total_length, h, D]')
        if self.world_size == 1:
            return x
        batch, _, heads, dim = x.shape
        received = self._exchange(
            x.permute(1, 0, 2, 3), self.lengths,
            (self.local_length,) * self.world_size,
        )
        return received.reshape(self.world_size, self.local_length, batch, heads, dim).permute(
            2, 1, 0, 3, 4,
        ).reshape(batch, self.local_length, heads * self.world_size, dim)

    def gather_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Gather small [B, Llocal, ...] features; backward SUMs all consumers.

        The replicated send buffer is bounded by world*Llocal, not padded to
        world*max(lengths). Do not use this operation for full HC activations.
        """
        self._check_sequence(x)
        if self.world_size == 1:
            return x
        rows = x.transpose(0, 1)
        packed = rows.unsqueeze(0).expand(self.world_size, *rows.shape).reshape(
            self.world_size * self.local_length, *rows.shape[1:],
        )
        received = self._exchange(
            packed, (self.local_length,) * self.world_size, self.lengths,
        )
        # expand's backward adds the exchanged gradients from every consumer.
        return received.transpose(0, 1)

    def gather_sequence_no_grad(self, x: torch.Tensor) -> torch.Tensor:
        """Explicit detached gather for nondifferentiable index selection."""
        with torch.no_grad():
            return self.gather_sequence(x.detach())

    def halo(self, x: torch.Tensor, width: int) -> torch.Tensor:
        """Prepend preceding ``width`` tokens (zeros at global sequence start).

        Only a predecessor tail is communicated. Rank zero retains the empty
        receive in its graph so its backward still receives the tail gradient
        from rank one; the last rank participates with an empty forward send.
        """
        self._check_sequence(x)
        if type(width) is not int or width < 0 or width > min(self.lengths):
            raise ValueError('halo width must be between zero and min(context lengths)')
        if width == 0:
            return x
        if self.world_size == 1:
            return torch.cat((x.new_zeros((x.shape[0], width, *x.shape[2:])), x), dim=1)
        send_sizes = tuple(width if r == self.rank + 1 else 0 for r in range(self.world_size))
        recv_sizes = tuple(width if r == self.rank - 1 else 0 for r in range(self.world_size))
        tail = x[:, -width:] if self.rank + 1 < self.world_size else x[:, :0]
        incoming = self._exchange(tail.transpose(0, 1), send_sizes, recv_sizes).transpose(0, 1)
        if self.rank == 0:
            zeros = x.new_zeros((x.shape[0], width, *x.shape[2:]))
            return torch.cat((zeros, incoming, x), dim=1)
        return torch.cat((incoming, x), dim=1)
