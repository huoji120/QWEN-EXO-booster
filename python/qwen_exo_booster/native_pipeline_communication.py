"""Shared Gloo admission for concurrent training and checkpoint operations."""

import torch.distributed as dist


def metadata_all(value, world_size):
    values = [None] * world_size
    dist.all_gather_object(values, value)
    return values


def admit(error, world_size, phase):
    errors = metadata_all(error, world_size)
    if any(value is not None for value in errors):
        raise RuntimeError(f'pipeline_{phase}_failed: {errors}')
