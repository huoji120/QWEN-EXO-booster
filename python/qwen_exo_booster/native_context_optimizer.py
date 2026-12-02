"""CP4 replicated adapters with canonical ZeRO-1 Adam ownership.

Only gradients and updated parameters communicate here. AdamW construction,
state restoration, clipping and checkpoint publication remain the native
checkpoint/trainer's responsibility. Reductions SUM token-partition objectives;
they never average gradients by context-parallel world size.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import re

import torch
import torch.distributed as dist

from qwen_exo_booster.native_pipeline_communication import admit, metadata_all

_PARAMETER = re.compile(r"^model\.layers\.(\d+)\..+\.lora_[AB]$")
_ROUTED = re.compile(r"^model\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.lora_[AB]$")


def _owner(name):
    match = _PARAMETER.fullmatch(name)
    if match is None or not 16 <= int(match[1]) <= 47:
        raise ValueError(f"context_optimizer_invalid_canonical_name: {name}")
    return ((int(match[1]) - 16) // 4) % 4


def _named(allparams):
    pairs = list(allparams.items() if hasattr(allparams, 'items') else allparams)
    result = OrderedDict(pairs)
    if len(result) != len(pairs) or len({id(value) for value in result.values()}) != len(result):
        raise ValueError('context_optimizer_duplicate_parameter')
    devices = set()
    for name, parameter in result.items():
        _owner(name)
        if (not isinstance(parameter, torch.Tensor) or not parameter.requires_grad
                or parameter.dtype != torch.float32 or not parameter.is_contiguous()
                or parameter.numel() == 0):
            raise ValueError(f'context_optimizer_requires_contiguous_fp32_parameter: {name}')
        devices.add(parameter.device)
    if len(devices) > 1:
        raise ValueError('context_optimizer_requires_one_local_device')
    return result


def owned_parameters(allparams, rank):
    """Preserve canonical order; cycle four-layer blocks across the four owners."""
    if type(rank) is not int or not 0 <= rank < 4:
        raise ValueError('context_optimizer_requires_cp4_rank')
    return OrderedDict((name, parameter) for name, parameter in _named(allparams).items()
                       if _owner(name) == rank)


@dataclass
class GradientReduction:
    owned_active: frozenset[str]
    owned_inactive: frozenset[str]
    global_active_count: int
    # Grad views also retain storage; explicit ownership makes lifetime unambiguous.
    buffers: tuple[torch.Tensor, ...]


def _topology(group):
    if not dist.is_initialized() or dist.get_world_size(group) != 4 or dist.get_world_size() != 4:
        raise ValueError('context_optimizer_requires_initialized_cp4')
    rank = dist.get_rank(group)
    if rank != dist.get_rank() or str(dist.get_backend()) != 'gloo':
        raise ValueError('context_optimizer_requires_world_ordered_group_and_gloo_control')
    return rank


def _capacity(bucket_mib):
    if (type(bucket_mib) not in (int, float) or not math.isfinite(bucket_mib)
            or not 0 < bucket_mib <= 32):
        raise ValueError('context_optimizer_bucket_mib_must_be_in_0_32')
    elements = int(bucket_mib * 1024 * 1024) // 4
    if elements < 1:
        raise ValueError('context_optimizer_bucket_too_small')
    return elements


def _buckets(parameters, names, capacity):
    bucket, size = [], 0
    for name in names:
        count = parameters[name].numel()
        if count > capacity:
            raise ValueError(f'context_optimizer_parameter_exceeds_bucket: {name}')
        if bucket and size + count > capacity:
            yield bucket, size
            bucket, size = [], 0
        bucket.append((name, size, count))
        size += count
    if bucket:
        yield bucket, size


def _synchronize(parameters):
    if parameters:
        device = next(iter(parameters.values())).device
        if device.type == 'cuda':
            torch.cuda.synchronize(device)


def _agree(parameters, capacity, optional=()):
    descriptor = {'parameters': [(name, list(value.shape)) for name, value in parameters.items()],
                  'optional': sorted(optional), 'bucket_elements': capacity}
    digest = hashlib.sha256(json.dumps(descriptor, separators=(',', ':')).encode()).hexdigest()
    if len(set(metadata_all(digest, 4))) != 1:
        raise ValueError('context_optimizer_replica_contract_mismatch')


def _prepare(parameters, specifications, *, gradients):
    result = []
    device = next(iter(parameters.values())).device if parameters else torch.device('cpu')
    for segments, size in specifications:
        buffer = torch.empty(size, dtype=torch.float32, device=device)
        for name, offset, count in segments:
            value = parameters[name].grad if gradients else parameters[name].detach()
            target = buffer.narrow(0, offset, count)
            if value is None:
                target.zero_()
            else:
                target.copy_(value.reshape(-1))
        result.append((buffer, segments))
    _synchronize(parameters)
    return result


def reduce_gradients(model, layout, *, group=None, bucket_mib=32):
    """Union route activity, SUM gradients to owners, release non-owner grads.

    model exposes full ordered named_adapter_tensors(), active_parameter_names()
    and optional_parameter_names(). A globally inactive routed leaf retains None,
    not an allocated zero gradient, so native Adam ages remain unchanged.
    Accumulate ranks in descending order, matching the independent reference's
    ascending forward partitions and reverse autograd leaf accumulation. A
    collective SUM may reassociate FP32 additions differently for each owner.
    """
    group = layout.group if group is None else group
    parameters = active = optional = capacity = rank = None
    error = None
    try:
        rank = _topology(group)
        if layout.world_size != 4 or layout.rank != rank:
            raise ValueError('context_optimizer_layout_mismatch')
        parameters = _named(model.named_adapter_tensors())
        capacity = _capacity(bucket_mib)
        active = set(model.active_parameter_names())
        optional = set(model.optional_parameter_names())
        if (optional != {name for name in parameters if _ROUTED.fullmatch(name)}
                or not active <= parameters.keys() or not parameters.keys() - optional <= active):
            raise ValueError('context_optimizer_invalid_local_activity')
        finite = None
        for name, parameter in parameters.items():
            gradient = parameter.grad
            if (gradient is not None) != (name in active):
                raise ValueError(f'context_optimizer_gradient_activity_mismatch: {name}')
            if gradient is not None:
                if gradient.is_sparse or gradient.dtype != torch.float32 or gradient.shape != parameter.shape:
                    raise ValueError(f'context_optimizer_invalid_local_gradient: {name}')
                flag = torch.isfinite(gradient).all()
                finite = flag if finite is None else finite & flag
        if finite is not None and not bool(finite):
            raise FloatingPointError('context_optimizer_nonfinite_local_gradient')
        # Validate size before activity exchange or any mutation.
        list(_buckets(parameters, parameters, capacity))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, 4, 'context_gradient_admission')
    _agree(parameters, capacity, optional)
    activity = metadata_all(bytes(name in active for name in parameters), 4)
    if any(len(value) != len(parameters) for value in activity):
        raise ValueError('context_optimizer_activity_vector_mismatch')
    global_active = frozenset(name for index, name in enumerate(parameters)
                              if any(value[index] for value in activity))
    owned = owned_parameters(parameters, rank)
    retained = []
    for owner in range(4):
        names = [name for name in parameters if _owner(name) == owner and name in global_active]
        prepared = scratch = None
        error = None
        try:
            prepared = _prepare(parameters, _buckets(parameters, names, capacity), gradients=True)
            if rank == owner and prepared:
                scratch = torch.empty((4, max(buffer.numel() for buffer, _ in prepared)),
                                      dtype=torch.float32, device=prepared[0][0].device)
                _synchronize(parameters)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, 4, f'context_gradient_owner_{owner}_allocation')
        for buffer, segments in prepared:
            gathered = [row[:buffer.numel()] for row in scratch] if rank == owner else None
            dist.gather(buffer, gather_list=gathered, dst=owner, group=group)
            if rank == owner:
                buffer.copy_(gathered[3])
                for source in (2, 1, 0):
                    buffer.add_(gathered[source])
                retained.append(buffer)
                for name, offset, count in segments:
                    parameters[name].grad = buffer.narrow(0, offset, count).view_as(parameters[name])
            else:
                for name, _, _ in segments:
                    parameters[name].grad = None
            del gathered
        del prepared, scratch
    for name, parameter in parameters.items():
        if name not in owned or name not in global_active:
            parameter.grad = None
    return GradientReduction(frozenset(owned.keys() & global_active),
                             frozenset(owned.keys() - global_active), len(global_active), tuple(retained))


def broadcast_parameters(allparams, group=None, bucket_mib=32):
    """Broadcast every owner's updated leaves, including globally inactive leaves."""
    parameters = capacity = rank = None
    error = None
    try:
        rank = _topology(group)
        parameters = _named(allparams)
        capacity = _capacity(bucket_mib)
        list(_buckets(parameters, parameters, capacity))
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, 4, 'context_parameter_admission')
    _agree(parameters, capacity)
    for owner in range(4):
        names = [name for name in parameters if _owner(name) == owner]
        prepared = None
        error = None
        try:
            if rank == owner:
                prepared = _prepare(parameters, _buckets(parameters, names, capacity), gradients=False)
            else:
                device = next(iter(parameters.values())).device if parameters else torch.device('cpu')
                prepared = [(torch.empty(size, dtype=torch.float32, device=device), segments)
                            for segments, size in _buckets(parameters, names, capacity)]
                _synchronize(parameters)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, 4, f'context_parameter_owner_{owner}_allocation')
        for buffer, segments in prepared:
            dist.broadcast(buffer, src=owner, group=group)
            if rank != owner:
                with torch.no_grad():
                    for name, offset, count in segments:
                        parameters[name].copy_(buffer.narrow(0, offset, count).view_as(parameters[name]))
        del prepared
