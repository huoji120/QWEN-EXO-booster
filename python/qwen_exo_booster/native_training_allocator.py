"""Opt-in allocator reclamation at an idle, graph-free training boundary.

This releases only unused CUDA allocator blocks, never model/weight caches.
The caller must have released the previous input, autograd graph and gradients.
Reserved minus allocated is a trigger, not a promise of reclaimable bytes: split
blocks and persistent allocations can keep segments resident. GPU acceptance
must use the measured before/after counters, not the threshold alone.
"""
from __future__ import annotations

import gc
import time


def allocator_reclaim_threshold(mib):
    """Validate the performance-only CLI setting; zero makes it a strict no-op."""
    if type(mib) is not int or mib < 0:
        raise ValueError('training_allocator_reclaim_mib_requires_nonnegative_integer')
    return mib << 20


def verification_allocator_precondition_bytes(args):
    """Allow synthetic cached-block preconditioning only in isolated update gates."""
    mib = getattr(args, 'verification_allocator_precondition_mib', 0)
    if type(mib) is not int or mib < 0:
        raise ValueError('verification_allocator_precondition_mib_requires_nonnegative_integer')
    if mib and (args.mode != 'train' or getattr(args, 'verify_one_update', False) is not True
                or getattr(args, 'export_numerics', False) is not True
                or type(args.steps) is not int or args.steps != 1):
        raise ValueError('verification_allocator_precondition_requires_isolated_one_update_export')
    return mib << 20


def reclaim_training_allocator(cuda, device, threshold_bytes, *, world, admit, executing=False):
    """Admit local failures on every rank before any rank prepares the next input.

    ``cuda`` is torch.cuda in production. Injecting it permits CPU policy-boundary
    tests without pretending that a fake allocator proves real CUDA reclamation.
    Disabled mode performs no allocator reads, synchronization, GC or collective.
    An enabled boundary always participates in admission, including below-threshold
    ranks, so a failing peer cannot strand another rank in the next forward.
    """
    if type(threshold_bytes) is int and threshold_bytes == 0:
        return None
    report, error = None, None
    started = time.monotonic()
    try:
        if type(threshold_bytes) is not int or threshold_bytes < 0:
            raise ValueError('training_allocator_reclaim_invalid_threshold_bytes')
        if executing or cuda.is_current_stream_capturing():
            raise ValueError('training_allocator_reclaim_requires_idle_uncaptured_boundary')
        allocated = cuda.memory_allocated(device)
        reserved = cuda.memory_reserved(device)
        inactive = max(0, reserved - allocated)
        attempted = inactive >= threshold_bytes
        allocated_after, reserved_after = allocated, reserved
        if attempted:
            cuda.synchronize(device)
            # Collect only after crossing the threshold, never every step. This
            # frees unreachable checkpoint-context cycles before empty_cache;
            # live tensors (including frozen caches and Adam state) stay owned.
            gc.collect()
            cuda.empty_cache()
            cuda.synchronize(device)
            allocated_after = cuda.memory_allocated(device)
            reserved_after = cuda.memory_reserved(device)
        report = {
            'threshold_bytes': threshold_bytes, 'attempted': attempted,
            'allocated_before_bytes': allocated, 'reserved_before_bytes': reserved,
            'inactive_before_bytes': inactive,
            'allocated_after_bytes': allocated_after, 'reserved_after_bytes': reserved_after,
            'reclaimed_reserved_bytes': max(0, reserved - reserved_after),
            'cleanup_seconds': time.monotonic() - started,
        }
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, world, 'training_allocator_reclaim')
    return report
