"""Opt-in exact training decode and bounded active-expert H2D lookahead.

The decoder preserves the reference FP32 scale product, BF16 rounding (including
signed zero), then FP32 GEMM storage. It does not change projection arithmetic.
A forward owns at most two packed chunks; one worker validates/copies only the
next active experts, with a single pinned allocation and H2D copy per chunk.
No decoded matrix or full expert table is retained across projections.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch

_ACTIVE = ContextVar("training_expert_prefetch", default=None)
_DECODE = None
_PARTS = ("gate_proj", "up_proj", "down_proj")


def enabled(checkpoint, device, dtype):
    if not (getattr(checkpoint, "training_expert_stream", False)
            and getattr(checkpoint, "fp32_accumulation", False)
            and torch.device(device).type == "cuda" and dtype == torch.bfloat16):
        return False
    # Do not bypass another candidate's BF16 admission by presenting FP32 W.
    from .native_mid_lora_frozen_tensorcore import current_admission
    return current_admission() is None


def decode_bf16_fp32(weight, blocks, global_scale, shape):
    """Contiguous FP32 with exactly the reference BF16 weight values/strides."""
    global _DECODE, tl
    if weight.device.type != "cuda":
        from .native_ple_checkpoint import _E2M1
        codes = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(shape)
        values = torch.tensor(_E2M1, dtype=torch.float32)[codes.long()]
        scales = blocks.float() * global_scale.float().reshape(())
        values.reshape(shape[0], -1, 16).mul_(scales.unsqueeze(-1))
        return values.bfloat16().float()
    if _DECODE is None:
        import triton
        import triton.language as tl

        @triton.jit
        def decode(P, S, G, O, N: tl.constexpr, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            packed = tl.load(P + i // 2, i < N, 0).to(tl.uint32)
            code = (packed >> ((i % 2) * 4)) & 15
            magnitude = code & 7
            value = tl.where(magnitude < 4, magnitude.to(tl.float32) * 0.5,
                             tl.where(magnitude == 4, 2.0,
                                      tl.where(magnitude == 5, 3.0,
                                               tl.where(magnitude == 6, 4.0, 6.0))))
            bits = value.to(tl.uint32, bitcast=True) | ((code >> 3) << 31)
            value = bits.to(tl.float32, bitcast=True)
            scale = tl.load(S + i // 16, i < N, 1.0).to(tl.float32)
            scale = scale * tl.load(G).to(tl.float32)
            rounded = (value * scale).to(tl.bfloat16, fp_downcast_rounding="rtne")
            tl.store(O + i, rounded.to(tl.float32), i < N)
        _DECODE = decode
    output = torch.empty(shape, dtype=torch.float32, device=weight.device)
    count = math.prod(shape)
    _DECODE[((count + 255) // 256,)](
        weight, blocks, global_scale, output, count, 256, enable_fp_fusion=False)
    return output


def prefetched_tensors(checkpoint, prefix, device):
    active = _ACTIVE.get()
    if active is None or active[0] is not checkpoint or active[1] != device:
        return None
    chunk = active[2]
    tensors = chunk.tensors.get(prefix)
    if tensors is None:
        return None
    stream = torch.cuda.current_stream(device)
    stream.wait_event(chunk.ready)
    chunk.storage.record_stream(stream)
    return tensors


class _Chunk:
    def __init__(self, checkpoint, plan, device, copy_stream):
        self.host = self.storage = self.ready = None
        self.tensors = {}
        # One byte buffer, with aligned typed views: no per-tensor H2D calls.
        layout, size = [], 0
        for prefix in plan:
            checkpoint.validate_linear(prefix)
            contract = checkpoint._validated_linears[prefix]
            for name in contract[2]:
                entry = checkpoint._entries[name][1]
                size = (size + 255) // 256 * 256
                nbytes = entry["data_offsets"][1] - entry["data_offsets"][0]
                layout.append((prefix, name, size, nbytes))
                size += nbytes
        try:
            self.host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            specs = []
            for prefix, name, offset, nbytes in layout:
                tensor = checkpoint.read(name)
                self.host[offset:offset + nbytes].copy_(tensor.reshape(-1).view(torch.uint8))
                specs.append((prefix, offset, nbytes, tensor.dtype, tensor.shape))
            with torch.cuda.device(device), torch.cuda.stream(copy_stream):
                self.storage = self.host.to(device=device, non_blocking=True)
                for prefix, offset, nbytes, dtype, shape in specs:
                    view = self.storage[offset:offset + nbytes].view(dtype).reshape(shape)
                    self.tensors.setdefault(prefix, []).append(view)
                self.tensors = {key: tuple(value) for key, value in self.tensors.items()}
                self.ready = torch.cuda.Event()
                self.ready.record(copy_stream)
        except BaseException:
            # A failed event creation can follow an already queued async copy.
            copy_stream.synchronize()
            raise

    def release(self):
        if self.ready is not None:
            self.ready.synchronize()
        self.tensors.clear()
        self.storage = self.host = None


def _plans(checkpoint, root, active, device):
    cap = checkpoint.training_expert_stream_bytes
    current, experts, size = [], [], 0
    for expert in active:
        names = [f"{root}.{expert}.{part}" for part in _PARTS]
        # Validate every projection (including input_scale) before worker launch.
        for prefix in names:
            checkpoint.validate_linear(prefix)
        if checkpoint._packed_device == device:
            names = [name for name in names if name not in checkpoint._packed_cache]
        def append_size(start):
            for prefix in names:
                for name in checkpoint._validated_linears[prefix][2]:
                    entry = checkpoint._entries[name][1]
                    start = (start + 255) // 256 * 256
                    start += entry["data_offsets"][1] - entry["data_offsets"][0]
            return start
        alone = append_size(0)
        if alone > cap:
            raise ValueError("training_expert_stream_bytes cannot fit one active expert")
        combined = append_size(size)
        if experts and combined > cap:
            yield tuple(experts), tuple(current)
            current, experts, size = [], [], 0
            combined = alone
        current.extend(names)
        experts.append(expert)
        size = combined
    if experts:
        yield tuple(experts), tuple(current)


@contextmanager
def active_experts(checkpoint, root, active, device, dtype):
    """Yield expert IDs unchanged; cleanup joins worker and in-flight transfers.

    Each chunk's compute completion is waited before its storage is retired.
    The next chunk's CPU packing/H2D runs concurrently; this bounds live GPU
    allocations even when host enqueue substantially outruns GPU execution.
    """
    if not enabled(checkpoint, device, dtype) or not active:
        yield iter(active)
        return
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Training expert stream does not support CUDA graph capture")
    plans = iter(_plans(checkpoint, root, active, device))
    copy_stream = torch.cuda.Stream(device=device)
    compute_stream = torch.cuda.current_stream(device)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="expert-packed")
    current = future = token = None

    def submit(plan):
        experts, prefixes = plan
        return experts, pool.submit(_Chunk, checkpoint, prefixes, device, copy_stream)

    def iterate():
        nonlocal current, future, token
        next_plan = next(plans, None)
        if next_plan is None:
            return
        experts, future = submit(next_plan)
        while future is not None:
            current = future.result()
            future = None
            following = next(plans, None)
            next_experts = None
            if following is not None:
                next_experts, future = submit(following)
            token = _ACTIVE.set((checkpoint, device, current))
            try:
                for expert in experts:
                    yield expert
            finally:
                _ACTIVE.reset(token)
                token = None
                # Record after all consumers, including exceptional partial work.
                done = torch.cuda.Event()
                done.record(compute_stream)
                done.synchronize()
                current.release()
                current = None
            experts = next_experts

    iterator = iterate()
    try:
        yield iterator
    finally:
        try:
            iterator.close()
        finally:
            try:
                if current is not None:
                    compute_stream.synchronize()
                    current.release()
            finally:
                try:
                    if future is not None:
                        # Drain even if a current-chunk cleanup raised.
                        future.result().release()
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
