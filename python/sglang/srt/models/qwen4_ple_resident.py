"""Compact immutable native PLE banks: FP8 row bytes and exact FP32 scales.

Loading is bounded and authenticated by the native manifest. Lookup has no file,
CPU-row, or host-cache path. It runs outside capture; graph consumers keep their
existing stable BF16 input buffers. A bank may own a contiguous shard interval.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
from pathlib import Path

import torch

_CHUNK_BYTES = 4 * 1024 * 1024


def ple_manifest_identity(manifest) -> dict:
    if (manifest.storage != "fp8_e4m3_rowscale" or not manifest.scale_is_per_row
            or not manifest.external_effective_values or manifest.source_global_scale != 1.0
            or re.fullmatch(r"[0-9a-f]{64}", manifest.manifest_sha256) is None
            or any(re.fullmatch(r"[0-9a-f]{64}", s.sha256) is None for s in manifest.shards)):
        raise ValueError("resident PLE requires a SHA-bound native FP8 row-scale table")
    return {
        "schema": 1,
        "manifest_sha256": manifest.manifest_sha256,
        "storage": manifest.storage,
        "total_rows": manifest.total_rows,
        "embedding_dim": manifest.embedding_dim,
        "rows_per_shard": manifest.shard_size,
        "expected_shards": len(manifest.shards),
        "source_global_scale": 1.0,
        "external_effective_values": True,
    }


class ResidentPLEBank:
    @classmethod
    def from_manifest(cls, manifest, *, device, shard_start=0, shard_end=None,
                      min_free_bytes=8 << 30, mode="gpu"):
        if mode != "gpu":
            raise ValueError("ResidentPLEBank owns GPU shards; remote routing belongs to the sharded store")
        return cls(manifest, device=device, shard_start=shard_start,
                   shard_end=shard_end, min_free_bytes=min_free_bytes)

    def __init__(self, manifest, *, device, shard_start=0, shard_end=None,
                 min_free_bytes=8 << 30):
        self.identity = ple_manifest_identity(manifest)
        self.manifest = manifest
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("resident PLE requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        from sglang.srt.models.qwen4_ple_nvme import _check_disk_gather_capture
        _check_disk_gather_capture(self.device)
        if shard_end is None:
            shard_end = len(manifest.shards)
        if (type(shard_start) is not int or type(shard_end) is not int
                or not 0 <= shard_start <= shard_end <= len(manifest.shards)):
            raise ValueError("invalid resident PLE shard interval")
        if type(min_free_bytes) is not int or min_free_bytes <= 0:
            raise ValueError("resident PLE requires a positive reserved-memory headroom")
        owned = manifest.shards[shard_start:shard_end]
        if any(s.offset < 0 or s.scale_offset < 0 or s.scale_row_bytes != 4
               or s.row_bytes != manifest.embedding_dim for s in owned):
            raise ValueError("resident PLE owned payloads must be fully verified")
        self.owned_shard_range = (shard_start, shard_end)
        self.row_start = min(shard_start * manifest.shard_size, manifest.total_rows)
        self.row_end = owned[-1].row_end if owned else self.row_start
        rows = self.row_end - self.row_start
        self.resident_bytes = rows * (manifest.embedding_dim + 4)
        self._closed = False
        self.raw = self.scales = None
        with torch.cuda.device(self.device):
            required = self.resident_bytes + min_free_bytes + _CHUNK_BYTES
            free, _ = torch.cuda.mem_get_info(self.device)
            # GB10's GPU allocations compete with Linux in the same physical
            # memory. Both budgets must pass, not just the CUDA allocator view.
            if platform.machine().lower() in {"aarch64", "arm64"} and torch.cuda.get_device_capability(self.device) == (12, 1):
                meminfo = Path("/proc/meminfo")
                if not meminfo.is_file():
                    raise RuntimeError("GB10 resident PLE requires Linux MemAvailable headroom evidence")
                available = next((int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()
                                  if line.startswith("MemAvailable:")), None)
                if available is None:
                    raise RuntimeError("GB10 MemAvailable is unavailable")
                # The integrity pass just read these files sequentially. CUDA on
                # GB10 can report physical free memory excluding their reclaimable
                # Linux page cache. Advise away *only* verified, read-only source
                # files about to move to the resident bank, then recheck both
                # budgets; never evict the global cache or bypass the reserve.
                if free < required <= available and hasattr(os, "posix_fadvise"):
                    for shard in owned:
                        with shard.path.open("rb") as stream:
                            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    free, _ = torch.cuda.mem_get_info(self.device)
                free = min(free, available)
            if free < required:
                raise MemoryError(f"resident PLE requires {self.resident_bytes} bank bytes plus "
                                  f"{min_free_bytes} reserve and staging; only {free} available")
            try:
                self.raw = torch.empty((rows, manifest.embedding_dim), dtype=torch.uint8, device=self.device)
                self.scales = torch.empty(rows, dtype=torch.float32, device=self.device)
                for shard in owned:
                    self._load_shard(shard)
                torch.cuda.current_stream(self.device).synchronize()
            except BaseException:
                self.close()
                raise

    def _load_shard(self, shard):
        start = shard.row_start - self.row_start
        end = shard.row_end - self.row_start
        regions = (
            (shard.offset, self.raw[start:end].view(-1)),
            (shard.scale_offset, self.scales[start:end].view(torch.uint8)),
        )
        # Hash the very bytes being uploaded (including header/gaps), not a
        # separate pre-copy file read. No mmap or file handle survives startup.
        digest = hashlib.sha256()
        with shard.path.open("rb") as source:
            position = 0
            while chunk := source.read(_CHUNK_BYTES):
                digest.update(chunk)
                for offset, destination in regions:
                    lo = max(position, offset)
                    hi = min(position + len(chunk), offset + destination.numel())
                    if lo < hi:
                        payload = bytearray(chunk[lo - position:hi - position])
                        host = torch.frombuffer(payload, dtype=torch.uint8)
                        destination[lo - offset:hi - offset].copy_(host, non_blocking=False)
                position += len(chunk)
        if digest.hexdigest() != shard.sha256:
            raise ValueError(f"resident PLE payload SHA256 mismatch: {shard.path.name}")
        if any(offset + destination.numel() > position for offset, destination in regions):
            raise ValueError("resident PLE payload is truncated")

    def lookup(self, ids: torch.Tensor, *, out=None):
        from sglang.srt.models.qwen4_ple_nvme import _check_disk_gather_capture
        from sglang.kernels.ops.qwen4_ple import _qwen4_fp8_e4m3_rowscale_kernel
        import triton
        if self._closed:
            raise RuntimeError("resident PLE bank is closed")
        _check_disk_gather_capture(self.device)
        if ids.device != self.device or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("resident PLE lookup requires integer GPU indices on the bank device")
        shape = (*ids.shape, self.manifest.embedding_dim)
        if out is None:
            out = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        if out.shape != shape or out.device != self.device or out.dtype != torch.bfloat16:
            raise ValueError("invalid resident PLE output buffer")
        flat = ids.reshape(-1)
        if not flat.numel():
            return out
        # Only the validation predicate crosses to the host. Row indices and
        # payload gathering stay on GPU, preserving duplicates and input order.
        if bool(((flat < self.row_start) | (flat >= self.row_end)).any()):
            raise IndexError("resident PLE row is outside this owner's interval")
        decoded = out if out.is_contiguous() else torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        flat = flat.contiguous()
        block_size = triton.next_power_of_2(self.manifest.embedding_dim)
        _qwen4_fp8_e4m3_rowscale_kernel[(flat.numel(),)](
            self.raw, self.scales, decoded, flat.numel(), self.manifest.embedding_dim,
            BLOCK_SIZE=block_size, ids_ptr=flat, row_offset=self.row_start, INDEXED=True,
            num_warps=4 if block_size <= 256 else 8,
        )
        if decoded is not out:
            out.copy_(decoded)
        # Outputs are request-owned, while the immutable bank is leased to
        # the consumer stream until all its queued reads have completed.
        stream = torch.cuda.current_stream(self.device)
        self.raw.record_stream(stream)
        self.scales.record_stream(stream)
        return out

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.raw is not None or self.scales is not None:
            torch.cuda.synchronize(self.device)
        self.raw = self.scales = None
