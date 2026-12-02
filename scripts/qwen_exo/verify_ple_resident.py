#!/usr/bin/env python3
"""Explicit isolated actual-table parity gate; never loads a language model.

Requires authorization for full-shard hash reads and GPU bank allocation. Uses
seeded synthetic IDs only. Prints identities/counts, never weights or row IDs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


@contextmanager
def placement_environment(placement, reserve, sha, remote):
    changes = {
        "QWEN_EXO_PLE_PLACEMENT": placement,
        "QWEN_EXO_PLE_GPU_MIN_FREE_BYTES": str(reserve),
        "QWEN_EXO_PLE_MANIFEST_SHA256": sha,
        "QWEN_EXO_PLE_SHARDED_CONFIG": remote or "",
        "QWEN_EXO_PLE_RAW_CACHE_BYTES": "0",
        "QWEN_EXO_PLE_MMAP_ADVICE": "normal",
    }
    previous = {key: os.environ.get(key) for key in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--placement", choices=("gpu", "sharded"), required=True)
    parser.add_argument("--sharded-config")
    parser.add_argument("--min-free-bytes", type=int, default=8 << 30)
    parser.add_argument("--max-native-hash-bytes", type=int, required=True)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7379)
    parser.add_argument("--authorize-isolated-gpu", action="store_true")
    args = parser.parse_args()
    if not args.authorize_isolated_gpu:
        parser.error("requires --authorize-isolated-gpu on an idle isolated host")
    if not 16 <= args.rows <= 65536 or args.min_free_bytes <= 0:
        parser.error("rows must be 16..65536 and memory reserve positive")
    marker_bytes = (args.snapshot / "native-ple.json").read_bytes()
    sha = hashlib.sha256(marker_bytes).hexdigest()
    if sha != args.manifest_sha256.lower():
        raise ValueError("manifest pin mismatch")
    marker = json.loads(marker_bytes)
    scan_bytes = sum(item["size"] for item in marker["shards"])
    # Oracle validation plus facade validation, and GPU startup hashes the
    # exact uploaded stream once more. Account for all complete scans.
    scan_multiplier = 3 if args.placement == "gpu" else 1
    if scan_bytes * scan_multiplier > args.max_native_hash_bytes:
        raise ValueError("explicit native hash-read budget is insufficient")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    import torch
    from sglang.srt.models.qwen4_ple_nvme import NVMePLEEmbedding, PLEFileReader, PLEManifest
    from sglang.srt.models.qwen4_ple_resident import ple_manifest_identity

    device = torch.device("cuda", torch.cuda.current_device())
    manifest = PLEManifest.from_snapshot(
        args.snapshot, expected_shards=marker["num_shards"], expected_manifest_sha256=sha
    )
    ple_manifest_identity(manifest)
    reader = PLEFileReader(manifest, "mmap")
    table = None
    checked = 0
    raw_checked = 0
    lookup_ms = []
    torch.cuda.reset_peak_memory_stats(device)
    rng = random.Random(args.seed)

    def oracle(rows):
        raw, scales = reader.read_rows(rows)
        if not rows:
            return torch.empty((0, manifest.embedding_dim), dtype=torch.bfloat16), raw, scales
        values = torch.frombuffer(raw, dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(-1, manifest.embedding_dim)
        scale = torch.frombuffer(scales, dtype=torch.float32).reshape(-1, 1)
        return (values.float() * scale).to(torch.bfloat16), raw, scales

    def compare(actual, expected):
        nonlocal checked
        actual = actual.detach().cpu().reshape_as(expected)
        nan = torch.isnan(expected)
        if not torch.equal(torch.isnan(actual), nan):
            raise AssertionError("PLE NaN classification mismatch")
        if not torch.equal(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan]):
            raise AssertionError("PLE finite/infinite/signed-zero BF16 bits mismatch")
        checked += expected.shape[0]

    try:
        with placement_environment(args.placement, args.min_free_bytes, sha, args.sharded_config):
            table = NVMePLEEmbedding(
                args.snapshot, num_embeddings=manifest.total_rows,
                embedding_dim=manifest.embedding_dim, expected_shards=len(manifest.shards),
            )
        boundaries = [value for shard in manifest.shards for value in (shard.row_start, shard.row_end - 1)]
        random_rows = [rng.randrange(manifest.total_rows) for _ in range(args.rows)]
        random_rows[-8:] = random_rows[:8]
        rng.shuffle(random_rows)
        cases = [[], [manifest.total_rows - 1, 0, 0], boundaries[::-1], random_rows,
                 random_rows[:1023], random_rows[:1024], random_rows[:1025]]
        for rows in cases:
            expected, raw, scales = oracle(rows)
            ids = torch.tensor(rows, dtype=torch.int64, device=device)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            actual = table(ids)
            torch.cuda.synchronize(device)
            lookup_ms.append({"rows": len(rows), "completed_wall_ms": (time.perf_counter() - started) * 1000})
            compare(actual, expected)
            if rows:
                # A deliberately strided destination exercises the fallback
                # without moving the resident table or reading it on the CPU.
                backing = torch.empty((len(rows), manifest.embedding_dim * 2), device=device, dtype=torch.bfloat16)
                destination = backing[:, ::2]
                compare(table.finish_gather(table.start_gather(ids), device, out=destination), expected)
                if args.placement == "gpu":
                    actual_raw = table.bank.raw.index_select(0, ids).cpu().numpy().tobytes()
                    actual_scales = table.bank.scales.index_select(0, ids).view(torch.uint8).cpu().numpy().tobytes()
                    if actual_raw != raw or actual_scales != scales:
                        raise AssertionError("resident FP8/scale byte preservation mismatch")
                    raw_checked += len(rows)
        first_rows, second_rows = random_rows[:16], random_rows[-16:]
        ids = torch.tensor(first_rows, dtype=torch.int64, device=device)
        first = table.start_gather(ids)
        ids.copy_(torch.tensor(second_rows, device=device))
        second = table.start_gather(ids)
        streams = [torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)]
        second_result = table.finish_gather(second, device, stream=streams[1])
        first_result = table.finish_gather(first, device, stream=streams[0])
        torch.cuda.synchronize(device)
        compare(second_result, oracle(second_rows)[0])
        compare(first_result, oracle(first_rows)[0])
        shaped_ids = torch.tensor(first_rows, dtype=torch.int64, device=device).view(4, 4)
        compare(table(shaped_ids), oracle(first_rows)[0])
        # Storage lookup stays outside capture. Only the consumer is captured;
        # subsequent preparation must change its contents, never its address.
        stable = torch.empty((16, manifest.embedding_dim), device=device, dtype=torch.bfloat16)
        consumed = torch.empty_like(stable)
        first_ids = torch.tensor(first_rows, dtype=torch.int64, device=device)
        table.finish_gather(table.start_gather(first_ids), device, out=stable)
        torch.cuda.synchronize(device)
        address = stable.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            consumed.copy_(stable)
        graph.replay()
        compare(consumed, oracle(first_rows)[0])
        second_ids = torch.tensor(second_rows, dtype=torch.int64, device=device)
        table.finish_gather(table.start_gather(second_ids), device, out=stable)
        if stable.data_ptr() != address:
            raise AssertionError("PLE graph staging address changed")
        graph.replay()
        compare(consumed, oracle(second_rows)[0])
        print(json.dumps({"status": "passed", "identity": ple_manifest_identity(manifest),
                          "placement": args.placement, "seed": args.seed,
                          "bf16_rows_checked": checked, "raw_scale_rows_checked": raw_checked,
                          "full_hash_scan_bytes": scan_bytes * scan_multiplier,
                          "lookup_timings": lookup_ms,
                          "timing_scope": "synchronized_component_lookup_excluding_oracle_and_comparison",
                          "cuda_peak_allocated_bytes_including_bank": torch.cuda.max_memory_allocated(device),
                          "cuda_peak_reserved_bytes_including_bank": torch.cuda.max_memory_reserved(device),
                          "reverse_pending": True, "strided_output": True,
                          "stable_graph_consumer": True, "multidimensional_ids": True,
                          "scope": "isolated_actual_table_not_model_quality_or_throughput"}, sort_keys=True))
    finally:
        if table is not None:
            table.close()
        reader.close()


if __name__ == "__main__":
    main()
