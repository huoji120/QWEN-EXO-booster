#!/usr/bin/env python3
"""Read-only CPU PLE raw-cache gate on real snapshot bytes, never live IDs.

Without --authorize-read-benchmark only bounded metadata is inspected. The
native-marker API hashes whole shards and additionally requires an explicit
--max-native-hash-bytes ceiling. Resulting timings are OS-warm-after-validation,
not cold I/O. No model, GPU, weight writes, eviction, or service changes occur.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
MIB = 1024 * 1024
META_LIMIT = 8 * MIB
META_TOTAL_LIMIT = 64 * MIB
NATIVE_SCAN_LIMIT = 64 * 1024 * MIB
ORACLE_LIMIT = 32 * MIB
READ_LIMIT = MIB
WORK_LIMIT = 1024 * MIB
SIZES = (4, 16, 64, 160)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    info = path.stat()
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns,
            "device": info.st_dev, "inode": info.st_ino}


def metadata(path, evidence, header=False):
    with path.open("rb") as source:
        if header:
            prefix = source.read(8)
            require(len(prefix) == 8, f"truncated header: {path}")
            size = struct.unpack("<Q", prefix)[0]
        else:
            size = path.stat().st_size
        require(0 < size <= META_LIMIT, f"metadata exceeds 8 MiB: {path}")
        require(sum(item["bytes"] for item in evidence) + size <= META_TOTAL_LIMIT,
                "aggregate metadata exceeds 64 MiB")
        raw = source.read(size)
        require(len(raw) == size, f"truncated metadata: {path}")
    evidence.append({**identity(path), "bytes": size, "sha256": sha(raw),
                     "scope": "safetensors_header_only" if header else "whole_metadata_file"})
    return json.loads(raw)


def inspect(snapshot, expected_shards, native_hash_budget):
    evidence, files = [], []
    marker_path = snapshot / "native-ple.json"
    if marker_path.exists():
        marker = metadata(marker_path, evidence)
        require(marker.get("schema") == 1, "unsupported native marker schema")
        require(marker.get("num_shards") == expected_shards, "native shard count mismatch")
        descriptors = marker["shards"]
        require(len(descriptors) == expected_shards, "native descriptor count mismatch")
        table_root = Path(marker["root"])
        require(table_root.is_absolute(), "native table root must be absolute")
        table_root = table_root.resolve()
        for item in descriptors:
            path = (table_root / item["file"]).resolve()
            require(path.is_relative_to(table_root), "native shard escapes table root")
            require(path.stat().st_size == item["size"], "native shard size mismatch")
            metadata(path, evidence, header=True)
            files.append({**identity(path), "declared_sha256": item.get("sha256"),
                          "declared_hash_verified": False})
        config = snapshot / "config.json"
        if config.exists():
            metadata(config, evidence)
        total_scan = sum(item["size"] for item in files)
        return {"kind": "native_marker", "metadata": evidence, "files": files,
                "dimensions_declared": {key: marker[key] for key in
                                        ("num_embeddings", "embedding_dim", "rows_per_shard")},
                "from_snapshot_full_hash_scan_bytes": total_scan,
                "benchmark_blocker": (
                    "Existing PLEManifest.from_snapshot hashes every native shard. "
                    "Supply an explicit --max-native-hash-bytes budget covering this scan on an idle host."
                    if total_scan > native_hash_budget else None)}
    index = metadata(snapshot / "model.safetensors.index.json", evidence)
    names = {value for key, value in index["weight_map"].items()
             if ".ngram_embedding.shard_" in key and key.endswith(".weight")}
    require(0 < len(names) <= expected_shards, "missing or excessive checkpoint PLE files")
    for name in sorted(names):
        path = (snapshot / name).resolve()
        require(path.is_relative_to(snapshot), "checkpoint shard escapes snapshot")
        metadata(path, evidence, header=True)
        files.append(identity(path))
    return {"kind": "checkpoint", "metadata": evidence, "files": files,
            "from_snapshot_full_hash_scan_bytes": 0, "benchmark_blocker": None}


def make_patterns(total, size, iterations, seed):
    rng = random.Random(seed)
    require(total >= size * iterations, "table too small for disjoint higher-miss pattern")
    # O(requested IDs), never a permutation/allocation proportional to the table.
    selected = rng.sample(range(total), size * iterations)
    repeated = selected[:size]
    repeated[-1] = repeated[0]  # Duplicate order is part of the exact-byte gate.
    overlap = []
    current = selected[:size]
    for index in range(iterations):
        if index:
            current = current[size // 2:] + selected[index * size:index * size + size // 2]
        overlap.append(current.copy())
    return {"repeated": [repeated.copy() for _ in range(iterations)],
            "overlap": overlap,
            "higher_miss": [selected[i * size:(i + 1) * size] for i in range(iterations)]}


def raw_oracle(manifest, batches):
    """Independent seek/read copies; no PLEFileReader or mmap in this oracle."""
    ids = sorted({row for rows in batches for row in rows})
    width = manifest.shards[0].row_bytes
    with_scale = any(shard.scale_row_bytes for shard in manifest.shards)
    require(len(ids) * (width + 4 * with_scale) <= ORACLE_LIMIT,
            "oracle payload exceeds 32 MiB")
    records, files = {}, {}
    hasher = hashlib.sha256()
    bytes_read = 0
    try:
        for row in ids:
            # Resolve directly from validated geometry, independently of locate_record.
            shard = manifest.shards[row // manifest.shard_size]
            require(shard.row_start <= row < shard.row_end, "invalid oracle row geometry")
            if shard.path not in files:
                files[shard.path] = shard.path.open("rb", buffering=0)
            source = files[shard.path]
            source.seek(shard.offset + (row - shard.row_start) * width)
            raw = source.read(width)
            require(len(raw) == width, "short independent row read")
            bytes_read += len(raw)
            scale = b""
            if with_scale:
                if shard.scale_offset < 0:
                    scale = struct.pack("<f", 1.0)
                else:
                    offset = shard.scale_offset
                    if manifest.scale_is_per_row:
                        offset += (row - shard.row_start) * 4
                    source.seek(offset)
                    scale = source.read(4)
                    require(len(scale) == 4, "short independent scale read")
                    bytes_read += 4
            records[row] = (raw, scale)
            hasher.update(struct.pack("<Q", row))
            hasher.update(raw)
            hasher.update(scale)
    finally:
        for source in files.values():
            source.close()
    return records, {"rows": len(ids), "payload_bytes": sum(len(a) + len(b) for a, b in records.values()),
                     "read_bytes": bytes_read, "max_single_read_bytes": width,
                     "id_then_raw_then_scale_sha256": hasher.hexdigest()}


def check_output(output, rows, oracle):
    raw, scales = output
    width = len(oracle[rows[0]][0])
    scale_width = len(oracle[rows[0]][1])
    require(len(raw) == width * len(rows) and len(scales) == scale_width * len(rows),
            "gather buffer length mismatch")
    for index, row in enumerate(rows):
        expected, scale = oracle[row]
        require(raw[index * width:(index + 1) * width] == expected, "raw row/order mismatch")
        require(scales[index * scale_width:(index + 1) * scale_width] == scale,
                "scale bytes/order mismatch")


def counted_reader_type(base):
    class CountingReader(base):
        """Private benchmark instrumentation, deliberately outside timed passes."""
        record_calls = 0
        inline_rows = 0

        def _read_mmap_record(self, row, with_scale):
            self.record_calls += 1
            return super()._read_mmap_record(row, with_scale)

        def _read_mmap_rows(self, rows, data, scales):
            if not self._raw_cache_limit or len(rows) > 128:
                self.inline_rows += len(rows)
            return super()._read_mmap_rows(rows, data, scales)
    return CountingReader


def run_pass(reader_type, manifest, batches, oracle, cache_bytes, counted=False):
    reader = reader_type(manifest, "mmap", raw_cache_bytes=cache_bytes)
    times, reads = [], []
    digest = hashlib.sha256()
    peak_payload = peak_entries = 0
    try:
        for rows in batches:
            before = getattr(reader, "record_calls", 0) + getattr(reader, "inline_rows", 0)
            start = time.perf_counter_ns()
            output = reader.read_rows(rows)
            times.append(time.perf_counter_ns() - start)
            if counted:
                reads.append(reader.record_calls + reader.inline_rows - before)
            check_output(output, rows, oracle)
            digest.update(output[0])
            digest.update(output[1])
            peak_payload = max(peak_payload, reader._raw_cache_size)
            peak_entries = max(peak_entries, len(reader._raw_cache))
            require(peak_payload <= cache_bytes and peak_entries <= 4096, "cache bound violated")
            del output
        result = {"output_raw_then_scale_sha256": digest.hexdigest(),
                  "peak_cache_payload_bytes": peak_payload, "peak_cache_entries": peak_entries}
        if counted:
            requested = sum(map(len, batches))
            result.update(underlying_mmap_record_calls=reader.record_calls,
                          inline_or_vectorized_logical_rows=reader.inline_rows,
                          logical_source_row_reads=sum(reads), requested_rows=requested,
                          avoided_row_reads=requested - sum(reads),
                          cache_hit_rate=(requested - sum(reads)) / requested,
                          per_gather_source_rows=reads)
        else:
            result.update(read_rows_ns=times, reader_cold_first_ns=times[0],
                          later_median_ns=statistics.median(times[1:]),
                          worst_gather_ns=max(times), total_ns=sum(times))
        return result
    finally:
        reader.close()


def benchmark(args, report):
    require(not report["source"]["benchmark_blocker"], report["source"]["benchmark_blocker"])
    # Keep ordinary package imports CPU-only; no fake modules or fabricated data.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "python"))
    from sglang.srt.models.qwen4_ple_nvme import PLEFileReader, PLEManifest

    validation_start = time.perf_counter_ns()
    manifest = PLEManifest.from_snapshot(args.snapshot, expected_shards=args.expected_shards)
    report["validation"] = {"full_hash_scan_bytes": report["source"]["from_snapshot_full_hash_scan_bytes"],
                            "hash_chunk_max_bytes": 8 * MIB,
                            "duration_ns": time.perf_counter_ns() - validation_start,
                            "timing_state": "OS-warm-after-validation-and-oracle"}
    width = manifest.shards[0].row_bytes
    require(0 < width <= READ_LIMIT, "row size exceeds 1 MiB")
    require(all(shard.row_bytes == width for shard in manifest.shards), "inconsistent row widths")
    row_size = width + 4 * any(shard.scale_row_bytes for shard in manifest.shards)
    # Three timed and two instrumented traversals, plus independent oracle copies.
    require(sum(SIZES) * args.iterations * 3 * row_size * 6 <= WORK_LIMIT,
            "planned logical row payload exceeds 1 GiB; reduce --iterations")
    report["dimensions"] = {"rows": manifest.total_rows, "embedding_dim": manifest.embedding_dim,
                            "row_bytes": width, "storage": manifest.storage,
                            "scale_is_per_row": manifest.scale_is_per_row,
                            "source_global_scale": manifest.source_global_scale}
    report["effective_cache_capacity_rows"] = min(4096, args.cache_bytes // row_size)
    report["manifest_validated"] = True
    if report["source"]["kind"] == "native_marker":
        for item in report["source"]["files"]:
            item["declared_hash_verified"] = True
    counter_type = counted_reader_type(PLEFileReader)
    report["cases"] = []
    for size in SIZES:
        for name, batches in make_patterns(manifest.total_rows, size, args.iterations,
                                          args.seed + size).items():
            oracle, oracle_info = raw_oracle(manifest, batches)
            case = {"gather_size": size, "pattern": name, "oracle": oracle_info,
                    "cache_bypass_control": size > 128, "timings": {}}
            for label, budget in (("B_before", 0), ("C_cache", args.cache_bytes), ("B_after", 0)):
                case["timings"][label] = run_pass(PLEFileReader, manifest, batches, oracle, budget)
            case["counts"] = {
                label: run_pass(counter_type, manifest, batches, oracle, budget, counted=True)
                for label, budget in (("B", 0), ("C", args.cache_bytes))}
            hashes = {item["output_raw_then_scale_sha256"] for item in
                      [*case["timings"].values(), *case["counts"].values()]}
            require(len(hashes) == 1, "baseline/candidate output hash mismatch")
            candidate = case["timings"]["C_cache"]
            misses = case["counts"]["C"]["per_gather_source_rows"]
            miss_times = [ns for ns, count in zip(candidate["read_rows_ns"], misses) if count]
            full_miss = [ns for ns, count in zip(candidate["read_rows_ns"], misses) if count == size]
            case["candidate_worst_gather_with_misses_ns"] = max(miss_times, default=None)
            case["candidate_worst_all_miss_gather_ns"] = max(full_miss, default=None)
            case["later_speedup_vs_B_before"] = (case["timings"]["B_before"]["later_median_ns"] /
                                                  candidate["later_median_ns"])
            case["later_speedup_vs_B_after"] = (case["timings"]["B_after"]["later_median_ns"] /
                                                 candidate["later_median_ns"])
            report["cases"].append(case)
            del oracle
    report["passed"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside source and snapshot")
    parser.add_argument("--authorize-read-benchmark", action="store_true")
    parser.add_argument("--max-native-hash-bytes", type=int, default=0,
                        help="Explicit one-time native full-shard validation budget, at most 64 GiB")
    parser.add_argument("--seed", type=int, default=7379)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--cache-bytes", type=int, default=8 * MIB)
    args = parser.parse_args()
    args.snapshot, args.output = args.snapshot.resolve(), args.output.resolve()
    require(1 <= args.expected_shards <= 256, "expected shards must be in [1, 256]")
    require(4 <= args.iterations <= 128, "iterations must be in [4, 128]")
    require(0 < args.cache_bytes <= 8 * MIB, "cache payload must be in (0, 8 MiB]")
    require(0 <= args.max_native_hash_bytes <= NATIVE_SCAN_LIMIT,
            "native hash budget must be in [0, 64 GiB]")
    require(not args.output.is_relative_to(ROOT) and not args.output.is_relative_to(args.snapshot),
            "output must be outside source and snapshot")
    require(not args.output.exists(), "output already exists; choose a new evidence path")
    report = {"schema": 1, "mode": "benchmark" if args.authorize_read_benchmark else "inspection",
              "passed": None, "seed": args.seed, "iterations": args.iterations,
              "cache_bytes": args.cache_bytes, "snapshot": str(args.snapshot),
              "script_sha256": sha(Path(__file__).read_bytes()),
              "reader_source_sha256": sha((ROOT / "python/sglang/srt/models/qwen4_ple_nvme.py").read_bytes()),
              "limits": {"metadata_file_bytes": META_LIMIT, "aggregate_metadata_bytes": META_TOTAL_LIMIT,
                         "native_full_hash_scan_bytes": args.max_native_hash_bytes,
                         "oracle_payload_bytes": ORACLE_LIMIT,
                         "row_read_bytes": READ_LIMIT, "logical_work_bytes": WORK_LIMIT,
                         "cache_entries": 4096},
              "limitations": [
                  "Synthetic seeded IDs only; no production user IDs or traffic captured.",
                  "Native-marker validation scans all declared shards once only when explicitly budgeted; it warms OS cache.",
                  "Oracle copies precede timing and warm OS pages. Cold first means empty reader/cache, NOT cold disk.",
                  "B/C/B uses identical requests and fresh readers. No drop_caches, eviction, or full-table pinning.",
                  "Complete read_rows only is timed; verification and separate instrumented traversals are excluded.",
                  "_read_mmap_record calls count cache misses only; baseline/control logical row reads are separately reported.",
                  "Logical row reads/avoidance are not physical I/O, page-fault, or syscall counts.",
                  "Payload bounds exclude Python object overhead/import memory and virtual mmap address space.",
                  "OS-warm CPU results do not establish cold production I/O or end-to-end model speedup."]}
    status = 0
    output_safe = True
    try:
        report["source"] = inspect(args.snapshot, args.expected_shards, args.max_native_hash_bytes)
        table_paths = [Path(item["path"]) for item in report["source"]["files"]]
        output_safe = all(not args.output.is_relative_to(path.parent) for path in table_paths)
        require(output_safe, "output must be outside all table shard directories")
        evidence = report["source"]["files"] + report["source"]["metadata"]
        before = {Path(item["path"]): {key: item[key] for key in
                  ("path", "size", "mtime_ns", "device", "inode")} for item in evidence}
        if args.authorize_read_benchmark:
            benchmark(args, report)
        require(all(identity(path) == value for path, value in before.items()),
                "source file identity changed during inspection/benchmark")
        report["source_stat_stable"] = True
    except Exception as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        status = 1
    require(output_safe, "refusing even an error report inside table shard directories")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print(json.dumps({"output": str(args.output), "mode": report["mode"],
                      "passed": report["passed"], "error": report.get("error")}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
