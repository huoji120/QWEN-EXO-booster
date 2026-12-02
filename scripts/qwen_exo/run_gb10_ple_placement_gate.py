#!/usr/bin/env python3
"""Name-pinned, finite GB10 actual-PLE evidence gate; never loads a main model.

Run ONLY in the isolated lab container with --network host --hostname $(hostname),
--pid host (idle-PID checks must see the host), and the selected GPU exposed.
Mount original PLE shards read-only at /root/autodl-tmp/qwen38-ple/table and mount
lab/snapshot read-only. Use the same absolute private lab directory on all nodes.
No SSH, deployment, service control, live config writes, or inference requests.

Command contract (P = this script, S = lab/snapshot, H = marker SHA256,
B = explicit authorized hash-read bytes, U2/U4 = dedicated physical GPU UUIDs):
  spark-2: python P full --snapshot S --manifest-sha256 H --gpu-uuid U2 \
             --max-native-hash-bytes B --authorize-isolated-execution
  spark-3: python P prepare --snapshot S --manifest-sha256 H \
             --topology two-owner-cpu --session-dir /private/lab/two \
             --authorize-isolated-execution
Copy generated config.json AND secret.hex privately to the identical path on
spark-2/4; preserve directory0700/file0600 and ownership. Never print the secret.
  spark-2: python P owner --config /private/lab/two/config.json --rank 1 \
             --gpu-uuid U2 --max-native-hash-bytes B --authorize-isolated-execution
  spark-4: python P owner --config /private/lab/two/config.json --rank 2 \
             --gpu-uuid U4 --max-native-hash-bytes B --authorize-isolated-execution
Wait for BOTH owner logs 'resident-loaded-awaiting-model' before starting client:
  spark-3: python P cpu-client --snapshot S --manifest-sha256 H \
             --config /private/lab/two/config.json --max-native-hash-bytes B \
             --authorize-isolated-execution
This CPU-only client proves exact distributed rows, not GPU-facade/model speed.
For GPU-facade proof without touching busy spark-3, prepare on spark-2 with
--topology single-owner-gpu and a NEW session directory; owner rank1 on spark-4
holds all128 shards. Then spark-2 runs gpu-client with that config and --gpu-uuid
U2. All owner commands remain finite and the client closes them after its smoke.
Run stages sequentially: full bank must exit before spark-2 becomes an owner.
Use a fresh session directory/key for each run; no reconnect/retry is performed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import time

ADDRESSES = {"spark-2": "192.168.200.12", "spark-3": "192.168.200.13", "spark-4": "192.168.200.14"}
SOURCE = Path(__file__).resolve().parents[2]


def pin_node(node):
    if os.name != "posix" or socket.gethostname() != node:
        raise ValueError(f"requires exact private host {node}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((ADDRESSES[node], 0))


def marker_at(snapshot, sha):
    raw = (snapshot / "native-ple.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("native marker SHA256 mismatch")
    marker = json.loads(raw)
    if marker["num_shards"] != 128 or len(marker["shards"]) != 128:
        raise ValueError("this gate requires the actual 128-shard table")
    if marker["storage"] != "fp8_e4m3_rowscale":
        raise ValueError("this gate requires native FP8+FP32 row scales")
    if marker["root"] != "/root/autodl-tmp/qwen38-ple/table":
        raise ValueError("actual original table must use the pinned read-only mount")
    return marker


def hash_budget(args, marker, indices, multiplier=1):
    needed = sum(marker["shards"][index]["size"] for index in indices) * multiplier
    if args.max_native_hash_bytes is None or args.max_native_hash_bytes < needed:
        raise ValueError(f"explicit hash-read budget insufficient; requires {needed} bytes")
    return needed


def idle_gpu(uuid, required):
    if not uuid or not uuid.startswith("GPU-"):
        raise ValueError("a physical GPU- UUID is required")
    query = ["nvidia-smi", "-i", uuid]
    resolved = subprocess.run(query + ["--query-gpu=uuid", "--format=csv,noheader,nounits"],
                              check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    if resolved != uuid:
        raise ValueError("dedicated physical GPU UUID did not resolve exactly")
    pids = subprocess.run(query + ["--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True, timeout=15).stdout.strip()
    if pids:
        raise ValueError("GPU is occupied: refusing to share or interrupt any existing process")
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if available < required:
        raise ValueError("GB10 unified host memory cannot fit owned bank plus explicit reserve")
    cgroup_available = None
    for limit_path, used_path in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                                  ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        if Path(limit_path).is_file():
            limit = Path(limit_path).read_text().strip()
            if limit != "max":
                cgroup_available = int(limit) - int(Path(used_path).read_text())
                if cgroup_available < required:
                    raise ValueError("container memory cannot fit owned bank plus explicit reserve")
            break
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return {"gpu_uuid": uuid, "host_available_bytes": available, "cgroup_available_bytes": cgroup_available,
            "required_bytes_including_reserve": required}


def config_at(args):
    from qwen_exo_booster.ple_sharded import DistributedPLEConfig
    config = DistributedPLEConfig.from_file(args.config)
    layout = [(owner.node, owner.shard_start, owner.shard_end) for owner in config.owners]
    valid = ((config.rank0_node == "spark-3" and layout == [("spark-2", 0, 64), ("spark-4", 64, 128)])
             or (config.rank0_node == "spark-2" and layout == [("spark-4", 0, 128)]))
    if not valid or config.expected_shards != 128:
        raise ValueError("configuration is not an isolated name-pinned gate topology")
    if config.rank0_address != ADDRESSES[config.rank0_node]:
        raise ValueError("rank-zero private address mismatch")
    for owner in config.owners:
        if owner.address != ADDRESSES[owner.node] or owner.device_index != 0:
            raise ValueError("owner address/device binding mismatch")
    config.secret()  # Check private permissions before any network/allocation.
    return config


def prepare(args, marker):
    from qwen_exo_booster.ple_sharded import DistributedPLEConfig, PLEOwnerConfig
    cpu = args.topology == "two-owner-cpu"
    rank0 = "spark-3" if cpu else "spark-2"
    pin_node(rank0)
    root = args.session_dir
    if not root.is_absolute() or root.exists():
        raise ValueError("session directory must be a NEW absolute private path")
    root.mkdir(mode=0o700)  # Parent must already exist; never invent deployment paths.
    key = root / "secret.hex"
    with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as target:
        target.write(secrets.token_hex(32) + "\n")
    ranges = [("spark-2", 0, 64), ("spark-4", 64, 128)] if cpu else [("spark-4", 0, 128)]
    owners = tuple(PLEOwnerConfig(rank, node, ADDRESSES[node], args.port, 0, start, end,
                                 str(args.snapshot.resolve()), args.min_free_bytes)
                   for rank, (node, start, end) in enumerate(ranges, 1))
    config = DistributedPLEConfig(1, secrets.token_hex(16), args.manifest_sha256,
                                 rank0, ADDRESSES[rank0], 128, marker["num_embeddings"],
                                 marker["embedding_dim"], marker["rows_per_shard"], 1024,
                                 30, args.deadline_s, str(key), owners)
    with os.fdopen(os.open(root / "config.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as target:
        json.dump(asdict(config), target, sort_keys=True, indent=2)
        target.write("\n")
    return {"status": "prepared_not_tested", "config": str(root / "config.json"),
            "config_identity": config.identity, "topology": args.topology,
            "copy_contract": "private copy config and key to identical owner paths; preserve0600; start owners then client"}


def cpu_client(args, config, marker):
    import torch
    from msgspec.structs import replace
    from qwen_exo_booster.ple_sharded import DistributedPLEStore
    from sglang.srt.models.qwen4_ple_nvme import PLEManifest, PLEFileReader
    if config.rank0_node != "spark-3" or torch.cuda.is_initialized():
        raise ValueError("two-owner client must remain CPU-only on spark-3")
    torch.set_num_threads(1)
    selected = (0, 63, 64, 127)
    scanned = hash_budget(args, marker, selected)
    manifest = PLEManifest.from_snapshot(args.snapshot, expected_shards=128,
                                        verify_only_shards=range(0), expected_manifest_sha256=args.manifest_sha256)
    # Only these four oracle shards are opened/hashed; owners authenticate all128.
    oracle_manifest = PLEManifest.from_snapshot(args.snapshot, expected_shards=128,
                                               verify_only_shards=selected, expected_manifest_sha256=args.manifest_sha256)
    rng = random.Random(args.seed)
    shards = [oracle_manifest.shards[index] for index in selected]
    boundaries = [row for shard in shards for row in (shard.row_start, shard.row_end - 1)]
    rows = [rng.randrange(shards[index % 4].row_start, shards[index % 4].row_end) for index in range(args.rows)]
    rows[-8:] = rows[:8]
    rng.shuffle(rows)
    cases = [[], boundaries[::-1] + boundaries[:2], rows[:16], rows[:1023], rows[:1024], rows[:1025], rows]
    timings, checked = [], 0
    # Each oracle reader receives only one fully validated shard, rebased to
    # local row coordinates. Never pass placeholder offsets to PLEFileReader.
    readers = []
    for shard in shards:
        local = replace(shard, row_start=0, row_end=shard.row_end - shard.row_start)
        readers.append(PLEFileReader(replace(oracle_manifest, shards=(local,), total_rows=local.row_end), "pread"))
    store = None
    try:
        store = DistributedPLEStore(config, manifest)
        for case in cases:
            expected = torch.empty((len(case), manifest.embedding_dim), dtype=torch.bfloat16)
            for shard, reader in zip(shards, readers):
                positions = [index for index, row in enumerate(case) if shard.row_start <= row < shard.row_end]
                if not positions:
                    continue
                raw, scales = reader.read_rows([case[index] - shard.row_start for index in positions])
                values = torch.frombuffer(raw, dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(-1, manifest.embedding_dim)
                expected[positions] = (values.float() * torch.frombuffer(scales, dtype=torch.float32).reshape(-1, 1)).to(torch.bfloat16)
            ids = torch.tensor(case, dtype=torch.int64)
            for repeat in range(3):
                started = time.perf_counter()
                actual = store.lookup(ids)
                elapsed = (time.perf_counter() - started) * 1000
                if actual.device.type != "cpu" or actual.shape != expected.shape or actual.dtype != torch.bfloat16:
                    raise AssertionError("CPU reply dtype/shape/device mismatch")
                nan = torch.isnan(expected)
                if not torch.equal(torch.isnan(actual), nan) or not torch.equal(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan]):
                    raise AssertionError("actual-table BF16 bits/NaN classification mismatch")
                timings.append({"rows": len(case), "repeat": repeat, "completed_wall_ms": elapsed})
                checked += len(case)
        shaped = torch.tensor(boundaries, dtype=torch.int32).view(2, 4)
        if not torch.equal(store.lookup(shaped).view(torch.int16), store.lookup(shaped.flatten()).reshape(2, 4, -1).view(torch.int16)):
            raise AssertionError("multidimensional int32 routing mismatch")
        for invalid in (torch.tensor([-1]), torch.tensor([manifest.total_rows]), torch.tensor([0.0])):
            try:
                store.lookup(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid input was not rejected")
        if torch.cuda.is_initialized() or store.owned_shard_range != (0, 0):
            raise AssertionError("CPU client unexpectedly acquired CUDA/resident-bank state")
    finally:
        try:
            if store is not None:
                store.close()
        finally:
            for reader in readers:
                reader.close()
    return {"status": "passed", "stage": "two_owner_cpu_transport", "config_identity": config.identity,
            "manifest_sha256": args.manifest_sha256, "seed": args.seed,
            "bf16_rows_checked": checked, "oracle_shards": selected, "oracle_hash_read_bytes": scanned,
            "owner_shards": [[owner.shard_start, owner.shard_end] for owner in config.owners],
            "client_cuda_initialized": False, "client_resident_table_bytes": 0,
            "lookup_timings": timings, "median_completed_wall_ms": statistics.median(item["completed_wall_ms"] for item in timings),
            "scope": "completed_CPU_transport_lookup_only_not_GPU_facade_or_model_throughput",
            "invalid_input_rejected": True, "multidimensional_int32": True, "graceful_owner_shutdown": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prepare", "full", "owner", "cpu-client", "gpu-client"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--rank", type=int, choices=(1, 2))
    parser.add_argument("--topology", choices=("two-owner-cpu", "single-owner-gpu"))
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--port", type=int, default=29679)
    parser.add_argument("--min-free-bytes", type=int, default=8 << 30)
    parser.add_argument("--max-native-hash-bytes", type=int)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=7379)
    parser.add_argument("--deadline-s", type=int, default=1800)
    parser.add_argument("--authorize-isolated-execution", action="store_true")
    args = parser.parse_args()
    if not args.authorize_isolated_execution or not 60 <= args.deadline_s <= 3600 or not 1025 <= args.rows <= 4096 or args.min_free_bytes < 1 << 30:
        parser.error("requires explicit authorization, deadline60..3600, rows1025..4096, reserve>=1GiB")
    if socket.gethostname() not in ADDRESSES or os.name != "posix":
        parser.error("execute only on the name-pinned private spark-2/3/4 nodes")
    if args.mode == "prepare" and (not args.topology or args.session_dir is None):
        parser.error("prepare requires --topology and --session-dir")
    if args.mode in ("prepare", "full") and args.config is not None:
        parser.error("prepare/full cannot reuse a distributed configuration")
    if args.mode in ("owner", "cpu-client", "gpu-client") and args.config is None:
        parser.error("this mode requires --config")
    if args.mode == "owner" and args.rank is None:
        parser.error("owner requires --rank")
    if args.mode != "owner" and (args.snapshot is None or not args.manifest_sha256):
        parser.error("this mode requires --snapshot and --manifest-sha256")
    # Set before torch or model-module imports. CPU test must not touch live CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(SOURCE / "python"))
    os.environ["PYTHONPATH"] = str(SOURCE / "python") + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["OMP_NUM_THREADS"] = "1"
    config = config_at(args) if args.config else None
    if args.mode == "owner":
        if args.rank > len(config.owners):
            parser.error("rank does not exist in this topology")
        owner = config.owners[args.rank - 1]
        args.snapshot, args.manifest_sha256 = Path(owner.snapshot), config.manifest_sha256
        node = owner.node
    else:
        node = config.rank0_node if config else ("spark-3" if args.mode == "prepare" and args.topology == "two-owner-cpu" else "spark-2")
    pin_node(node)
    marker = marker_at(args.snapshot, args.manifest_sha256)
    if config and config.manifest_sha256 != args.manifest_sha256:
        raise ValueError("config and requested marker pin disagree")
    def expired(signum, frame):
        raise TimeoutError("finite isolated PLE gate deadline exceeded")
    if args.mode in ("prepare", "cpu-client"):
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(args.deadline_s)
    safety = None
    if args.mode in ("full", "owner", "gpu-client"):
        if args.mode == "gpu-client" and len(config.owners) != 1:
            raise ValueError("GPU client is allowed only on idle spark-2 with spark-4 all128")
        indices = range(owner.shard_start, owner.shard_end) if args.mode == "owner" else range(128)
        hash_budget(args, marker, indices, 2 if args.mode == "owner" else 3 if args.mode == "full" else 1)
        bank_bytes = sum(marker["shards"][index]["rows"] for index in indices) * (marker["embedding_dim"] + 4)
        if args.mode == "gpu-client":
            bank_bytes = 0
        reserve = owner.reserve_bytes if args.mode == "owner" else args.min_free_bytes
        safety = idle_gpu(args.gpu_uuid, bank_bytes + reserve + (64 << 20))
    if args.mode == "prepare":
        result = prepare(args, marker)
    elif args.mode == "cpu-client":
        result = cpu_client(args, config, marker)
    else:
        if args.mode == "owner":
            command = [sys.executable, "-m", "qwen_exo_booster.ple_sharded_worker", "--config", str(args.config), "--rank", str(args.rank)]
            # Stream readiness to the operator; never consume it in a hidden pipe.
            subprocess.run(command, check=True, timeout=args.deadline_s)
            result = {"status": "owner_exited_cleanly", "rank": args.rank, "config_identity": config.identity}
        else:
            command = [sys.executable, str(Path(__file__).with_name("verify_ple_resident.py")),
                       "--snapshot", str(args.snapshot), "--manifest-sha256", args.manifest_sha256,
                       "--placement", "gpu" if args.mode == "full" else "sharded", "--min-free-bytes", str(args.min_free_bytes),
                       "--max-native-hash-bytes", str(args.max_native_hash_bytes), "--rows", str(args.rows),
                       "--seed", str(args.seed), "--authorize-isolated-gpu"]
            if args.config:
                command += ["--sharded-config", str(args.config)]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=args.deadline_s)
            if completed.stderr:
                print(completed.stderr, file=sys.stderr, end="")
            lines = completed.stdout.strip().splitlines()
            if completed.returncode:
                print(completed.stdout, file=sys.stderr, end="")
                completed.check_returncode()
            for line in lines[:-1]:
                print(line, file=sys.stderr)
            result = json.loads(lines[-1])
            if result.get("status") != "passed":
                raise AssertionError("verifier did not report completed parity")
            if args.mode == "gpu-client":
                table_bytes = marker["num_embeddings"] * (marker["embedding_dim"] + 4)
                if result["cuda_peak_allocated_bytes_including_bank"] >= table_bytes // 2:
                    raise AssertionError("rank-zero unexpectedly allocated model-sized PLE storage")
                result["rank0_no_model_sized_table_allocation"] = True
                result["config_identity"] = config.identity
            result["stage"] = args.mode
        result["safety_preflight"] = safety
    result["hostname"] = node
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
