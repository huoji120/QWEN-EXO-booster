"""Single-lifecycle private GPU PLE storage worker.

Launch: python -m qwen_exo_booster.ple_sharded_worker --config DEPLOY.json --rank 1
Use --dry-run first: it validates the pinned marker and partition without opening
payload shards, touching CUDA, binding sockets or claiming that VRAM is available.
The same immutable deployment JSON/marker and a dedicated mode-0600 secret file
must be provisioned on every host. Only owned shard payloads need be installed.
Workers exit after authenticated CLOSE, disconnect, signal, or bounded timeout;
there is no automatic restart/reconnect or mmap fallback. Readiness is admitted
by the model handshake only after all selected payloads have been verified and
copied to GPU. TCP is authenticated, not encrypted; use an isolated private link.
"""
from __future__ import annotations

import argparse
import json
import signal
import socket

from qwen_exo_booster.ple_sharded import DistributedPLEConfig, serve_owner


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="immutable deployment JSON shared by all ranks")
    parser.add_argument("--rank", required=True, type=int, choices=(1, 2), help="dedicated storage owner rank; model is rank zero")
    parser.add_argument("--dry-run", action="store_true", help="metadata-only plan; no CUDA, socket, secret or payload access")
    args = parser.parse_args(argv)
    config = DistributedPLEConfig.from_file(args.config)
    owners = {owner.rank: owner for owner in config.owners}
    if args.rank not in owners:
        parser.error("rank is not present in the deployment configuration")
    owner = owners[args.rank]
    if not args.dry_run and socket.gethostname() != owner.node:
        raise ValueError("PLE worker is not running on its explicitly configured hostname")
    from sglang.srt.models.qwen4_ple_nvme import PLEManifest
    from sglang.srt.models.qwen4_ple_resident import ResidentPLEBank, ple_manifest_identity

    start, end = config.row_range(owner)
    # Retain room for IDs, gathered FP8/scales, FP32 multiply and BF16 result.
    scratch_bytes = config.max_request_rows * (config.embedding_dim * 8 + 32)
    required_reserve = owner.reserve_bytes + scratch_bytes
    bank = None
    previous_handlers = {}

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"PLE worker received signal {signum}")

    try:
        if not args.dry_run:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.signal(signum, interrupted)
            # Fail permission/auth configuration before expensive hashing/loading.
            config.secret()
        manifest = PLEManifest.from_snapshot(
            owner.snapshot,
            expected_shards=config.expected_shards,
            verify_only_shards=() if args.dry_run else range(owner.shard_start, owner.shard_end),
            expected_manifest_sha256=config.manifest_sha256,
        )
        if ple_manifest_identity(manifest) != config.bank_identity:
            raise ValueError("PLE worker metadata identity differs from deployment")
        plan = {
            "schema": 1, "deployment_sha256": config.identity,
            "manifest_sha256": config.manifest_sha256, "rank": owner.rank,
            "node": owner.node, "bind_address": owner.address, "port": owner.port,
            "owned_shards": [owner.shard_start, owner.shard_end],
            "owned_rows": [start, end], "rank0_resident_rows": 0,
            "resident_payload_bytes": (end - start) * (config.embedding_dim + 4),
            "required_free_after_payload_bytes": required_reserve,
            "max_request_rows": config.max_request_rows,
            "payload_verified": not args.dry_run,
            "cuda_headroom_checked": False,
        }
        if args.dry_run:
            print(json.dumps(dict(plan, state="metadata-only-dry-run"), sort_keys=True), flush=True)
            return 0
        import torch
        torch.cuda.set_device(owner.device_index)
        bank = ResidentPLEBank.from_manifest(
            manifest, mode="gpu", device=torch.device("cuda", owner.device_index),
            shard_start=owner.shard_start, shard_end=owner.shard_end,
            min_free_bytes=required_reserve,
        )
        plan["cuda_headroom_checked"] = True
        serve_owner(
            config, owner, bank,
            on_ready=lambda: print(
                json.dumps(dict(plan, state="resident-loaded-awaiting-model"), sort_keys=True),
                flush=True,
            ),
        )
        return 0
    finally:
        try:
            if bank is not None:
                bank.close()
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
