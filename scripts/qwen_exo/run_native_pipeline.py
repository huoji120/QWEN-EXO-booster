"""Execute four-rank Ulysses CP plus ZeRO-1 with full-sequence backward.

Launch one process on each of four nodes, or run torchrun --standalone
--nproc-per-node=4 with --single-node and four CUDA_VISIBLE_DEVICES ordinals.
Use a shared output directory; all four parent shards must be present on a
single host. Each process sees one GPU so per-rank CUDA RNG stays portable.
Capacity mode is a real
forward/backward/Adam admission check with synthetic tokens and discarded
updates; it never publishes a training checkpoint. Train mode preserves the
saved permutation, attempted-example cursor, Adam ages and learning rate.
Changing prepared data requires an explicit latest-checkpoint dataset transfer.
--training-allocator-reclaim-mib is a performance-only, default-off threshold
for unused CUDA allocator blocks at the idle pre-input boundary. Cleanup time
is reported separately; forward/update math and checkpoint metadata are unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import re


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--single-node', action='store_true',
                   help='One host with four workers; isolate CUDA devices before importing the trainer')
    p.add_argument('--profile', required=True)
    p.add_argument('--initial-adapter', required=True)
    p.add_argument('--training-state', required=True)
    p.add_argument('--adapter-sha256', required=True)
    p.add_argument('--state-sha256', required=True)
    p.add_argument('--resume-directory', help='Committed distributed checkpoint; original pair remains the provenance anchor')
    p.add_argument('--weight-manifest', required=True, help='Authoritative original backbone file SHA manifest')
    p.add_argument('--weight-manifest-sha256', required=True, help='Pinned digest of the authoritative manifest itself')
    p.add_argument('--output', required=True, help='New private run directory outside the checkout, same logical path on every node')
    p.add_argument('--mode', choices=('capacity', 'train'), required=True)
    p.add_argument('--authorize-gpu', action='store_true')
    p.add_argument('--authorize-training', action='store_true')
    epoch = p.add_mutually_exclusive_group()
    epoch.add_argument('--transfer-dataset', action='store_true', help='Explicit new selection cursor0; retain latest Adam/RNG; distributed parent requires collected owner shards')
    epoch.add_argument('--restart-dataset-epoch', action='store_true', help='Explicit same-data same-order cursor0 epoch; retain distributed Adam/RNG and parameter ages')
    p.add_argument('--data', help='Original prepared JSONL; no implicit data transfer or truncation')
    p.add_argument('--precomputed-think')
    p.add_argument('--precomputed-think-sha256', help='Required admitted cache digest for train mode, including dataset transfer')
    p.add_argument('--precomputed-think-source', help='Original prepared JSONL for a filtered fixed-Think cache; verified when supplied')
    p.add_argument('--precomputed-think-manifest')
    p.add_argument('--sample-order', help='Pinned flat or joint order from prepare_joint_sft.py; --steps counts updates, not source replies')
    p.add_argument('--sample-order-sha256')
    p.add_argument('--steps', type=int, default=1)
    p.add_argument('--capacity-tokens', type=int, default=256)
    p.add_argument('--supervised-tokens', type=int, default=64)
    p.add_argument('--seed', type=int, default=193)
    p.add_argument('--max-context-tokens', type=int, default=262144)
    p.add_argument('--query-chunk-size', type=int, default=128)
    p.add_argument('--checkpoint-group-size', type=int, default=1)
    p.add_argument('--long-recompute-above', type=int, default=0,
                   help='Nest single-layer checkpoints above this global token length; 0 disables grouping')
    p.add_argument('--checkpoint-interval', type=int, choices=(1, 5), default=1,
                   help='Save after first verified update, then every N updates and on final step')
    p.add_argument('--async-checkpoint', action='store_true', help='Overlap one immutable save with the next forward')
    p.add_argument('--dynamic-checkpoint-mib', type=int, default=0, help='Bound per-step FP32 recompute cache (0..512 MiB)')
    p.add_argument('--offload-checkpoints', action='store_true', help='CPU/GPU share Spark memory; this does not add capacity')
    p.add_argument('--head-chunk-size', type=int, default=128)
    p.add_argument('--transfer-chunk-mib', type=int, default=64)
    p.add_argument('--collective-timeout-seconds', type=int, default=21600)
    p.add_argument('--gpu-memory-fraction', type=float, help='Optional explicit per-process GPU allocator limit')
    p.add_argument('--training-qsa-topk', action='store_true', help='Exact stable-score block shortlist')
    p.add_argument('--training-qsa-trim-future', action='store_true', help='Skip wholly masked future key tiles in efficient SDPA')
    p.add_argument('--training-qsa-reuse-kv', action='store_true', help='Share read-only expanded KV gathers and paired ordered reductions')
    p.add_argument('--training-expert-stream', action='store_true', help='Bounded lookahead for immutable NVFP4 expert weights')
    p.add_argument('--training-qsa-cache-mib', type=int, default=0, help='Compressed indices per suffix QSA layer, never retained across steps')
    p.add_argument('--training-allocator-reclaim-mib', type=int, default=0,
                   help='Reclaim unused CUDA allocator blocks before input when reserved-minus-allocated reaches this MiB; 0 disables, cleanup timed separately')
    p.add_argument('--training-selective-checkpoint-policy', type=json.loads, help='Explicit length- and memory-bounded frozen GEMM retention policy')
    p.add_argument('--verify-one-update', action='store_true', help='Export private numerical evidence for exactly one isolated same-data update')
    p.add_argument('--verification-allocator-precondition-mib', type=int, default=0,
                   help='TEST ONLY: synthetic zero-filled cached CUDA block before an isolated train --verify-one-update --export-numerics --steps 1 gate; forbidden in production')
    p.add_argument('--export-numerics', action='store_true', help='Private gradients/next parameters for capacity or an explicit matched one-update gate')
    p.add_argument('--training-first-update-witness', help='Immutable v1 witness for exact first production update admission before COMPLETE')
    p.add_argument('--training-first-update-witness-sha256', help='Required SHA-256 of the first-update witness JSON')
    return p


def _local_device(env):
    rank = int(env.get('LOCAL_RANK', '-1'))
    if (env.get('WORLD_SIZE') != '4' or env.get('LOCAL_WORLD_SIZE') != '4'
            or not 0 <= rank < 4 or env.get('RANK') != str(rank)):
        raise ValueError('single-node CP4 requires four local torchrun workers')
    devices = [s.strip() for s in env.get('CUDA_VISIBLE_DEVICES', '').split(',')]
    if (len(devices) != 4 or len(set(devices)) != 4
            or not all(re.fullmatch(r'0|[1-9][0-9]*', s) for s in devices)):
        raise ValueError('set CUDA_VISIBLE_DEVICES to four distinct GPU ordinals')
    return devices[rank]


def main():
    args = build_parser().parse_args()
    if args.single_node:
        os.environ['CUDA_VISIBLE_DEVICES'] = _local_device(os.environ)
    if (args.query_chunk_size < 1 or args.checkpoint_group_size < 1
            or args.head_chunk_size < 1 or args.collective_timeout_seconds < 1
            or (args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1)):
        raise ValueError('Invalid pipeline execution limits')
    if not 0 <= args.training_qsa_cache_mib <= 512:
        raise ValueError('QSA cache must be 0..512 MiB per suffix attention layer')
    if not 0 <= args.dynamic_checkpoint_mib <= 512 or (args.dynamic_checkpoint_mib and args.training_selective_checkpoint_policy):
        raise ValueError('Choose one activation cache policy, 0..512 MiB')
    if args.mode != 'train' and (args.async_checkpoint or args.checkpoint_interval != 1):
        raise ValueError('Checkpoint scheduling requires train mode')
    from qwen_exo_booster.native_pipeline_training import run_pipeline
    result = run_pipeline(args)
    print(json.dumps({'passed': result['passed'], 'mode': result['mode'],
        'checkpoint_published': result['checkpoint_published'],
        'capacity_update_discarded': result['capacity_update_discarded']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import sys
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # An intra-collective worker failure must be visible to torchrun and
        # the label-scoped multi-host controller without a destructor barrier.
        os._exit(1)
