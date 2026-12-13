"""Validate or train one native DGX GRPO batch; defaults to CPU validation."""
from __future__ import annotations
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('validate', 'train'), default='validate')
    parser.add_argument('--batch', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--initial-adapter', required=True)
    parser.add_argument('--reference-adapter', required=True)
    parser.add_argument('--output')
    parser.add_argument('--resume-directory', help='DGX GRPO checkpoint only; never an SFT optimizer companion')
    parser.add_argument('--weight-manifest')
    parser.add_argument('--weight-manifest-sha256')
    parser.add_argument('--max-context-tokens', type=int, default=262144)
    parser.add_argument('--query-chunk-size', type=int, default=128)
    parser.add_argument('--head-chunk-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=1e-6)
    parser.add_argument('--beta', type=float, default=.02)
    parser.add_argument('--clip-epsilon', type=float, default=.2)
    parser.add_argument('--clip-norm', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=193)
    parser.add_argument('--collective-timeout-seconds', type=int, default=21600)
    parser.add_argument('--offload-checkpoints', action='store_true')
    parser.add_argument('--authorize-gpu', action='store_true')
    parser.add_argument('--authorize-training', action='store_true')
    args = parser.parse_args()
    if args.mode == 'validate':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not (args.authorize_gpu and args.authorize_training):
        parser.error('train requires --authorize-gpu and --authorize-training')
    elif not args.output:
        parser.error('train requires --output outside the source tree')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    if args.mode == 'validate':
        from qwen_exo_booster.native_dgx_grpo_training import validate_training_inputs

        batch, reference_sha = validate_training_inputs(
            args.batch, args.profile, args.initial_adapter, args.reference_adapter,
            max_context_tokens=args.max_context_tokens,
        )
        result = {'status': 'validated_not_started', 'batch_sha256': batch['batch_sha256'],
                  'groups': len(batch['groups']), 'reference_adapter_sha256': reference_sha,
                  'old_policy_parity': 'requires_full_model_scoring_before_update', 'training_started': False}
    else:
        from qwen_exo_booster.native_dgx_grpo_training import run_training

        result = run_training(
            batch_path=args.batch, profile=args.profile,
            initial_adapter=args.initial_adapter, reference_adapter=args.reference_adapter,
            output=args.output, resume_directory=args.resume_directory,
            weight_manifest=args.weight_manifest,
            weight_manifest_sha256=args.weight_manifest_sha256,
            max_context_tokens=args.max_context_tokens,
            query_chunk_size=args.query_chunk_size, head_chunk_size=args.head_chunk_size,
            authorize_gpu=args.authorize_gpu, authorize_training=args.authorize_training,
            learning_rate=args.learning_rate, beta=args.beta,
            clip_epsilon=args.clip_epsilon, clip_norm=args.clip_norm, seed=args.seed,
            collective_timeout_seconds=args.collective_timeout_seconds,
            offload_checkpoints=args.offload_checkpoints,
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
