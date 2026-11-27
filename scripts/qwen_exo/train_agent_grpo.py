"""Validate or train one native Agent GRPO batch; defaults to CPU validation."""
from __future__ import annotations
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('validate', 'verify-cpu', 'train'), default='validate')
    parser.add_argument('--batch')
    parser.add_argument('--profile')
    parser.add_argument('--initial-adapter')
    parser.add_argument('--reference-adapter')
    parser.add_argument('--output')
    parser.add_argument('--resume-training-state', help='GRPO state only, never an SFT optimizer companion')
    parser.add_argument('--learning-rate', type=float, default=1e-6)
    parser.add_argument('--beta', type=float, default=.02)
    parser.add_argument('--clip-epsilon', type=float, default=.2)
    parser.add_argument('--clip-norm', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=193)
    parser.add_argument('--authorize-gpu', action='store_true')
    parser.add_argument('--authorize-training', action='store_true')
    args = parser.parse_args()
    if args.mode != 'train':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not (args.authorize_gpu and args.authorize_training):
        parser.error('train requires --authorize-gpu and --authorize-training')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    from qwen_exo_booster.native_grpo_training import run_training, validate_training_inputs, verify_cpu
    if args.mode == 'verify-cpu':
        if not args.output:
            parser.error('verify-cpu requires --output outside the source tree')
        result = verify_cpu(args.output)
    else:
        if not all((args.batch, args.profile, args.initial_adapter, args.reference_adapter)):
            parser.error('batch, profile, initial-adapter and reference-adapter are required')
        if args.mode == 'validate':
            batch, reference_sha = validate_training_inputs(args.batch, args.profile, args.initial_adapter, args.reference_adapter)
            result = {'status': 'validated_not_started', 'batch_sha256': batch['batch_sha256'],
                      'groups': len(batch['groups']), 'reference_adapter_sha256': reference_sha,
                      'old_policy_parity': 'requires_full_model_scoring_before_update', 'training_started': False}
        else:
            if not args.output:
                parser.error('train requires --output outside the source tree')
            result = run_training(batch_path=args.batch, profile=args.profile,
                initial_adapter=args.initial_adapter, reference_adapter=args.reference_adapter,
                output=args.output, authorize_gpu=args.authorize_gpu,
                authorize_training=args.authorize_training, learning_rate=args.learning_rate,
                beta=args.beta, clip_epsilon=args.clip_epsilon, clip_norm=args.clip_norm,
                seed=args.seed, resume_training_state=args.resume_training_state)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
