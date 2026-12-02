"""Serial native-reference versus PP4 numerical acceptance; no production update."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reference(args):
    import torch
    from qwen_exo_booster.native_mid_lora import load_mid_lora_reference, build_persistent_mid_lora, collect_prefix
    from qwen_exo_booster.native_mid_lora_experiment import (
        _long_context_adapter_config, _restore_training_state, _backward, _finite_tensors, _adapter_gradient_parameters,
        _assert_only_adapter,
    )
    from qwen_exo_booster.native_long_context_qsa import bounded_qsa
    from qwen_exo_booster.native_pipeline_assets import verify_pipeline_assets
    from contextlib import nullcontext
    from qwen_exo_booster.native_context_collectives import ContextLayout
    from qwen_exo_booster.native_context_reference import token_partition_reference
    if not args.authorize_gpu or not args.authorize_training:
        raise ValueError('Explicit GPU/training authorization is required')
    if not 2 <= args.tokens <= 262144 or args.supervised_tokens < 1:
        raise ValueError('Invalid reference sequence geometry')
    output = Path(args.output).resolve()
    if output.exists() or output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Numerical evidence must be a new private output file')
    output.parent.mkdir(parents=True, exist_ok=True)
    if sha(args.adapter) != args.adapter_sha256 or sha(args.state) != args.state_sha256:
        raise ValueError('Original pair hash mismatch')
    assets = verify_pipeline_assets(args.profile, args.weight_manifest, args.weight_manifest_sha256)
    saved = torch.load(args.state, map_location='cpu', mmap=True, weights_only=True)
    if saved['schema'] != 'native-mid-lora-training-state-v1' or saved['adapter_sha256'] != args.adapter_sha256:
        raise ValueError('Original pair schema mismatch')
    training = saved['training']
    if training['profile'] != str(Path(args.profile).resolve()) or training['reference_dtype'] != 'bfloat16':
        raise ValueError('Reference profile/precision mismatch')
    config = _long_context_adapter_config(args.adapter)
    if config.to_dict() != training['config']:
        raise ValueError('Original adapter configuration mismatch')
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    previous_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = suffix = None
    from qwen_exo_booster.native_pipeline_kernel_policy import deterministic_fla_kernels
    kernel_context = deterministic_fla_kernels()
    kernel_report = kernel_context.__enter__()
    started = time.monotonic()
    try:
        model = load_mid_lora_reference(args.profile, device='cuda:0', dtype=torch.bfloat16)
        if training['fp32_linear_accumulation']:
            from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation
            install_frozen_fp32_accumulation(model)
        model.config._attn_implementation = 'sdpa'
        suffix = build_persistent_mid_lora(model, config)
        suffix._execution_checkpoint_group_size = args.checkpoint_group_size
        suffix._execution_offload_checkpoints = args.offload_checkpoints
        suffix.load_adapter(args.adapter)
        parameters = suffix._adapter_tensors()
        optimizer = torch.optim.AdamW(list(parameters.values()), lr=training['learning_rate'],
                                     betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
        _restore_training_state(saved, optimizer, list(parameters))
        del saved
        generator = torch.Generator(device='cpu').manual_seed(args.seed)
        ids_cpu = torch.randint(1, min(model.config.vocab_size, 200000), (1, args.tokens), generator=generator)
        labels_cpu = torch.full_like(ids_cpu, -100)
        labels_cpu[:, -min(args.supervised_tokens, args.tokens - 1):] = ids_cpu[:, -min(args.supervised_tokens, args.tokens - 1):]
        input_hash = hashlib.sha256(ids_cpu.numpy().tobytes()).hexdigest()
        torch.cuda.reset_peak_memory_stats()
        lengths = ContextLayout.from_total(args.tokens, 0, args.context_partitions).lengths
        partition_context = token_partition_reference(model, lengths) if args.context_partitions > 1 else nullcontext()
        with bounded_qsa(model, query_chunk_size=args.query_chunk_size, deterministic_row_reduce=True,
                         per_head_backward=args.context_partitions > 1), partition_context:
            if args.context_partitions == 1:
                metrics = _backward(model, suffix, ids_cpu.cuda(), labels_cpu.cuda(),
                                    clip_norm=training['clip_norm'], chunk_size=args.head_chunk_size)
            else:
                from qwen_exo_booster.native_context_model import _IndexedContextCE
                suffix.zero_grad(set_to_none=True)
                ids, labels = ids_cpu.cuda(), labels_cpu.cuda()
                prefix = collect_prefix(model, ids, first_layer=suffix.config.first_layer)
                _assert_only_adapter(model, suffix)
                hidden = suffix.forward_hidden(prefix)
                global_count = int((labels[:, 1:] != -100).sum())
                local_losses = []
                for rank in range(args.context_partitions):
                    layout = ContextLayout.from_total(args.tokens, rank, args.context_partitions)
                    first, end = layout.offset, layout.offset + layout.local_length
                    targets = torch.full((1, layout.local_length), -100, device=labels.device, dtype=torch.int64)
                    count = min(end, args.tokens - 1) - first
                    if count > 0:
                        targets[:, :count] = labels[:, first + 1:first + count + 1]
                    local_losses.append(_IndexedContextCE.apply(hidden[:, first:end], model.lm_head.weight,
                        targets, global_count, args.head_chunk_size, training['fp32_linear_accumulation']))
                loss = torch.stack(local_losses).sum()
                loss.backward()
                active, inactive = _adapter_gradient_parameters(suffix)
                if not torch.isfinite(loss) or not _finite_tensors(p.grad for p in active):
                    raise FloatingPointError('Nonfinite matched reference loss/gradient')
                norm = torch.nn.utils.clip_grad_norm_(active, training['clip_norm'], error_if_nonfinite=True)
                _assert_only_adapter(model, suffix)
                metrics = {'loss': float(loss.detach()), 'gradient_norm_before_clip': float(norm),
                    'active_adapter_parameters': len(active), 'inactive_routed_parameters': len(inactive),
                    'sequence_tokens': args.tokens, 'supervised_tokens': global_count,
                    'reference_arithmetic': 'serial_global_attention_matched_token_head_and_loss_partitions'}
        gradients = {name: value.grad.detach().cpu().clone() for name, value in parameters.items() if value.grad is not None}
        optimizer.step()
        if not _finite_tensors(parameters.values()):
            raise FloatingPointError('Nonfinite serial updated adapter')
        torch.cuda.synchronize()
        result = {'schema': 'native-serial-capacity-numerics-v1', 'capacity_only': True,
            'serial_token_partitions': list(lengths),
            'parameters': {name: value.detach().cpu() for name, value in parameters.items()},
            'gradients': gradients, 'loss': metrics['loss'],
            'gradient_norm': metrics['gradient_norm_before_clip'],
            'source': {'adapter_sha256': args.adapter_sha256, 'state_sha256': args.state_sha256},
            'input': {'input_sha256': input_hash, 'tokens': args.tokens,
                      'supervised_tokens': metrics['supervised_tokens']}}
        torch.save(result, output)
        summary = {'passed': True, 'capacity_only': True, 'discarded_update': True,
            'input': result['input'], 'metrics': metrics, 'frozen_assets': assets,
            'parameters': len(parameters), 'active_gradients': len(gradients),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'seconds': time.monotonic() - started, 'numerics_sha256': sha(output)}
        output.with_suffix('.json').write_text(json.dumps(summary, indent=2))
        output.with_name('kernel-policy.json').write_text(json.dumps(kernel_report, indent=2))
        print(json.dumps(summary), flush=True)
    finally:
        kernel_context.__exit__(None, None, None)
        if suffix is not None:
            suffix.close()
        if model is not None:
            model.close()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_reduction
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)


def compare(args):
    import torch
    torch.set_num_threads(2)
    expected = torch.load(args.reference, map_location='cpu', mmap=True, weights_only=True)
    if expected['schema'] != 'native-serial-capacity-numerics-v1' or not expected['capacity_only']:
        raise ValueError('Wrong serial numerical-evidence schema')
    seen_parameters, seen_gradients = set(), set()
    failures = []
    maximum = {'parameters': 0.0, 'gradients': 0.0, 'loss': 0.0, 'gradient_norm': 0.0}
    for rank in range(4):
        path = Path(args.pipeline) / f'rank-{rank:02d}' / 'numerics.pt'
        actual = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if actual['schema'] != 'native-pipeline-capacity-numerics-v1' or not actual['capacity_only']:
            raise ValueError('Wrong pipeline numerical-evidence schema')
        if any(actual['source'].get(key) != expected['source'].get(key) for key in ('adapter_sha256', 'state_sha256')):
            raise ValueError('Pipeline/reference checkpoint mismatch')
        for key in ('input_sha256', 'tokens', 'supervised_tokens'):
            if actual['input'][key] != expected['input'][key]:
                raise ValueError('Pipeline/reference input mismatch: ' + key)
        for scalar in ('loss', 'gradient_norm'):
            difference = abs(actual[scalar] - expected[scalar])
            maximum[scalar] = max(maximum[scalar], difference)
            if difference > args.atol + args.rtol * abs(expected[scalar]):
                failures.append({'rank': rank, 'field': scalar, 'absolute_error': difference})
        for field, seen in [('parameters', seen_parameters), ('gradients', seen_gradients)]:
            for name, tensor in actual[field].items():
                if name in seen or name not in expected['parameters']:
                    raise ValueError('Duplicate or unexpected numerical tensor: ' + name)
                seen.add(name)
                if field == 'gradients' and name not in expected[field]:
                    failures.append({'rank': rank, 'field': 'unexpected_active_gradient', 'name': name,
                                     'absolute_error': float(tensor.abs().max())})
                    continue
                target = expected[field][name]
                if tensor.shape != target.shape or tensor.dtype != target.dtype or not bool(torch.isfinite(tensor).all()):
                    raise ValueError('Invalid numerical tensor: ' + name)
                if not torch.equal(tensor, target):
                    difference = float((tensor - target).abs().max())
                    maximum[field] = max(maximum[field], difference)
                    if not torch.allclose(tensor, target, rtol=args.rtol, atol=args.atol):
                        failures.append({'rank': rank, 'field': field, 'name': name, 'absolute_error': difference})
        del actual
    if seen_parameters != set(expected['parameters']):
        raise ValueError('Pipeline parameter coverage is incomplete')
    for name in sorted(set(expected['gradients']) - seen_gradients):
        failures.append({'field': 'missing_active_gradient', 'name': name,
                         'absolute_error': float(expected['gradients'][name].abs().max())})
    result = {'passed': not failures, 'rtol': args.rtol, 'atol': args.atol,
        'parameters_compared': len(seen_parameters), 'gradients_compared': len(seen_gradients),
        'maximum_absolute_error': maximum, 'failure_count': len(failures), 'first_failures': failures[:16],
        'input': expected['input'], 'source': expected['source']}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    ref = commands.add_parser('reference')
    for name in ('profile', 'adapter', 'state', 'adapter-sha256', 'state-sha256', 'weight-manifest', 'weight-manifest-sha256', 'output'):
        ref.add_argument('--' + name, required=True)
    ref.add_argument('--tokens', type=int, default=256)
    ref.add_argument('--context-partitions', type=int, choices=(1, 4), default=1,
                     help='Match CP token-local GEMM row groups while retaining serial full-sequence attention')
    ref.add_argument('--supervised-tokens', type=int, default=64)
    ref.add_argument('--seed', type=int, default=193)
    ref.add_argument('--query-chunk-size', type=int, default=128)
    ref.add_argument('--head-chunk-size', type=int, default=128)
    ref.add_argument('--checkpoint-group-size', type=int, default=1)
    ref.add_argument('--offload-checkpoints', action='store_true')
    ref.add_argument('--gpu-memory-fraction', type=float, default=.85)
    ref.add_argument('--authorize-gpu', action='store_true')
    ref.add_argument('--authorize-training', action='store_true')
    cmp = commands.add_parser('compare')
    cmp.add_argument('--reference', required=True)
    cmp.add_argument('--pipeline', required=True)
    cmp.add_argument('--output', required=True)
    cmp.add_argument('--rtol', type=float, default=0.)
    cmp.add_argument('--atol', type=float, default=0.)
    args = parser.parse_args()
    if args.command == 'reference':
        reference(args)
    else:
        if args.rtol < 0 or args.atol < 0:
            raise ValueError('Numerical tolerances must be nonnegative')
        compare(args)


if __name__ == '__main__':
    main()
