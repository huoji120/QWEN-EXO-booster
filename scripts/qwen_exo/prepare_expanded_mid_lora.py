"""CPU-only, named-state expansion of a committed rank32 down-only checkpoint.

Preserves the original adapter, Adam tensors/counters and RNG. New gate/up B
matrices and optimizer moments are zero. No model load, CUDA or service control.
The private output directory must be outside the source tree and must not exist.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(adapter, state_path, output, *, adapter_sha256, state_sha256, seed=193):
    if torch.cuda.is_initialized():
        raise RuntimeError('Expansion must run without initialized CUDA')
    adapter, state_path = Path(adapter), Path(state_path)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Private migration output must remain outside the source tree')
    if sha(adapter) != adapter_sha256 or sha(state_path) != state_sha256:
        raise ValueError('Source checkpoint digest mismatch')
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if state.get('schema') != 'native-mid-lora-training-state-v1' or state.get('adapter_sha256') != adapter_sha256:
        raise ValueError('Source optimizer does not bind adapter')
    with safe_open(str(adapter), framework='pt', device='cpu') as handle:
        metadata = json.loads(handle.metadata()['native_mid_lora'])
        old = {name: handle.get_tensor(name) for name in handle.keys()}
    cfg = metadata['config']
    if (metadata['schema'] != 'native-mid-lora-shared-down-v3-fp32-block8'
            or cfg['rank'] != 32 or cfg['alpha'] != 16
            or cfg['first_layer'] != 16 or cfg['last_layer'] != 31
            or cfg != state['training']['config']):
        raise ValueError('Unsupported source checkpoint geometry or config')
    targets = [f'model.layers.{i}.mlp.shared_expert.down_proj' for i in range(16, 32)]
    names = [name + suffix for name in targets for suffix in ('.lora_A', '.lora_B')]
    if metadata['targets'] != targets or set(old) != set(names) or state['parameter_names'] != names:
        raise ValueError('Source parameter identities mismatch')
    groups = state['optimizer']['param_groups']
    if len(groups) != 1 or len(groups[0]['params']) != len(names):
        raise ValueError('Unsupported optimizer group geometry')
    identifiers = groups[0]['params']
    if len(set(identifiers)) != len(names) or set(identifiers) != set(state['optimizer']['state']):
        raise ValueError('Invalid optimizer parameter identifiers')
    session = state['progress']['optimizer_session_step']
    if type(session) is not int or session <= 0:
        raise ValueError('Invalid source optimizer age')
    named_states = dict(zip(names, (state['optimizer']['state'][i] for i in identifiers)))
    for name, tensor in old.items():
        expected_shape = (32, 640) if name.endswith('.lora_A') else (2560, 32)
        value = named_states[name]
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != expected_shape or not torch.isfinite(tensor).all():
            raise ValueError('Invalid source adapter tensor')
        if set(value) != {'step', 'exp_avg', 'exp_avg_sq'} or value['step'].item() != session:
            raise ValueError('Invalid source Adam state')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = value[key]
            if moment.dtype != tensor.dtype or moment.shape != tensor.shape or not torch.isfinite(moment).all():
                raise ValueError('Invalid source Adam moment')
        if (value['exp_avg_sq'] < 0).any():
            raise ValueError('Negative source variance')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    expanded, states, offsets, new_targets = {}, {}, {}, []
    for layer in range(16, 32):
        for projection in ('gate_proj', 'up_proj', 'down_proj'):
            target = f'model.layers.{layer}.mlp.shared_expert.{projection}'
            new_targets.append(target)
            for suffix in ('.lora_A', '.lora_B'):
                name = target + suffix
                if name in old:
                    tensor = old[name].clone()
                    item = copy.deepcopy(named_states[name])
                    offset = 0
                else:
                    shape = (32, 2560) if suffix == '.lora_A' else (640, 32)
                    tensor = torch.empty(shape, dtype=torch.float32)
                    if suffix == '.lora_A':
                        torch.nn.init.kaiming_uniform_(tensor, a=math.sqrt(5), generator=generator)
                    else:
                        tensor.zero_()
                    item = {'step': torch.zeros_like(named_states[names[0]]['step']),
                            'exp_avg': torch.zeros_like(tensor), 'exp_avg_sq': torch.zeros_like(tensor)}
                    offset = session
                states[len(expanded)] = item
                expanded[name] = tensor
                offsets[name] = offset
    metadata = copy.deepcopy(metadata)
    metadata.update(schema='native-mid-lora-shared-mlp-v4-fp32-block8', targets=new_targets,
                    shapes={name: list(value.shape) for name, value in expanded.items()})
    metadata['config']['target_modules'] = ['gate_proj', 'up_proj', 'down_proj']
    output.mkdir(parents=True, exist_ok=False)
    candidate = output / 'initial.safetensors'
    pending = output / 'initial.safetensors.partial'
    save_file(expanded, str(pending), metadata={'native_mid_lora': json.dumps(metadata, sort_keys=True)})
    with pending.open('rb') as stream:
        os.fsync(stream.fileno())
    pending.replace(candidate)
    migrated = copy.deepcopy(state)
    migrated['adapter_path'] = str(candidate.resolve())
    migrated['adapter_sha256'] = sha(candidate)
    migrated['parameter_names'] = list(expanded)
    migrated['optimizer']['state'] = states
    migrated['optimizer']['param_groups'][0]['params'] = list(states)
    migrated['progress']['parameter_step_offsets'] = offsets
    migrated['progress']['parameter_birth_steps'] = dict(offsets)
    migrated['progress']['parameter_inactive_steps'] = {}
    migrated['training']['config'] = copy.deepcopy(metadata['config'])
    migrated['expansion_provenance'] = {
        'schema': 'native-shared-mlp-expansion-v1', 'adapter_path': str(adapter.resolve()),
        'adapter_sha256': adapter_sha256, 'state_path': str(state_path.resolve()),
        'state_sha256': state_sha256, 'new_parameter_seed': seed,
        'new_parameter_count': len(expanded) - len(old),
        'initial_output_policy': 'zero_B_gate_up_preserved_down_block8',
        'dataset_transfer_required': True,
    }
    companion = output / 'initial.training.pt'
    with companion.with_suffix('.pt.partial').open('xb') as stream:
        torch.save(migrated, stream)
        stream.flush()
        os.fsync(stream.fileno())
    companion.with_suffix('.pt.partial').replace(companion)
    report = {
        'schema': 'native-shared-mlp-preparation-v1', 'adapter': str(candidate.resolve()),
        'adapter_sha256': sha(candidate), 'training_state': str(companion.resolve()),
        'training_state_sha256': sha(companion), 'source_adapter_sha256': adapter_sha256,
        'source_training_state_sha256': state_sha256, 'optimizer_step': state['progress']['optimizer_step'],
        'retained_down_adam_step': session, 'new_gate_up_adam_step': 0,
        'retained_parameters': len(old), 'new_parameters': len(expanded) - len(old),
        'trainable_parameters': sum(v.numel() for v in expanded.values()),
        'rank': 32, 'alpha': 16, 'layers': [16, 31],
        'training_started': False, 'cuda_initialized': torch.cuda.is_initialized(),
    }
    (output / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--training-state', required=True)
    parser.add_argument('--adapter-sha256', required=True)
    parser.add_argument('--state-sha256', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=193)
    args = parser.parse_args()
    print(json.dumps(prepare(args.adapter, args.training_state, args.output,
        adapter_sha256=args.adapter_sha256, state_sha256=args.state_sha256, seed=args.seed)))


if __name__ == '__main__':
    main()
