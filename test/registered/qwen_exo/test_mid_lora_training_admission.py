"""Deterministic CPU admission and loss-monitor regressions; no GPU gates run."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


SCRIPTS = Path(__file__).resolve().parents[3] / 'scripts' / 'qwen_exo'


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def capacity_case(tmp_path, monkeypatch):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = load_script('mid_lora_capacity')
    monkeypatch.setattr(module, 'physical_gpu_identity', lambda device: {
        'uuid': 'GPU-synthetic', 'name': 'synthetic', 'total_memory_bytes': 1024,
        'compute_capability': [12, 0], 'multiprocessor_count': 1})
    identity = {'fixture': 'base'}
    monkeypatch.setattr(NativePLEIdentity, 'from_profile', lambda path: SimpleNamespace(to_dict=lambda: identity))
    config = MidLoraConfig()
    targets = _targets(config)
    shapes = {target + suffix: shape for target in targets
              for suffix, shape in (('.lora_A', [8, 3]), ('.lora_B', [2, 8]))}
    tensors = {name: torch.zeros(shape) for name, shape in shapes.items()}
    metadata = {'schema': 'native-mid-lora-shared-down-v2-fp32', 'identity': identity,
                'config': config.to_dict(), 'targets': targets, 'shapes': shapes,
                'adapter_dtype': 'torch.float32',
                'weight_reference': 'frozen NVFP4 decoded W4A16, not serving W4A4'}
    adapter = tmp_path / 'adapter.safetensors'
    save_file(tensors, str(adapter), metadata={'native_mid_lora': json.dumps(metadata)})
    data, cache = tmp_path / 'data.jsonl', tmp_path / 'cache.jsonl'
    data.write_text('synthetic fixed dataset')
    cache.write_text('synthetic fixed cache')
    binding = module.capacity_binding(adapter, tmp_path, packed_cache_mib=256,
        data=data, cache=cache, optimizer_capacity_verified=True)
    binding['max_tested_tokens'] = 256
    report = {'passed': True, 'binding': binding}
    argv = [sys.executable, str(SCRIPTS / 'run_mid_lora_experiment.py'),
            '--profile', str(tmp_path), '--output', str(tmp_path / 'output'),
            '--mode', 'experiment', '--authorize-gpu', '--authorize-training',
            '--initial-adapter', str(adapter), '--data', str(data), '--precomputed-think', str(cache),
            '--precomputed-think-source', str(data), '--arms', 'self_think_sft',
            '--heldout-limit', '0', '--fp32-linear-accumulation']
    return module, report, argv, adapter, tensors, metadata


def test_exact_bound_capacity_accepts_without_parsing_dataset(capacity_case):
    module, report, argv, *_ = capacity_case
    assert module.validate_capacity(report, argv).rank == 8


@pytest.mark.parametrize('defect', ['legacy', 'backward_only', 'base', 'shape', 'rank', 'cache_budget',
                                  'dtype', 'fp32', 'data', 'cache', 'generation', 'context_unproven',
                                  'device', 'tested_digest', 'checkpoint_group', 'offload'])
def test_capacity_mismatches_fail_closed(capacity_case, defect):
    module, original, original_argv, adapter, tensors, metadata = capacity_case
    report, argv = deepcopy(original), list(original_argv)
    if defect == 'legacy':
        report.pop('binding')
    elif defect == 'backward_only':
        report['binding']['optimizer_capacity_verified'] = False
    elif defect == 'base':
        report['binding']['adapter']['identity'] = {'different': 'base'}
    elif defect == 'shape':
        tensors[next(iter(tensors))] = torch.zeros(1, 1)
        save_file(tensors, str(adapter), metadata={'native_mid_lora': json.dumps(metadata)})
    elif defect == 'rank':
        argv += ['--rank', '32']
    elif defect == 'cache_budget':
        argv += ['--packed-cache-mib', '512']
    elif defect == 'dtype':
        argv += ['--reference-dtype', 'float32']
    elif defect == 'fp32':
        argv.remove('--fp32-linear-accumulation')
    elif defect in ('data', 'cache'):
        flag = '--data' if defect == 'data' else '--precomputed-think'
        Path(argv[argv.index(flag) + 1]).write_text('different bytes')
    elif defect == 'generation':
        argv += ['--heldout-limit', '1']
    elif defect == 'device':
        argv += ['--device', 'cuda:1']
    elif defect == 'tested_digest':
        report['binding'].pop('tested_adapter_sha256')
    elif defect == 'checkpoint_group':
        argv += ['--checkpoint-group-size', '2']
    elif defect == 'offload':
        argv += ['--offload-checkpoints']
    else:
        report['binding'].pop('max_tested_tokens')
    with pytest.raises(ValueError):
        module.validate_capacity(report, argv)


def test_later_weights_require_explicit_hash_bound_same_topology_resume(capacity_case, tmp_path):
    module, report, argv, adapter, tensors, metadata = capacity_case
    tensors[next(iter(tensors))].fill_(1.)
    save_file(tensors, str(adapter), metadata={'native_mid_lora': json.dumps(metadata)})
    with pytest.raises(ValueError, match='explicit same-topology continuation'):
        module.validate_capacity(report, argv)
    companion = tmp_path / 'resume.pt'
    state = {'schema': 'native-mid-lora-training-state-v1',
             'adapter_sha256': module.sha256(adapter), 'training': {'config': metadata['config']}}
    torch.save(state, companion)
    argv += ['--resume-training-state', str(companion)]
    assert module.validate_capacity(report, argv).resume_training_state == str(companion)
    state['adapter_sha256'] = 'wrong'
    torch.save(state, companion)
    with pytest.raises(ValueError, match='companion mismatch'):
        module.validate_capacity(report, argv)


def test_loss_monitor_skips_exclusions_not_broken_updates(tmp_path):
    module = load_script('summarize_mid_lora_loss')
    path = tmp_path / 'events.jsonl'
    rows = [{'event': 'training_sample', 'excluded': 'think missing closer'},
            {'event': 'training_sample', 'loss': 2., 'supervised_tokens': 4},
            {'event': 'training_sample'},
            {'event': 'training_sample', 'excluded': ''},
            {'event': 'training_sample', 'excluded': 'reason', 'loss': float('nan'), 'supervised_tokens': 2}]
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows) + '{"partial":')
    result = module.summary(path)
    assert result['updates'] == 1
    assert result['example_mean'] == 2.
    assert result['invalid_loss_lines'] == [3, 4, 5]


def test_runtime_capacity_policy_binds_qsa_and_offload_separately_from_adapter():
    module = load_script('mid_lora_capacity')
    config = {'checkpoint_group_size': 1, 'offload_checkpoints': False}
    options = {'packed_cache_mib': 1024, 'long_context': True, 'query_chunk_size': 128,
               'execution_checkpoint_group_size': 1, 'offload_checkpoints_runtime': True}
    original = module.execution_policy(config, **options)
    for key, value in (('query_chunk_size', 256), ('execution_checkpoint_group_size', 2),
                       ('offload_checkpoints_runtime', False)):
        assert module.execution_policy(config, **{**options, key: value}) != original
    assert config == {'checkpoint_group_size': 1, 'offload_checkpoints': False}


def test_wrapper_rejects_legacy_receipt_before_spawning(capacity_case, tmp_path, monkeypatch):
    _, _, argv, *_ = capacity_case
    root = tmp_path / 'wrapper'
    root.mkdir()
    (root / 'gpu-approval.json').write_text(json.dumps({'authorized': True, 'training_authorized': True}))
    (root / 'capacity-verified.json').write_text(json.dumps({'passed': True}))
    (root / 'training-argv.json').write_text(json.dumps(argv))
    module = load_script('run_expanded_mid_lora_training')
    monkeypatch.setattr(sys, 'argv', ['wrapper', '--root', str(root)])
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: pytest.fail('Must reject before spawning'))
    with pytest.raises(ValueError, match='legacy passed'):
        module.main()


def test_wrapper_checks_last_data_argument_before_gpu_access(capacity_case, tmp_path, monkeypatch):
    capacity, report, original_argv, *_ = capacity_case
    argv = list(original_argv)
    selected = argv[argv.index('--data') + 1]
    approved = tmp_path / 'approved.jsonl'
    approved.write_text('different approved data')
    argv[argv.index('--data') + 1] = str(approved)
    argv += ['--data', selected, '--start-sample-index', '1', '--start-sample-index', '2',
             '--initial-optimizer-steps', '3', '--initial-optimizer-steps', '4']
    parsed = capacity.validate_capacity(report, argv)
    assert (parsed.data, parsed.start_sample_index, parsed.initial_optimizer_steps) == (selected, 2, 4)
    root = tmp_path / 'wrapper'
    root.mkdir()
    (root / 'gpu-approval.json').write_text(json.dumps({'authorized': True, 'training_authorized': True,
        'approved_data_sha256': capacity.sha256(approved)}))
    (root / 'capacity-verified.json').write_text(json.dumps(report))
    (root / 'training-argv.json').write_text(json.dumps(argv))
    module = load_script('run_expanded_mid_lora_training')
    monkeypatch.setattr(sys, 'argv', ['wrapper', '--root', str(root)])
    monkeypatch.setattr(module, 'validate_capacity_gpu', lambda *a: pytest.fail('Reject data before CUDA query'))
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **k: pytest.fail('Must reject before spawning'))
    with pytest.raises(PermissionError, match='explicitly approved dataset'):
        module.main()


def test_physical_gpu_mismatch_rejected_even_at_same_cuda_index(capacity_case, monkeypatch):
    module, report, argv, *_ = capacity_case
    module.validate_capacity_gpu(report, 'cuda:0')
    different = dict(report['binding']['physical_gpu'], uuid='GPU-other')
    monkeypatch.setattr(module, 'physical_gpu_identity', lambda device: different)
    # CPU admission deliberately does not query or initialize CUDA.
    assert module.validate_capacity(report, argv).device == 'cuda:0'
    with pytest.raises(ValueError, match='Physical GPU differs'):
        module.validate_capacity_gpu(report, 'cuda:0')
    report['binding'].pop('physical_gpu')
    with pytest.raises(ValueError, match='Missing tested physical GPU'):
        module.validate_capacity_gpu(report, 'cuda:0')


def test_gpu_identity_uses_cuda_resolved_properties_and_requires_uuid(monkeypatch):
    module = load_script('mid_lora_capacity')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-second,GPU-first')
    properties = SimpleNamespace(uuid='GPU-second', name='synthetic', total_memory=1024,
                                 major=12, minor=0, multi_processor_count=1)
    calls = []
    def resolved(device):
        calls.append(str(device))
        return properties
    monkeypatch.setattr(torch.cuda, 'get_device_properties', resolved)
    assert module.physical_gpu_identity('cuda:0')['uuid'] == 'GPU-second'
    assert calls == ['cuda:0']
    del properties.uuid
    with pytest.raises(ValueError, match='UUID unavailable'):
        module.physical_gpu_identity('cuda:0')
