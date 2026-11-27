"""CPU admission gates for captured-policy GRPO; no real trajectories."""
from types import SimpleNamespace
import json

import pytest
import torch

from qwen_exo_booster.native_grpo_training import run_training, score_batch


def test_training_requires_both_explicit_authorizations(tmp_path):
    for gpu, training in ((False, False), (True, False), (False, True)):
        with pytest.raises(PermissionError):
            run_training(batch_path='absent', profile='absent', initial_adapter='absent',
                         reference_adapter='absent', output=tmp_path / 'out',
                         authorize_gpu=gpu, authorize_training=training)
        assert not (tmp_path / 'out').exists()


def test_policy_mismatch_stops_before_reference_switch_or_updates(tmp_path, monkeypatch):
    import qwen_exo_booster.native_grpo_training as module
    adapter = tmp_path / 'adapter'
    adapter.write_bytes(b'identity')
    suffix = SimpleNamespace(load_adapter=lambda path: None)
    batch = {'groups': [{'rollouts': [{'rollout_id': 'r', 'steps': [
        {'old_logprobs': [-2.0]},
    ]}]}]}
    monkeypatch.setattr(module, '_score', lambda *args: torch.tensor([-1.0]))
    with pytest.raises(ValueError, match='old_policy_backend_mismatch'):
        score_batch(object(), suffix, batch, adapter, adapter)


def test_reference_scores_are_not_replaced_with_rounded_old_scores(tmp_path, monkeypatch):
    import qwen_exo_booster.native_grpo_training as module
    adapter = tmp_path / 'adapter'
    adapter.write_bytes(b'identity')
    suffix = SimpleNamespace(load_adapter=lambda path: None)
    batch = {'groups': [{'rollouts': [{'rollout_id': 'r', 'steps': [
        {'old_logprobs': [-1.00001]},
    ]}]}]}
    monkeypatch.setattr(module, '_score', lambda *args: torch.tensor([-1.0]))
    scores, error = score_batch(object(), suffix, batch, adapter, adapter)
    assert 0 < error < 1e-4
    assert scores[('r', 0)]['reference'].item() == -1.0
    assert scores[('r', 0)]['old'].item() != -1.0


@pytest.mark.parametrize('defect', ['none', 'actor_rank32', 'reference_rank32', 'reference_group',
                                  'reference_shape', 'reference_nonfinite', 'reference_base'])
def test_cpu_admission_validates_both_adapter_envelopes(tmp_path, monkeypatch, defect):
    from safetensors.torch import save_file
    from qwen_exo_booster import native_grpo_training as module
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    text = {'hidden_size': 2, 'shared_expert_intermediate_size': 3,
            'num_hidden_layers': 48, 'vocab_size': 8, 'max_position_embeddings': 32768}
    (tmp_path / 'config.json').write_text(json.dumps({'text_config': text}))
    identity = {'fixture': 'base'}
    monkeypatch.setattr(NativePLEIdentity, 'from_profile', lambda path: SimpleNamespace(to_dict=lambda: identity))
    monkeypatch.setattr(module, 'tokenizer_sha256', lambda profile: 'tokenizer')
    monkeypatch.setattr(module, 'load_mid_lora_reference', lambda *a, **k: pytest.fail('Full model must not load'))
    paths = []
    for role in ('actor', 'reference'):
        rank = 32 if defect == role + '_rank32' else 8
        config = MidLoraConfig(rank=rank, checkpoint_group_size=2 if defect == role + '_group' else 1)
        targets = _targets(config)
        shapes = {target + suffix: shape for target in targets
                  for suffix, shape in (('.lora_A', [rank, 3]), ('.lora_B', [2, rank]))}
        tensors = {name: torch.zeros(shape) for name, shape in shapes.items()}
        if defect == role + '_shape':
            tensors[next(iter(tensors))] = torch.zeros(1, 1)
        if defect == role + '_nonfinite':
            tensors[next(iter(tensors))][0, 0] = float('nan')
        metadata = {'schema': 'native-mid-lora-shared-down-' + ('v3-fp32-block8' if rank == 32 else 'v2-fp32'),
                    'identity': {'wrong': 'base'} if defect == role + '_base' else identity,
                    'config': config.to_dict(), 'targets': targets, 'shapes': shapes,
                    'adapter_dtype': 'torch.float32',
                    'weight_reference': 'frozen NVFP4 decoded W4A16, not serving W4A4'}
        path = tmp_path / (role + '.safetensors')
        save_file(tensors, str(path), metadata={'native_mid_lora': json.dumps(metadata)})
        paths.append(path)
    batch = {'group_size': 10, 'max_tokens': 8,
             'actor': {'profile_config_sha256': module.file_sha256(tmp_path / 'config.json'),
                       'tokenizer_sha256': 'tokenizer', 'adapter_sha256': module.file_sha256(paths[0])},
             'groups': [{'rollouts': [{'advantage': 1., 'final_input_ids': [1], 'steps': []}]}]}
    monkeypatch.setattr(module, 'load_batch', lambda path: batch)
    if defect == 'none':
        assert module.validate_training_inputs('batch', tmp_path, *paths) == (batch, module.file_sha256(paths[1]))
    else:
        with pytest.raises(ValueError):
            module.validate_training_inputs('batch', tmp_path, *paths)
