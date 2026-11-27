"""Explicit learning-rate changes must preserve real Adam continuation state."""
from copy import deepcopy

import pytest
import torch

from qwen_exo_booster.native_mid_lora_experiment import (
    _load_training_state, _restore_training_state, _save_training_state,
)


def make_optimizer(parameter, lr):
    return torch.optim.AdamW([parameter], lr=lr, betas=(.9, .999), eps=1e-8,
                             weight_decay=0., foreach=False)


@pytest.fixture
def checkpoint(tmp_path):
    p = torch.nn.Parameter(torch.tensor([.7, -.2]))
    optimizer = make_optimizer(p, 1e-5)
    for gradient in ([.3, -.4], [-.2, .6]):
        p.grad = torch.tensor(gradient)
        optimizer.step()
    adapter = tmp_path / 'adapter.bin'
    adapter.write_bytes(b'synthetic-adapter-binding')
    companion = tmp_path / 'training.pt'
    training = {'learning_rate': 1e-5, 'prepared_sha256': 'original-data', 'seed': 193}
    progress = {'arm': 'self_think_sft', 'optimizer_step': 49,
                'optimizer_session_step': 2, 'next_sample_index': 2}
    _save_training_state(companion, optimizer=optimizer, adapter_path=adapter,
                         parameter_names=['p'], progress=progress, training=training)
    return p, optimizer, adapter, companion, training


def load(checkpoint, lr, **kwargs):
    _, _, adapter, companion, training = checkpoint
    return _load_training_state(companion, adapter_path=adapter,
        expected_training={**training, 'learning_rate': lr},
        optimizer_step=49, next_sample_index=2, **kwargs)


def test_explicit_lr_change_matches_uninterrupted_adam_and_normal_resume(checkpoint, tmp_path):
    original, control, adapter, _, _ = checkpoint
    state = load(checkpoint, 1.5e-5, override_learning_rate=True)
    resumed = torch.nn.Parameter(original.detach().clone())
    optimizer = make_optimizer(resumed, 1.5e-5)
    rng = state['rng']['torch_cpu'].clone()
    assert _restore_training_state(state, optimizer, ['p'], override_learning_rate=True) == 2
    assert torch.equal(torch.get_rng_state(), rng)
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        assert torch.equal(optimizer.state[resumed][key], control.state[original][key])
    assert optimizer.param_groups[0]['lr'] == 1.5e-5
    assert state['optimizer']['param_groups'][0]['lr'] == 1e-5
    control.param_groups[0]['lr'] = 1.5e-5
    for p in (original, resumed):
        p.grad = torch.tensor([.8, -.1])
    control.step()
    optimizer.step()
    torch.testing.assert_close(original, resumed, rtol=0, atol=0)
    companion = tmp_path / 'new.training.pt'
    _save_training_state(companion, optimizer=optimizer, adapter_path=adapter,
        parameter_names=['p'], progress={'arm': 'self_think_sft', 'optimizer_step': 50,
        'optimizer_session_step': 3, 'next_sample_index': 3},
        training={'learning_rate': 1.5e-5, 'prepared_sha256': 'original-data', 'seed': 193})
    saved = _load_training_state(companion, adapter_path=adapter,
        expected_training={'learning_rate': 1.5e-5, 'prepared_sha256': 'original-data', 'seed': 193},
        optimizer_step=50, next_sample_index=3)
    restored = make_optimizer(torch.nn.Parameter(resumed.detach().clone()), 1.5e-5)
    assert _restore_training_state(saved, restored, ['p']) == 3


def test_implicit_lr_change_rejected(checkpoint):
    with pytest.raises(ValueError, match='learning_rate'):
        load(checkpoint, 1.5e-5)
    state = load(checkpoint, 1e-5)
    optimizer = make_optimizer(torch.nn.Parameter(checkpoint[0].detach().clone()), 1.5e-5)
    with pytest.raises(ValueError, match='lr'):
        _restore_training_state(state, optimizer, ['p'])
    assert not optimizer.state


@pytest.mark.parametrize('lr', [0., -1e-5, float('nan'), float('inf'), .01, 1e-5])
def test_invalid_or_unchanged_override_rejected(checkpoint, lr):
    with pytest.raises(ValueError, match='Learning-rate override'):
        load(checkpoint, lr, override_learning_rate=True)


def test_lr_override_does_not_admit_other_hyperparameter_changes(checkpoint):
    state = load(checkpoint, 1.5e-5, override_learning_rate=True)
    optimizer = make_optimizer(torch.nn.Parameter(checkpoint[0].detach().clone()), 1.5e-5)
    optimizer.param_groups[0]['betas'] = (.8, .999)
    with pytest.raises(ValueError, match='betas'):
        _restore_training_state(state, optimizer, ['p'], override_learning_rate=True)
    assert not optimizer.state


def test_saved_rate_binding_tampering_rejected(checkpoint):
    state = deepcopy(load(checkpoint, 1.5e-5, override_learning_rate=True))
    state['optimizer']['param_groups'][0]['lr'] = 2e-5
    optimizer = make_optimizer(torch.nn.Parameter(checkpoint[0].detach().clone()), 1.5e-5)
    with pytest.raises(ValueError, match='disagrees'):
        _restore_training_state(state, optimizer, ['p'], override_learning_rate=True)
    assert not optimizer.state


def expanded_state(checkpoint):
    state = deepcopy(load(checkpoint, 1e-5))
    state['parameter_names'] = ['p', 'new']
    state['optimizer']['param_groups'][0]['params'] = [0, 1]
    state['optimizer']['state'][1] = {key: torch.zeros_like(value)
                                    for key, value in state['optimizer']['state'][0].items()}
    state['progress']['parameter_step_offsets'] = {'p': 0, 'new': 2}
    state['progress']['parameter_birth_steps'] = {'p': 0, 'new': 2}
    state['progress']['parameter_inactive_steps'] = {}
    return state


def expanded_optimizer(checkpoint):
    old = torch.nn.Parameter(checkpoint[0].detach().clone())
    new = torch.nn.Parameter(torch.zeros_like(old))
    optimizer = torch.optim.AdamW([old, new], lr=1e-5, betas=(.9, .999), eps=1e-8,
                                  weight_decay=0., foreach=False)
    return old, new, optimizer


def test_expanded_adam_preserves_old_moments_and_new_birth_offset(checkpoint, tmp_path):
    state = expanded_state(checkpoint)
    old, new, optimizer = expanded_optimizer(checkpoint)
    assert _restore_training_state(state, optimizer, ['p', 'new']) == 2
    control = checkpoint[1]
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        assert torch.equal(optimizer.state[old][key], control.state[checkpoint[0]][key])
        assert not optimizer.state[new][key].any()
    for parameter in (old, checkpoint[0]):
        parameter.grad = torch.tensor([.4, -.7])
    new.grad = torch.tensor([0., 0.])
    optimizer.step()
    control.step()
    torch.testing.assert_close(old, checkpoint[0], rtol=0, atol=0)
    assert optimizer.state[old]['step'].item() == 3
    assert optimizer.state[new]['step'].item() == 1
    companion = tmp_path / 'expanded.training.pt'
    _save_training_state(companion, optimizer=optimizer, adapter_path=checkpoint[2],
        parameter_names=['p', 'new'], progress={**state['progress'], 'optimizer_step': 50,
        'optimizer_session_step': 3, 'next_sample_index': 3}, training=state['training'])
    saved = _load_training_state(companion, adapter_path=checkpoint[2],
        expected_training=state['training'], optimizer_step=50, next_sample_index=3)
    assert saved['progress']['parameter_step_offsets'] == {'p': 0, 'new': 2}
    _, _, next_optimizer = expanded_optimizer(checkpoint)
    assert _restore_training_state(saved, next_optimizer, ['p', 'new']) == 3


@pytest.mark.parametrize('offsets', [{'p': 0}, {'p': 0, 'new': -1}, {'p': 0, 'new': 3},
                                     {'p': 0, 'new': True}, {'p': 0, 'new': 1}])
def test_bad_parameter_offsets_rejected_before_mutation(checkpoint, offsets):
    state = expanded_state(checkpoint)
    state['progress']['parameter_step_offsets'] = offsets
    _, _, optimizer = expanded_optimizer(checkpoint)
    with pytest.raises(ValueError, match='step'):
        _restore_training_state(state, optimizer, ['p', 'new'])
    assert not optimizer.state


def test_unstepped_parameters_reject_nonzero_adam_moments(checkpoint):
    state = expanded_state(checkpoint)
    state['optimizer']['state'][1]['exp_avg'][0] = 1.
    _, _, optimizer = expanded_optimizer(checkpoint)
    with pytest.raises(ValueError, match='nonzero moments'):
        _restore_training_state(state, optimizer, ['p', 'new'])
    assert not optimizer.state


def test_manifest_change_requires_explicit_distinct_dataset_transfer(checkpoint):
    _, _, adapter, companion, training = checkpoint
    expected = {**training, 'prepared_sha256': 'merged-data',
                'precomputed_think_manifest_sha256': 'merged-manifest'}
    state = _load_training_state(companion, adapter_path=adapter, expected_training=expected,
        optimizer_step=49, next_sample_index=0, transfer_dataset=True)
    assert state['training']['prepared_sha256'] == 'original-data'
    assert state['training'].get('precomputed_think_manifest_sha256') is None
    with pytest.raises(ValueError, match='precomputed_think_manifest_sha256'):
        _load_training_state(companion, adapter_path=adapter,
            expected_training={**training, 'precomputed_think_manifest_sha256': 'new-manifest'},
            optimizer_step=49, next_sample_index=2)
    with pytest.raises(ValueError, match='distinct data hashes'):
        _load_training_state(companion, adapter_path=adapter,
            expected_training={**training, 'precomputed_think_manifest_sha256': 'new-manifest'},
            optimizer_step=49, next_sample_index=0, transfer_dataset=True)


def test_save_rejects_incorrect_parameter_step_offset(checkpoint, tmp_path):
    _, optimizer, adapter, _, training = checkpoint
    with pytest.raises(ValueError, match='step mismatch'):
        _save_training_state(tmp_path / 'bad.training.pt', optimizer=optimizer,
            adapter_path=adapter, parameter_names=['p'], training=training,
            progress={'optimizer_session_step': 2, 'parameter_step_offsets': {'p': 1}})
    assert not (tmp_path / 'bad.training.pt').exists()
    assert not (tmp_path / 'bad.training.pt.partial').exists()
