"""CPU-only routed Adam ages and explicit same-data epoch continuation."""
from copy import deepcopy

import pytest
import torch

from qwen_exo_booster import native_mid_lora_experiment as exp
from qwen_exo_booster.native_mid_lora import MidLoraConfig, build_persistent_mid_lora
from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture


def optimizer_for(parameters):
    return torch.optim.AdamW(list(parameters), lr=1.5e-5, betas=(.9, .999), eps=1e-8,
                             weight_decay=0., foreach=False)


def selected_loss(suffix, expert):
    suffix.zero_grad(set_to_none=True)
    module = suffix.layers[0].mlp.experts
    x = torch.arange(2 * module.hidden_size, dtype=torch.float32).reshape(2, -1) / 31
    routes = torch.full((2, 1), expert, dtype=torch.long)
    loss = module(x, routes, torch.ones(2, 1)).square().sum()
    # Shared parameters are always executed; this isolated expert test gives
    # them a deterministic differentiable objective, not fabricated gradients.
    for name, parameter in suffix._adapter_tensors().items():
        if name not in suffix.optional_parameter_names():
            loss = loss + parameter.square().sum()
    loss.backward()
    return exp._adapter_gradient_parameters(suffix)


def test_real_routed_selected_unselected_adam_save_resume(tmp_path):
    with _tiny_native_ple_fixture() as (_, model, _, _, _):
        model.requires_grad_(False)
        config = MidLoraConfig(first_layer=1, last_layer=1, rank=32, alpha=16.,
            target_modules=('gate_proj', 'up_proj', 'down_proj'), routed_rank=4, routed_alpha=8.)
        suffix = build_persistent_mid_lora(model, config)
        try:
            tensors = suffix._adapter_tensors()
            names = list(tensors)
            optional = suffix.optional_parameter_names()
            optimizer = optimizer_for(tensors.values())
            exp._initialize_optimizer_states(optimizer)
            offsets = dict.fromkeys(names, 0)
            inactive = dict.fromkeys(optional, 0)
            births = dict(offsets)
            before = {name: p.detach().clone() for name, p in tensors.items()}
            _, skipped = selected_loss(suffix, 0)
            assert skipped and all(tensors[name].grad is None for name in skipped)
            selected_b = [name for name in optional - skipped if name.endswith('lora_B')]
            assert selected_b and all(tensors[name].grad.abs().sum() > 0 for name in selected_b)
            optimizer.step()
            exp._advance_inactive_offsets(suffix, offsets, inactive)
            assert all(torch.equal(tensors[name], before[name]) for name in skipped)
            assert all(optimizer.state[tensors[name]]['step'].item() == 0 for name in skipped)
            assert all(not optimizer.state[tensors[name]]['exp_avg'].any() for name in skipped)
            assert all(not torch.equal(tensors[name], before[name]) for name in selected_b)
            adapter = tmp_path / 'adapter.safetensors'
            suffix.save_adapter(adapter)
            companion = tmp_path / 'adapter.training.pt'
            training = {'learning_rate': 1.5e-5, 'prepared_sha256': 'same-data'}
            progress = {'arm': 'self_think_sft', 'optimizer_step': 1, 'optimizer_session_step': 1,
                'next_sample_index': 1, 'accepted_example_indices': [0],
                'parameter_step_offsets': offsets, 'parameter_birth_steps': births,
                'parameter_inactive_steps': inactive}
            exp._save_training_state(companion, optimizer=optimizer, adapter_path=adapter,
                                    parameter_names=names, progress=progress, training=training)
            state = exp._load_training_state(companion, adapter_path=adapter,
                expected_training=training, optimizer_step=1, next_sample_index=1)
            # Switching routes must preserve formerly active nonzero moments.
            old_selected = optional - skipped
            previous = {name: deepcopy(optimizer.state[tensors[name]]) for name in old_selected}
            selected_loss(suffix, 1)
            optimizer.step()
            exp._advance_inactive_offsets(suffix, offsets, inactive)
            expected = {name: p.detach().clone() for name, p in tensors.items()}
            for name in old_selected:
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    assert torch.equal(previous[name][key], optimizer.state[tensors[name]][key])
            expected_states = deepcopy(optimizer.state_dict())
            suffix.load_adapter(adapter)
            resumed = optimizer_for(tensors.values())
            assert exp._restore_training_state(deepcopy(state), resumed, names) == 1
            offsets = dict(state['progress']['parameter_step_offsets'])
            inactive = dict(state['progress']['parameter_inactive_steps'])
            selected_loss(suffix, 1)
            resumed.step()
            exp._advance_inactive_offsets(suffix, offsets, inactive)
            assert all(torch.equal(tensors[name], value) for name, value in expected.items())
            for identifier, item in resumed.state_dict()['state'].items():
                assert all(torch.equal(value, expected_states['state'][identifier][key])
                           for key, value in item.items())
            exp._optimizer_parameter_steps(resumed, names, 2, offsets)
            exp._parameter_age_metadata({'optimizer_session_step': 2,
                'parameter_step_offsets': offsets, 'parameter_birth_steps': births,
                'parameter_inactive_steps': inactive}, names)
            # Route evidence, not gradNone alone, is the authority.
            selected_loss(suffix, 0)
            active = next(name for name in suffix.active_parameter_names() if name in optional)
            tensors[active].grad = None
            with pytest.raises(FloatingPointError, match='Missing or unexpected'):
                exp._adapter_gradient_parameters(suffix)
            _, skipped = selected_loss(suffix, 0)
            absent = next(iter(skipped))
            tensors[absent].grad = torch.zeros_like(tensors[absent])
            with pytest.raises(FloatingPointError, match='Missing or unexpected'):
                exp._adapter_gradient_parameters(suffix)
            corrupt_age = deepcopy(state)
            corrupt_age['progress']['parameter_inactive_steps'][absent] += 1
            with pytest.raises(ValueError, match='step offset mismatch'):
                exp._restore_training_state(corrupt_age, optimizer_for(tensors.values()), names)
            with pytest.raises(ValueError, match='parameter order'):
                exp._restore_training_state(state, optimizer_for(tensors.values()), names[::-1])
            corrupt = deepcopy(state)
            corrupt['optimizer']['state'][0]['exp_avg_sq'].fill_(-1)
            with pytest.raises(ValueError, match='Negative optimizer variance'):
                exp._restore_training_state(corrupt, optimizer_for(tensors.values()), names)
            optimizer.state[next(iter(tensors.values()))]['exp_avg'].fill_(float('nan'))
            with pytest.raises(ValueError, match='Invalid optimizer tensor'):
                exp._save_training_state(tmp_path / 'bad.pt', optimizer=optimizer, adapter_path=adapter,
                    parameter_names=names, progress={**progress, 'optimizer_step': 2,
                        'optimizer_session_step': 2, 'parameter_step_offsets': offsets,
                        'parameter_inactive_steps': inactive}, training=training)
            assert not (tmp_path / 'bad.pt').exists()
        finally:
            suffix.close()


@pytest.fixture
def epoch_parent(tmp_path):
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = optimizer_for([parameter])
    exp._initialize_optimizer_states(optimizer)
    optimizer.state[parameter]['step'].fill_(1696)
    adapter = tmp_path / 'adapter.bin'
    adapter.write_bytes(b'epoch-parent')
    companion = tmp_path / 'parent.pt'
    training = {'learning_rate': 1.5e-5, 'prepared_sha256': 'exact3453',
                'precomputed_think_sha256': 'unchanged-cache'}
    progress = {'arm': 'self_think_sft', 'optimizer_step': 4829,
                'optimizer_session_step': 1696, 'next_sample_index': 368,
                'accepted_example_indices': [1, 2]}
    exp._save_training_state(companion, optimizer=optimizer, adapter_path=adapter,
                            parameter_names=['p'], progress=progress, training=training)
    return adapter, companion, training


def test_epoch_restart_retains_parent_and_records_origin(epoch_parent):
    adapter, companion, training = epoch_parent
    state = exp._load_training_state(companion, adapter_path=adapter, expected_training=training,
        optimizer_step=4829, next_sample_index=0, restart_dataset_epoch=True)
    original = deepcopy(state['progress'])
    epoch = exp._dataset_epoch_metadata(state, restart=True, state_path=companion,
                                        prepared_sha256=training['prepared_sha256'])
    assert state['progress'] == original
    assert epoch['index'] == 1 and epoch['start_sample_index'] == 0
    assert epoch['origin']['next_sample_index'] == 368
    assert epoch['origin']['optimizer_session_step'] == 1696
    assert epoch['origin']['optimizer_step'] == 4829
    assert epoch['origin']['adapter_sha256'] == state['adapter_sha256']
    state['progress']['dataset_epoch'] = epoch
    assert exp._dataset_epoch_metadata(state, restart=False, state_path=companion,
        prepared_sha256=training['prepared_sha256']) == epoch


@pytest.mark.parametrize('change,kwargs', [({}, {}), ({'prepared_sha256': 'different'},
    {'restart_dataset_epoch': True}), ({}, {'restart_dataset_epoch': True, 'transfer_dataset': True}),
    ({'precomputed_think_sha256': 'changed-cache'}, {'restart_dataset_epoch': True})])
def test_epoch_reset_rejects_unapproved_changes(epoch_parent, change, kwargs):
    adapter, companion, training = epoch_parent
    with pytest.raises(ValueError):
        exp._load_training_state(companion, adapter_path=adapter,
            expected_training={**training, **change}, optimizer_step=4829,
            next_sample_index=0, **kwargs)


def test_epoch_restart_rejects_nonzero_new_cursor(epoch_parent):
    adapter, companion, training = epoch_parent
    with pytest.raises(ValueError, match='zero cursor'):
        exp._load_training_state(companion, adapter_path=adapter, expected_training=training,
            optimizer_step=4829, next_sample_index=368, restart_dataset_epoch=True)


def test_routed_birth1696_does_not_reset_shared_births():
    names = ['model.layers.16.mlp.shared_expert.down_proj.lora_A',
             'model.layers.16.mlp.shared_expert.gate_proj.lora_A',
             'model.layers.16.mlp.experts.0.down_proj.lora_A']
    progress = {'optimizer_session_step': 1696,
                'parameter_step_offsets': dict(zip(names, (0, 1243, 1696))),
                'parameter_birth_steps': dict(zip(names, (0, 1243, 1696))),
                'parameter_inactive_steps': {names[-1]: 0}}
    births, inactive = exp._parameter_age_metadata(progress, names)
    assert list(births.values()) == [0, 1243, 1696]
    parameters = [torch.nn.Parameter(torch.ones(1)) for _ in names]
    optimizer = optimizer_for(parameters)
    exp._initialize_optimizer_states(optimizer)
    for parameter, step in zip(parameters, (1696, 453, 0)):
        optimizer.state[parameter]['step'].fill_(step)
    assert exp._optimizer_parameter_steps(optimizer, names, 1696,
        progress['parameter_step_offsets']) == [1696, 453, 0]
    assert inactive == {names[-1]: 0}
