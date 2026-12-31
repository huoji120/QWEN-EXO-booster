"""Real native CPU gradients, Adam continuation and independent-filesystem commits."""
from collections import OrderedDict
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open

from qwen_exo_booster import native_mid_lora_experiment as exp
from qwen_exo_booster import native_pipeline_checkpoint as checkpoint
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, build_persistent_mid_lora, collect_prefix,
)
from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _optimizer(parameters):
    return torch.optim.AdamW(list(parameters), lr=1.5e-5, betas=(.9, .999), eps=1e-8,
                             weight_decay=0., foreach=False)


def _owned(tensors, rank):
    # Keep A/B together, distributing projections from every expert to both owners.
    return OrderedDict((name, tensor) for index, (name, tensor) in enumerate(tensors.items())
                       if rank < 2 and (index // 2) % 2 == rank)


def _backward(model, suffix, ids, history, pair):
    """Execute the real native suffix/head/loss with a controlled legal top-K pair.

    Only integer route selection is controlled. Router weights, packed frozen
    experts, shared MLP, attention/GDN, upper frozen layer and loss all execute;
    no adapter gradients or model outputs are fabricated.
    """
    def choose_pair(module, args):
        hidden, indices, weights = args
        assert indices.shape[-1] == len(pair)
        selected = indices.new_tensor(pair).expand_as(indices)
        return hidden, selected, weights

    suffix.zero_grad(set_to_none=True)
    handle = suffix.layers[0].mlp.experts.register_forward_pre_hook(choose_pair)
    try:
        prefix = collect_prefix(model, ids, first_layer=1, ple_history=history)
        loss = suffix.loss(prefix, ids.clone(), chunk_size=3)
        assert torch.isfinite(loss)
        loss.backward()
        active, inactive = exp._adapter_gradient_parameters(suffix)
        assert active and inactive
        assert all(torch.isfinite(parameter.grad).all() for parameter in active)
        return inactive
    finally:
        handle.remove()


@pytest.fixture
def real_pair(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert not torch.cuda.is_initialized()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config = MidLoraConfig(first_layer=1, last_layer=1, rank=32, alpha=16.,
        target_modules=('gate_proj', 'up_proj', 'down_proj'), routed_rank=4,
        routed_alpha=8., attention_rank=16, attention_alpha=16.)
    try:
        with _tiny_native_ple_fixture() as (root, model, ids, history, _):
            model.requires_grad_(False)
            suffix = build_persistent_mid_lora(model, config)
            try:
                tensors = suffix._adapter_tensors()
                optimizer = _optimizer(tensors.values())
                exp._initialize_optimizer_states(optimizer)
                skipped = _backward(model, suffix, ids, history, (0, 1))
                optimizer.step()
                offsets = dict.fromkeys(tensors, 0)
                inactive = dict.fromkeys(suffix.optional_parameter_names(), 0)
                exp._advance_inactive_offsets(suffix, offsets, inactive)
                assert skipped == {name for name in tensors if '.mlp.experts.2.' in name}
                assert any(optimizer.state[parameter]['exp_avg'].abs().sum() > 0
                           for name, parameter in tensors.items() if name not in skipped)
                adapter = tmp_path / 'source.safetensors'
                state_path = tmp_path / 'source.training.pt'
                suffix.save_adapter(adapter)
                data_bytes = ids.numpy().tobytes() + history.numpy().tobytes()
                training = {'profile': str(root.resolve()), 'config': config.to_dict(),
                            'learning_rate': 1.5e-5, 'prepared_sha256': hashlib.sha256(data_bytes).hexdigest(),
                            'seed': 193, 'clip_norm': 1., 'fp32_linear_accumulation': False}
                progress = {'arm': 'self_think_sft', 'optimizer_step': 101,
                            'optimizer_session_step': 1, 'next_sample_index': 3,
                            'accepted_example_indices': [2], 'parameter_step_offsets': offsets,
                            'parameter_birth_steps': dict.fromkeys(tensors, 0),
                            'parameter_inactive_steps': inactive,
                            'dataset_epoch': {'index': 0, 'prepared_sha256': training['prepared_sha256'],
                                              'lineage': []}}
                exp._save_training_state(state_path, optimizer=optimizer, adapter_path=adapter,
                                         parameter_names=list(tensors), progress=progress, training=training)
                expected = {'adapter_metadata': suffix._adapter_metadata(), 'adapter_sha256': _sha(adapter),
                            'state_sha256': _sha(state_path), 'training': training}
                yield {'model': model, 'suffix': suffix, 'ids': ids, 'history': history,
                       'optimizer': optimizer, 'adapter': adapter, 'state_path': state_path,
                       'expected': expected, 'progress': deepcopy(progress), 'skipped': skipped}
            finally:
                suffix.close()
    finally:
        torch.set_num_threads(previous_threads)


def _assert_adam_equal(actual, expected):
    assert set(actual) == set(expected)
    for key in expected:
        assert torch.equal(actual[key], expected[key]), key


def test_split_next_real_native_update_matches_uninterrupted_adam(real_pair, tmp_path):
    pair = real_pair
    suffix = pair['suffix']
    tensors = suffix._adapter_tensors()
    skipped = _backward(pair['model'], suffix, pair['ids'], pair['history'], (1, 2))
    assert skipped == {name for name in tensors if '.mlp.experts.0.' in name}
    pair['optimizer'].step()
    expected_weights = {name: value.detach().clone() for name, value in tensors.items()}
    expected_adam = {name: deepcopy(pair['optimizer'].state[value]) for name, value in tensors.items()}
    offsets = deepcopy(pair['progress']['parameter_step_offsets'])
    inactive = deepcopy(pair['progress']['parameter_inactive_steps'])
    exp._advance_inactive_offsets(suffix, offsets, inactive)

    shards = []
    for rank in range(4):
        owned = _owned(tensors, rank)
        # Caller order is deliberately different; checkpoint order must remain canonical.
        optimizer, state = checkpoint.load_checkpoint_shard(pair['adapter'], pair['state_path'],
            OrderedDict(reversed(list(owned.items()))), rank, 4, pair['expected'])
        assert state['parameter_names'] == list(owned)
        assert state['adapter_metadata'] == pair['expected']['adapter_metadata']
        assert state['training'] == pair['expected']['training']
        assert (optimizer is None) == (rank >= 2)
        shards.append((optimizer, state, owned))
    resumed_skipped = _backward(pair['model'], suffix, pair['ids'], pair['history'], (1, 2))
    assert resumed_skipped == skipped
    for optimizer, state, owned in shards:
        if optimizer is not None:
            optimizer.step()
        checkpoint.advance_after_step(state, skipped.intersection(owned), 102, 4)
        assert state['progress']['optimizer_session_step'] == 2
        assert state['progress']['optimizer_step'] == 102
        assert state['progress']['next_sample_index'] == 4
        for name, parameter in owned.items():
            assert torch.equal(parameter, expected_weights[name]), name
            _assert_adam_equal(optimizer.state[parameter], expected_adam[name])
            assert state['offsets'][name] == offsets[name]
            assert state['births'][name] == 0
            if name in inactive:
                assert state['inactive'][name] == inactive[name]
            if name in pair['skipped']:
                assert optimizer.state[parameter]['step'].item() == 1
            if name in skipped:
                assert optimizer.state[parameter]['step'].item() == 1
    directory = tmp_path / 'collected-step'
    for optimizer, state, owned in shards:
        checkpoint.save_checkpoint_shard(directory, optimizer, owned, state)
    publication = checkpoint.publish_checkpoint(directory, 4)
    assert publication['manifest']['progress']['parameter_step_offsets'] == offsets
    assert publication['manifest']['progress']['parameter_inactive_steps'] == inactive
    assembled = tmp_path / 'assembled.safetensors'
    checkpoint.reassemble_adapter(directory, assembled)
    with safe_open(str(assembled), framework='pt', device='cpu') as source:
        assert json.loads(source.metadata()['native_mid_lora']) == pair['expected']['adapter_metadata']
        assert set(source.keys()) == set(expected_weights)
        for name, expected in expected_weights.items():
            assert torch.equal(source.get_tensor(name), expected)
    assert _sha(pair['adapter']) == pair['expected']['adapter_sha256']
    assert _sha(pair['state_path']) == pair['expected']['state_sha256']


@pytest.mark.parametrize('key,value', [
    ('maximize', True), ('betas', (.8, .999)), ('eps', 1e-7), ('weight_decay', .1),
    ('foreach', True), ('amsgrad', True), ('capturable', True),
    ('differentiable', True), ('fused', True), ('decoupled_weight_decay', False),
])
def test_changed_adam_algorithm_rejected_before_mutation(real_pair, tmp_path, key, value):
    pair = real_pair
    state = torch.load(pair['state_path'], map_location='cpu', mmap=True, weights_only=True)
    state['optimizer']['param_groups'][0][key] = value
    changed = tmp_path / 'changed.training.pt'
    torch.save(state, changed)
    expected = {**pair['expected'], 'state_sha256': _sha(changed)}
    owned = _owned(pair['suffix']._adapter_tensors(), 0)
    before = {name: parameter.detach().clone() for name, parameter in owned.items()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='AdamW'):
        checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4, expected)
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(parameter, before[name]) for name, parameter in owned.items())


def test_adam_representation_only_compatibility_preserves_behavior(real_pair, tmp_path):
    pair = real_pair
    source = torch.load(pair['state_path'], map_location='cpu', mmap=True, weights_only=True)
    group = source['optimizer']['param_groups'][0]
    group['betas'] = list(group['betas'])
    group.pop('decoupled_weight_decay', None)
    changed = tmp_path / 'legacy-representation.training.pt'
    torch.save(source, changed)
    owned = _owned(pair['suffix']._adapter_tensors(), 0)
    optimizer, state = checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4,
        {**pair['expected'], 'state_sha256': _sha(changed)})
    assert tuple(optimizer.param_groups[0]['betas']) == (.9, .999)
    assert optimizer.param_groups[0].get('decoupled_weight_decay', True) is True
    identifiers = dict(zip(source['parameter_names'], group['params']))
    for name, parameter in owned.items():
        _assert_adam_equal(optimizer.state[parameter], source['optimizer']['state'][identifiers[name]])
    receipt = checkpoint.save_checkpoint_shard(tmp_path / 'legacy-shard', optimizer, owned, state)
    assert receipt['sha256'] == _sha(tmp_path / 'legacy-shard' / receipt['file'])


def test_unowned_invalid_moment_is_validated_before_owned_copy(real_pair, tmp_path):
    pair = real_pair
    owned = _owned(pair['suffix']._adapter_tensors(), 0)
    original = torch.load(pair['state_path'], map_location='cpu', mmap=True, weights_only=True)
    ids = original['optimizer']['param_groups'][0]['params']
    unowned = next(index for index, name in enumerate(original['parameter_names']) if name not in owned)
    original['optimizer']['state'][ids[unowned]]['exp_avg_sq'].fill_(-1.)
    changed = tmp_path / 'negative-variance.training.pt'
    torch.save(original, changed)
    before = {name: parameter.detach().clone() for name, parameter in owned.items()}
    with pytest.raises(ValueError, match='Negative Adam variance'):
        checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4,
            {**pair['expected'], 'state_sha256': _sha(changed)})
    assert all(torch.equal(parameter, before[name]) for name, parameter in owned.items())
    assert _sha(pair['state_path']) == pair['expected']['state_sha256']


def test_training_contract_pins_execution_without_implicitly_pinning_data(real_pair, tmp_path):
    pair = real_pair
    source = torch.load(pair['state_path'], map_location='cpu', mmap=True, weights_only=True)
    source['training']['prepared_sha256'] = hashlib.sha256(b'explicit new dataset').hexdigest()
    source['progress']['dataset_epoch'] = {'index': 0,
        'prepared_sha256': source['training']['prepared_sha256'], 'lineage': []}
    source['progress']['next_sample_index'] = 0
    changed = tmp_path / 'transferred.training.pt'
    torch.save(source, changed)
    expected = {key: value for key, value in pair['expected'].items() if key != 'training'}
    expected['state_sha256'] = _sha(changed)
    expected['training_contract'] = {key: pair['expected']['training'][key]
        for key in ('config', 'seed', 'learning_rate', 'fp32_linear_accumulation')}
    owned = _owned(pair['suffix']._adapter_tensors(), 0)
    optimizer, restored = checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4, expected)
    assert optimizer is not None
    assert restored['training']['prepared_sha256'] == source['training']['prepared_sha256']
    assert restored['progress']['next_sample_index'] == 0
    assert restored['progress']['optimizer_session_step'] == 1
    with pytest.raises(ValueError, match='Training/data identity mismatch'):
        checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4,
            {**expected, 'training': pair['expected']['training']})
    before = {name: value.detach().clone() for name, value in owned.items()}
    expected['training_contract']['fp32_linear_accumulation'] = True
    with pytest.raises(ValueError, match='Training execution contract mismatch'):
        checkpoint.load_checkpoint_shard(pair['adapter'], changed, owned, 0, 4, expected)
    assert all(torch.equal(value, before[name]) for name, value in owned.items())


def _rng_snapshot():
    numpy_state = np.random.get_state()
    return {'torch': torch.get_rng_state().clone(), 'python': random.getstate(),
            'numpy': (numpy_state[0], numpy_state[1].copy(), *numpy_state[2:])}


def _assert_rng_equal(expected):
    actual = _rng_snapshot()
    assert torch.equal(actual['torch'], expected['torch'])
    assert actual['python'] == expected['python']
    assert actual['numpy'][0] == expected['numpy'][0]
    assert np.array_equal(actual['numpy'][1], expected['numpy'][1])
    assert actual['numpy'][2:] == expected['numpy'][2:]


def _distributed_worker(rank, root, adapter, state_path, expected, rendezvous):
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=90))
    try:
        host = Path(root) / f'host{rank}'
        source_dir = host / 'source'
        source_dir.mkdir(parents=True)
        local_adapter = source_dir / Path(adapter).name
        local_state = source_dir / Path(state_path).name
        shutil.copyfile(adapter, local_adapter)
        shutil.copyfile(state_path, local_state)
        # Genuine source tensors determine shape and dtype; no synthetic model schema.
        with safe_open(str(local_adapter), framework='pt', device='cpu') as source:
            tensors = OrderedDict((name, torch.nn.Parameter(source.get_tensor(name).clone()))
                                  for name in expected['adapter_metadata']['shapes'])
        # JSON metadata shapes may have sorted keys; use canonical target order.
        tensors = OrderedDict((target + suffix, tensors[target + suffix])
                              for target in expected['adapter_metadata']['targets']
                              for suffix in ('.lora_A', '.lora_B'))
        owned = _owned(tensors, rank)
        optimizer, state = checkpoint.load_checkpoint_shard(local_adapter, local_state, owned, rank, 4, expected)
        assert (optimizer is None) == (rank >= 2)
        weights = {name: parameter.detach().clone() for name, parameter in owned.items()}
        moments = {name: deepcopy(optimizer.state[parameter]) for name, parameter in owned.items()}
        torch.manual_seed(1000 + rank)
        random.seed(2000 + rank)
        np.random.seed(3000 + rank)
        saved_rng = _rng_snapshot()
        directory = host / 'step'
        committed = checkpoint.save_distributed_checkpoint(directory, optimizer, owned, state)
        assert len(committed['shards']) == 4
        assert sorted(path.name for path in directory.iterdir()) == (
            ['COMPLETE.json', 'rank-00000.pt'] if rank == 0 else [f'rank-{rank:05d}.pt'])
        assert committed['manifest']['source'] == {
            'adapter_sha256': expected['adapter_sha256'], 'state_sha256': expected['state_sha256']}
        assert len({item['adapter_path'] for item in committed['manifest']['source_locations']}) == 4
        with torch.no_grad():
            for parameter in owned.values():
                parameter.add_(17.)
        torch.rand(3)
        random.random()
        np.random.random(3)
        restored, restored_state = checkpoint.load_distributed_checkpoint(directory, owned, rank, 4, expected)
        _assert_rng_equal(saved_rng)
        assert restored_state['progress'] == committed['manifest']['progress']
        assert restored_state['training'] == expected['training']
        assert (restored is None) == (rank >= 2)
        for name, parameter in owned.items():
            assert torch.equal(parameter, weights[name])
            _assert_adam_equal(restored.state[parameter], moments[name])

        # Checkpoint publication overlaps independent collectives. Overwrite
        # every live parameter and moment while the CPU writer is in flight.
        async_dir = host / 'background'
        written = []
        writers = dist.new_group(backend='gloo', timeout=timedelta(seconds=60))
        writer = checkpoint.CheckpointWriter(writers, lambda path, receipt: written.append(receipt))
        expected_rng = _rng_snapshot()
        try:
            writer.submit(async_dir, restored, owned, restored_state)
            with torch.no_grad():
                for param in owned.values():
                    param.add_(2.)
                    restored.state[param]['exp_avg'].add_(3.)
            torch.rand(4)
            random.random()
            np.random.rand()
            # A second update cannot queue an extra snapshot, even on a fast writer.
            with pytest.raises(ValueError, match='Drain'):
                writer.submit(host / 'overrun', restored, owned, restored_state)
            dist.barrier()
            saved = writer.drain()
            assert written == [saved] and len(saved['shards']) == 4
            restored, restored_state = checkpoint.load_distributed_checkpoint(async_dir, owned, rank, 4, expected)
            _assert_rng_equal(expected_rng)
            for name, param in owned.items():
                assert torch.equal(param, weights[name])
                _assert_adam_equal(restored.state[param], moments[name])
            original = checkpoint._write_snapshot
            if rank == 1:
                def fail_write(*args):
                    raise OSError('background write failed')
                checkpoint._write_snapshot = fail_write
            try:
                writer.submit(host / 'async-failure', restored, owned, restored_state)
                with pytest.raises(RuntimeError, match='background write failed'):
                    writer.drain()
            finally:
                checkpoint._write_snapshot = original
            assert written == [saved] and not (host / 'async-failure' / 'COMPLETE.json').exists()
        finally:
            writer.close()

        # A rank-local allocation/staging failure must not mutate any other rank.
        with torch.no_grad():
            for parameter in owned.values():
                parameter.add_(23.)
        sentinels = {name: parameter.detach().clone() for name, parameter in owned.items()}
        before_rng = _rng_snapshot()
        original_stage = checkpoint._stage_owned
        if rank == 1:
            def fail_stage(*args, **kwargs):
                raise MemoryError('injected placement failure')
            checkpoint._stage_owned = fail_stage
        try:
            with pytest.raises(RuntimeError, match='injected placement failure'):
                checkpoint.load_distributed_checkpoint(directory, owned, rank, 4, expected)
        finally:
            checkpoint._stage_owned = original_stage
        assert all(torch.equal(parameter, sentinels[name]) for name, parameter in owned.items())
        _assert_rng_equal(before_rng)

        # Tamper a non-coordinator file without changing its size.
        if rank == 1:
            path = directory / 'rank-00001.pt'
            with path.open('r+b') as stream:
                stream.seek(-1, 2)
                old = stream.read(1)
                stream.seek(-1, 2)
                stream.write(bytes([old[0] ^ 1]))
        dist.barrier()
        with pytest.raises(RuntimeError, match='hash/size mismatch'):
            checkpoint.load_distributed_checkpoint(directory, owned, rank, 4, expected)
        assert all(torch.equal(parameter, sentinels[name]) for name, parameter in owned.items())
        _assert_rng_equal(before_rng)

        # Failure before one rank's durable receipt cannot publish COMPLETE.
        failed_directory = host / 'failed-step'
        original_save = checkpoint.save_checkpoint_shard
        if rank == 1:
            def fail_save(*args, **kwargs):
                raise OSError('injected shard write failure')
            checkpoint.save_checkpoint_shard = fail_save
        try:
            with pytest.raises(RuntimeError, match='injected shard write failure'):
                checkpoint.save_distributed_checkpoint(failed_directory, restored, owned, restored_state)
        finally:
            checkpoint.save_checkpoint_shard = original_save
        assert not (failed_directory / 'COMPLETE.json').exists()
        with pytest.raises(RuntimeError, match='COMPLETE.json'):
            checkpoint.load_distributed_checkpoint(failed_directory, owned, rank, 4, expected)
        assert all(torch.equal(parameter, sentinels[name]) for name, parameter in owned.items())

        # Failure of the final acknowledgment must not masquerade as no commit.
        ack_directory = host / 'ack-failed-step'
        original_gather = dist.all_gather_object
        exchanges = 0
        def fail_final_ack(*args, **kwargs):
            nonlocal exchanges
            exchanges += 1
            if exchanges == 2:
                raise OSError('injected lost commit acknowledgment')
            return original_gather(*args, **kwargs)
        dist.all_gather_object = fail_final_ack
        try:
            with pytest.raises(checkpoint.CheckpointPublicationError) as caught:
                checkpoint.save_distributed_checkpoint(ack_directory, restored, owned, restored_state)
        finally:
            dist.all_gather_object = original_gather
        error = caught.value
        if rank == 0:
            assert error.publication_status == 'committed_acknowledgment_failed'
            assert error.receipt['sha256'] == _sha(ack_directory / 'COMPLETE.json')
            assert error.receipt['bytes'] == (ack_directory / 'COMPLETE.json').stat().st_size
        else:
            assert error.publication_status == 'indeterminate'
            assert error.receipt is None
            assert not (ack_directory / 'COMPLETE.json').exists()
        # Explicit reconciliation uses the coordinator marker, never a fresh save.
        _, reconciled = checkpoint.load_distributed_checkpoint(ack_directory, owned, rank, 4, expected)
        assert reconciled['progress'] == restored_state['progress']
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='CPU Gloo unavailable')
def test_four_rank_independent_filesystems_and_collective_rejection(real_pair, tmp_path):
    rendezvous = (tmp_path / 'gloo-rendezvous').resolve().as_uri()
    context = mp.spawn(_distributed_worker,
        args=(str(tmp_path / 'hosts'), str(real_pair['adapter']), str(real_pair['state_path']),
              real_pair['expected'], rendezvous), nprocs=4, join=False)
    deadline = time.monotonic() + 240
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('Four-rank checkpoint regression exceeded its 240s deadline')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def test_parent_directory_sync_failure_cannot_issue_shard_receipt(real_pair, tmp_path, monkeypatch):
    pair = real_pair
    tensors = pair['suffix']._adapter_tensors()
    optimizer, state = checkpoint.load_checkpoint_shard(pair['adapter'], pair['state_path'],
                                                        tensors, 0, 1, pair['expected'])
    directory = tmp_path / 'new-parent' / 'step'
    calls = []
    original_sync = checkpoint._sync_directory
    def fail_parent(path):
        calls.append(Path(path))
        if Path(path) == tmp_path:
            raise OSError('injected parent fsync failure')
        return original_sync(path)
    monkeypatch.setattr(checkpoint, '_sync_directory', fail_parent)
    with pytest.raises(OSError, match='injected parent fsync failure'):
        checkpoint.save_checkpoint_shard(directory, optimizer, tensors, state)
    assert tmp_path in calls
    assert not (directory / 'rank-00000.pt').exists()
    assert not (directory / 'COMPLETE.json').exists()


def test_complete_sync_failure_has_indeterminate_publication_receipt(real_pair, tmp_path, monkeypatch):
    pair = real_pair
    tensors = pair['suffix']._adapter_tensors()
    optimizer, state = checkpoint.load_checkpoint_shard(pair['adapter'], pair['state_path'],
                                                        tensors, 0, 1, pair['expected'])
    directory = tmp_path / 'indeterminate'
    original_sync = checkpoint._sync_directory
    def fail_complete_sync(path):
        if (Path(path) / 'COMPLETE.json').exists():
            raise OSError('injected commit fsync failure')
        return original_sync(path)
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, '_sync_directory', fail_complete_sync)
        with pytest.raises(checkpoint.CheckpointPublicationError) as caught:
            checkpoint.save_distributed_checkpoint(directory, optimizer, tensors, state)
    error = caught.value
    assert error.publication_status == 'indeterminate'
    assert Path(error.path) == directory / 'COMPLETE.json'
    assert error.receipt['sha256'] == _sha(directory / 'COMPLETE.json')
    assert error.receipt['bytes'] == (directory / 'COMPLETE.json').stat().st_size
    # Consumer must not overwrite/retry an indeterminate publication as a fresh save.
    with pytest.raises(RuntimeError, match='already committed'):
        checkpoint.save_distributed_checkpoint(directory, optimizer, tensors, state)
    # After explicitly reconciling the visible receipt, a complete valid set loads.
    restored, restored_state = checkpoint.load_distributed_checkpoint(directory, tensors, 0, 1, pair['expected'])
    assert restored is not None
    assert restored_state['progress']['optimizer_step'] == 101
