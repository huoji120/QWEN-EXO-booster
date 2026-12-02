"""Four-rank CPU ZeRO-1 tests using real differentiable LoRA projections."""
from collections import OrderedDict
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from qwen_exo_booster import native_context_optimizer as zero
from qwen_exo_booster.native_context_collectives import ContextLayout


class ProjectionReplica(torch.nn.Module):
    """Tiny real projections at each production owner boundary, not mocked grads."""

    def __init__(self, last_layer=31):
        super().__init__()
        self.tensors = OrderedDict()
        self.active = set()
        self.layers = tuple(range(16, last_layer + 1, 4))
        for layer in self.layers:
            for target in ('mlp.shared_expert.down_proj',
                           'mlp.experts.0.down_proj', 'mlp.experts.1.down_proj',
                           'mlp.experts.2.down_proj'):
                for suffix, shape in (('lora_A', (2, 3)), ('lora_B', (3, 2))):
                    name = f'model.layers.{layer}.{target}.{suffix}'
                    values = torch.arange(1, 7, dtype=torch.float32).reshape(shape) / 16
                    parameter = torch.nn.Parameter(values)
                    self.register_parameter(f'leaf_{len(self.tensors)}', parameter)
                    self.tensors[name] = parameter

    def named_adapter_tensors(self):
        return self.tensors

    def active_parameter_names(self):
        return self.active

    def optional_parameter_names(self):
        return frozenset(name for name in self.tensors if '.experts.' in name)

    def begin_step(self):
        self.zero_grad(set_to_none=True)
        self.active.clear()

    def forward(self, source_rank, step):
        route = source_rank % 2 if step == 0 else 1 + source_rank % 2
        x = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3) * (source_rank + 1) / 8
        result = torch.zeros(())
        for layer in self.layers:
            for target in ('mlp.shared_expert.down_proj', f'mlp.experts.{route}.down_proj'):
                prefix = f'model.layers.{layer}.{target}'
                a, b = prefix + '.lora_A', prefix + '.lora_B'
                self.active.update((a, b))
                result = result + F.linear(F.linear(x, self.tensors[a]), self.tensors[b]).sum() / 16
        return result


def _adam(parameters):
    return torch.optim.AdamW(parameters, lr=1.5e-5, betas=(.9, .999), eps=1e-8,
                             weight_decay=0., foreach=False)


def _worker(rank, root, rendezvous, last_layer):
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    dist.init_process_group('gloo', rank=rank, world_size=4, init_method=rendezvous,
                            timeout=timedelta(seconds=60))
    try:
        replica = ProjectionReplica(last_layer)
        reference = ProjectionReplica(last_layer)
        layout = ContextLayout((2, 2, 2, 2), rank)
        owned = zero.owned_parameters(replica.tensors, rank)
        assert owned and all(((int(name.split('.')[2]) - 16) // 4) % 4 == rank for name in owned)
        assert list(owned) == [name for name in replica.tensors if name in owned]
        optimizer = _adam(list(owned.values()))
        baseline_optimizer = _adam(list(reference.tensors.values()))

        # Startup broadcast must discard stale non-owner replicas without changing owners.
        with torch.no_grad():
            for name, parameter in replica.tensors.items():
                if name not in owned:
                    parameter.add_(rank + 5)
        zero.broadcast_parameters(replica.tensors, bucket_mib=0.0001)
        for name, parameter in replica.tensors.items():
            torch.testing.assert_close(parameter, reference.tensors[name], rtol=0, atol=0)

        for step in range(2):
            replica.begin_step()
            reference.begin_step()
            local_loss = replica(rank, step)
            local_loss.backward()
            # One uninterrupted optimizer sees the sum of the four actual local objectives.
            total = sum(reference(source_rank, step) for source_rank in range(4))
            total.backward()
            local_active = set(replica.active)
            expected_active = set(reference.active)
            before_inactive = {name: parameter.detach().clone() for name, parameter in owned.items()
                               if name not in expected_active}
            previous_state = {name: deepcopy(optimizer.state.get(parameter, {}))
                              for name, parameter in owned.items() if name not in expected_active}
            reduction = zero.reduce_gradients(replica, layout, bucket_mib=0.0001)
            assert reduction.owned_active == owned.keys() & expected_active
            assert reduction.owned_inactive == owned.keys() - expected_active
            assert reduction.global_active_count == len(expected_active)
            # Each owner must acquire gradients for routes selected only by remote ranks.
            remote_only = owned.keys() & (expected_active - local_active)
            assert remote_only
            assert reduction.buffers and all(buffer.numel() * 4 <= int(.0001 * 1024 * 1024)
                                             for buffer in reduction.buffers)
            for name, parameter in replica.tensors.items():
                if name in owned and name in expected_active:
                    torch.testing.assert_close(parameter.grad, reference.tensors[name].grad, rtol=1e-6, atol=1e-7)
                    assert any(parameter.grad.untyped_storage().data_ptr() == buffer.untyped_storage().data_ptr()
                               for buffer in reduction.buffers)
                else:
                    assert parameter.grad is None
            # SUM, not mean: a mandatory shared gradient differs from baseline/4.
            name = next(name for name in owned if '.shared_expert.' in name)
            assert not torch.allclose(owned[name].grad, reference.tensors[name].grad / 4)
            optimizer.step()
            baseline_optimizer.step()
            for name, parameter in owned.items():
                torch.testing.assert_close(parameter, reference.tensors[name], rtol=1e-6, atol=1e-7)
                actual = optimizer.state.get(parameter, {})
                expected = baseline_optimizer.state.get(reference.tensors[name], {})
                assert actual.keys() == expected.keys()
                for key in actual:
                    torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-7)
                if name in before_inactive:
                    torch.testing.assert_close(parameter, before_inactive[name], rtol=0, atol=0)
                    assert actual.keys() == previous_state[name].keys()
                    for key in actual:
                        torch.testing.assert_close(actual[key], previous_state[name][key], rtol=0, atol=0)
            zero.broadcast_parameters(replica.tensors, bucket_mib=0.0001)
            for name, parameter in replica.tensors.items():
                torch.testing.assert_close(parameter, reference.tensors[name], rtol=1e-6, atol=1e-7)

        # Cancellation distinguishes the native reverse-creation FP32 sum from
        # a reassociated collective tree, using actual projection derivatives.
        rounded = ProjectionReplica(last_layer)
        serial = ProjectionReplica(last_layer)
        scales = (1e8, -5e7, 1 / 3, 1 / 4)
        (rounded(rank, 0) * scales[rank]).backward()
        sum(serial(source, 0) * scales[source] for source in range(4)).backward()
        zero.reduce_gradients(rounded, layout, bucket_mib=0.0001)
        for name, parameter in zero.owned_parameters(rounded.tensors, rank).items():
            target = serial.tensors[name].grad
            if target is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, target, rtol=0, atol=0)

        # Local route evidence errors reject collectively before touching other gradients.
        replica.begin_step()
        replica(rank, 0).backward()
        bad_name = next(name for name in replica.active if '.shared_expert.' in name)
        if rank == 2:
            replica.tensors[bad_name].grad = None
        saved_gradients = {name: None if parameter.grad is None else parameter.grad.clone()
                           for name, parameter in replica.tensors.items()}
        with pytest.raises(RuntimeError, match='gradient_activity_mismatch'):
            zero.reduce_gradients(replica, layout)
        for name, parameter in replica.tensors.items():
            if saved_gradients[name] is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, saved_gradients[name], rtol=0, atol=0)

        replica.begin_step()
        replica(rank, 0).backward()
        saved_gradients = {name: None if parameter.grad is None else parameter.grad.clone()
                           for name, parameter in replica.tensors.items()}
        prepare = zero._prepare
        if rank == 1:
            def fail_allocate(*args, **kwargs):
                raise MemoryError('injected context bucket allocation failure')
            zero._prepare = fail_allocate
        try:
            with pytest.raises(RuntimeError, match='injected context bucket allocation failure'):
                zero.reduce_gradients(replica, layout)
        finally:
            zero._prepare = prepare
        for name, parameter in replica.tensors.items():
            if saved_gradients[name] is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, saved_gradients[name], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='CPU Gloo unavailable')
@pytest.mark.parametrize('last_layer', [31, 47])
def test_cp4_sum_owner_adam_and_broadcast(tmp_path, monkeypatch, last_layer):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    rendezvous = (tmp_path / 'rendezvous').resolve().as_uri()
    context = mp.spawn(_worker, args=(str(tmp_path), rendezvous, last_layer), nprocs=4, join=False)
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('CP4 optimizer regression exceeded 180 seconds')
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def test_ownership_rejects_names_outside_native_adapter():
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    with pytest.raises(ValueError, match='invalid_canonical_name'):
        zero.owned_parameters({'model.layers.15.mlp.shared_expert.down_proj.lora_A': parameter}, 0)
    with pytest.raises(ValueError, match='duplicate_parameter'):
        zero.owned_parameters([
            ('model.layers.16.mlp.shared_expert.down_proj.lora_A', parameter),
            ('model.layers.16.mlp.shared_expert.down_proj.lora_B', parameter)], 0)
