"""CPU policy/error tests only; fake counters do not prove CUDA reclamation."""
import gc
import importlib.util
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from qwen_exo_booster import native_pipeline_communication as communication
from qwen_exo_booster.native_training_allocator import (
    allocator_reclaim_threshold, reclaim_training_allocator,
    verification_allocator_precondition_bytes,
)


class AllocatorPolicyProbe:
    """A boundary protocol probe, not a CUDA memory-cleanup implementation."""

    def __init__(self, allocated=4, reserved=12, after_reserved=7, capturing=False, fail=None):
        self.allocated = allocated
        self.reserved = reserved
        self.after_reserved = after_reserved
        self.capturing = capturing
        self.fail = fail
        self.calls = []
        self.released = False

    def _call(self, name):
        self.calls.append(name)
        if self.fail == name:
            raise RuntimeError('injected_allocator_failure')

    def is_current_stream_capturing(self):
        self._call('capture')
        return self.capturing

    def memory_allocated(self, device):
        assert device == 'policy-device'
        self._call('allocated')
        return self.allocated

    def memory_reserved(self, device):
        assert device == 'policy-device'
        self._call('reserved')
        return self.after_reserved if self.released else self.reserved

    def synchronize(self, device):
        assert device == 'policy-device'
        self._call('synchronize')

    def empty_cache(self):
        self._call('empty_cache')
        self.released = True


def _admissions(monkeypatch, *, peer_error=None):
    observed = []

    def gather(error, world):
        assert world == 4
        observed.append(error)
        return [error, peer_error, None, None]

    monkeypatch.setattr(communication, 'metadata_all', gather)
    return observed


def _boundary(probe, threshold=8, **kwargs):
    return reclaim_training_allocator(probe, 'policy-device', threshold,
                                      world=4, admit=communication.admit, **kwargs)


@pytest.mark.parametrize('value', [-1, True, False, 1.5, '8192', None])
def test_cli_policy_rejects_noninteger_or_negative_threshold(value):
    with pytest.raises(ValueError, match='nonnegative_integer'):
        allocator_reclaim_threshold(value)


def test_single_node_rank_binding_preserves_gpu_order_and_rejects_aliases():
    path = Path(__file__).resolve().parents[3] / 'scripts/qwen_exo/run_native_pipeline.py'
    spec = importlib.util.spec_from_file_location('single_node_cli', path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    env = {'WORLD_SIZE': '4', 'LOCAL_WORLD_SIZE': '4', 'CUDA_VISIBLE_DEVICES': '7, 2,5,0'}
    assert [cli._local_device(dict(env, RANK=i, LOCAL_RANK=i)) for i in '0123'] == ['7', '2', '5', '0']
    valid = dict(env, RANK='2', LOCAL_RANK='2')
    for mask in ('0,1,1,3', '0,1,01,3', '0,1', '', '0,1,-1,3'):
        with pytest.raises(ValueError, match='distinct GPU'):
            cli._local_device(dict(valid, CUDA_VISIBLE_DEVICES=mask))
    for bad in ({'RANK': '1'}, {'LOCAL_WORLD_SIZE': '1'}, {'WORLD_SIZE': '8'}):
        with pytest.raises(ValueError, match='four local'):
            cli._local_device({**valid, **bad})


def test_cli_policy_is_default_off_and_uses_exact_mib():
    assert allocator_reclaim_threshold(0) == 0
    assert allocator_reclaim_threshold(8192) == 8192 * 1024 * 1024
    path = Path(__file__).resolve().parents[3] / 'scripts/qwen_exo/run_native_pipeline.py'
    spec = importlib.util.spec_from_file_location('allocator_cli_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = module.build_parser()
    required = ['--profile', 'profile', '--initial-adapter', 'adapter',
                '--training-state', 'state', '--adapter-sha256', 'a' * 64,
                '--state-sha256', 'b' * 64, '--weight-manifest', 'manifest',
                '--weight-manifest-sha256', 'c' * 64, '--output', 'private', '--mode', 'capacity']
    assert parser.parse_args(required).training_allocator_reclaim_mib == 0
    assert parser.parse_args(required + ['--training-allocator-reclaim-mib', '8192']).training_allocator_reclaim_mib == 8192
    assert parser.parse_args(required).verification_allocator_precondition_mib == 0
    assert parser.parse_args(required + ['--verification-allocator-precondition-mib', '81920']).verification_allocator_precondition_mib == 81920


def test_disabled_boundary_has_no_cuda_gc_or_collective_work(monkeypatch):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe(capturing=True)

    def forbidden_collect():
        raise AssertionError('disabled cleanup must not collect')

    monkeypatch.setattr(gc, 'collect', forbidden_collect)
    assert _boundary(probe, 0, executing=True) is None
    assert probe.calls == []
    assert admissions == []


def test_below_threshold_still_admits_without_gc_or_sync(monkeypatch):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe(reserved=11)

    def forbidden_collect():
        raise AssertionError('below-threshold cleanup must not collect')

    monkeypatch.setattr(gc, 'collect', forbidden_collect)
    report = _boundary(probe)
    assert not report['attempted']
    assert report['inactive_before_bytes'] == 7
    assert report['reclaimed_reserved_bytes'] == 0
    assert report['allocated_before_bytes'] == report['allocated_after_bytes'] == 4
    assert report['reserved_before_bytes'] == report['reserved_after_bytes'] == 11
    assert probe.calls == ['capture', 'allocated', 'reserved']
    assert admissions == [None]


@pytest.mark.parametrize('after_reserved, reclaimed', [(7, 5), (12, 0)])
def test_inclusive_threshold_and_observed_not_assumed_reclamation(monkeypatch, after_reserved, reclaimed):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe(after_reserved=after_reserved)
    report = _boundary(probe)
    assert report['attempted']
    assert report['inactive_before_bytes'] == report['threshold_bytes'] == 8
    assert report['reclaimed_reserved_bytes'] == reclaimed
    assert report['cleanup_seconds'] >= 0
    assert report['allocated_after_bytes'] == report['allocated_before_bytes'] == 4
    assert probe.calls == ['capture', 'allocated', 'reserved', 'synchronize',
                           'empty_cache', 'synchronize', 'allocated', 'reserved']
    assert admissions == [None]


@pytest.mark.parametrize('executing,capturing', [(True, False), (False, True)])
def test_live_execution_or_graph_capture_fails_through_admission(monkeypatch, executing, capturing):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe(capturing=capturing)
    with pytest.raises(RuntimeError, match='requires_idle_uncaptured_boundary'):
        _boundary(probe, executing=executing)
    assert len(admissions) == 1 and admissions[0].startswith('ValueError:')
    assert 'synchronize' not in probe.calls and 'empty_cache' not in probe.calls


@pytest.mark.parametrize('failure', ['capture', 'allocated', 'reserved', 'synchronize', 'empty_cache'])
def test_allocator_failures_reach_all_rank_admission(monkeypatch, failure):
    admissions = _admissions(monkeypatch)
    with pytest.raises(RuntimeError, match='pipeline_training_allocator_reclaim_failed'):
        _boundary(AllocatorPolicyProbe(fail=failure))
    assert admissions == ['RuntimeError: injected_allocator_failure']


def test_below_threshold_rank_rejects_peer_failure(monkeypatch):
    admissions = _admissions(monkeypatch, peer_error='RuntimeError: peer cleanup failed')
    with pytest.raises(RuntimeError, match='peer cleanup failed'):
        _boundary(AllocatorPolicyProbe(reserved=4))
    assert admissions == [None]


def test_real_gc_boundary_preserves_cpu_rng_and_live_tensors(monkeypatch):
    _admissions(monkeypatch)
    tensor = torch.arange(8, dtype=torch.float32, requires_grad=True)
    before = tensor.detach().clone()
    python_rng, torch_rng = random.getstate(), torch.get_rng_state().clone()
    cycle = []
    cycle.append(cycle)
    del cycle
    report = _boundary(AllocatorPolicyProbe())  # Uses real gc.collect, no CUDA.
    assert report['attempted']
    assert random.getstate() == python_rng
    assert torch.equal(torch.get_rng_state(), torch_rng)
    assert torch.equal(tensor.detach(), before)
    assert tensor.grad is None and tensor.requires_grad


@pytest.mark.parametrize('threshold', [False, True, -1, 1.5, None])
def test_invalid_byte_threshold_is_admitted_before_cuda_work(monkeypatch, threshold):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe()
    with pytest.raises(RuntimeError, match='invalid_threshold_bytes'):
        _boundary(probe, threshold)
    assert len(admissions) == 1 and admissions[0].startswith('ValueError:')
    assert probe.calls == []


def test_gc_failure_is_admitted_and_never_reaches_empty_cache(monkeypatch):
    admissions = _admissions(monkeypatch)
    probe = AllocatorPolicyProbe()

    def failed_collect():
        raise RuntimeError('injected_gc_failure')

    monkeypatch.setattr(gc, 'collect', failed_collect)
    with pytest.raises(RuntimeError, match='injected_gc_failure'):
        _boundary(probe)
    assert admissions == ['RuntimeError: injected_gc_failure']
    assert 'empty_cache' not in probe.calls


def _precondition_args(**changes):
    return SimpleNamespace(**(dict(verification_allocator_precondition_mib=81920,
        mode='train', verify_one_update=True, export_numerics=True, steps=1) | changes))


def test_synthetic_preconditioning_is_exact_and_default_off():
    assert verification_allocator_precondition_bytes(_precondition_args()) == 81920 * 1024 * 1024
    assert verification_allocator_precondition_bytes(SimpleNamespace()) == 0
    assert verification_allocator_precondition_bytes(_precondition_args(
        verification_allocator_precondition_mib=0, mode='capacity',
        verify_one_update=False, export_numerics=False, steps=5)) == 0


@pytest.mark.parametrize('changes', [
    {'mode': 'capacity'}, {'verify_one_update': False}, {'verify_one_update': 1},
    {'export_numerics': False}, {'export_numerics': 1}, {'steps': 2}, {'steps': True},
])
def test_synthetic_preconditioning_rejects_nonisolated_and_production_runs(changes):
    with pytest.raises(ValueError, match='requires_isolated_one_update_export'):
        verification_allocator_precondition_bytes(_precondition_args(**changes))


@pytest.mark.parametrize('value', [-1, False, True, 1.5, '81920', None])
def test_synthetic_preconditioning_rejects_invalid_sizes(value):
    with pytest.raises(ValueError, match='nonnegative_integer'):
        verification_allocator_precondition_bytes(_precondition_args(
            verification_allocator_precondition_mib=value))
