"""CPU-only unit coverage for strict first-production-update admission."""
import hashlib
from types import SimpleNamespace

import pytest
import torch

from qwen_exo_booster.native_first_update_guard import (
    FirstUpdateGuard, _file, _same, tensor_digest, validate_options,
)


def _args(**changes):
    values = dict(training_first_update_witness='/private/witness.json',
                  training_first_update_witness_sha256='a' * 64, mode='train',
                  resume_directory='/private/parent', sample_order='/private/order.json',
                  transfer_dataset=False, verify_one_update=False, export_numerics=False,
                  training_qsa_cache_mib=192, training_qsa_reuse_kv=True,
                  training_expert_stream=False, training_selective_checkpoint_policy=None,
                  training_qsa_trim_future=False, training_qsa_topk=False)
    return SimpleNamespace(**(values | changes))


@pytest.mark.parametrize('changes', [
    {'training_first_update_witness_sha256': None}, {'mode': 'capacity'},
    {'transfer_dataset': True}, {'verify_one_update': True}, {'export_numerics': True},
    {'training_qsa_cache_mib': 128}, {'training_qsa_reuse_kv': False},
    {'training_qsa_topk': True}, {'training_qsa_trim_future': True},
    {'training_expert_stream': True}, {'training_selective_checkpoint_policy': {'enabled': True}},
])
def test_only_original_forward_production_configuration_is_eligible(changes):
    with pytest.raises(ValueError, match='first_update_guard_'):
        validate_options(_args(**changes))


def test_explicit_paired_witness_options():
    assert validate_options(_args())
    assert not validate_options(_args(training_first_update_witness=None,
                                     training_first_update_witness_sha256=None))


def test_exact_chunks_do_not_relax_small_or_signed_zero_changes():
    baseline = torch.zeros(2**20 + 3)
    actual = baseline.clone()
    _same(actual, baseline, 'gradient')
    actual[-1] = torch.finfo(torch.float32).tiny
    with pytest.raises(ValueError, match='tensor_mismatch'):
        _same(actual, baseline, 'gradient')
    actual[-1] = -0.0
    with pytest.raises(ValueError, match='tensor_mismatch'):
        _same(actual, baseline, 'gradient')
    assert tensor_digest(baseline) == hashlib.sha256(baseline.numpy().tobytes()).hexdigest()


def test_file_receipt_rejects_same_size_corruption(tmp_path):
    path = tmp_path / 'rank.pt'
    path.write_bytes(b'original')
    receipt = {'file': 'rank.pt', 'bytes': 8,
               'sha256': hashlib.sha256(b'original').hexdigest()}
    assert _file(tmp_path, receipt, 'rank.pt') == path
    path.write_bytes(b'changed!')
    with pytest.raises(ValueError, match='file_hash_or_size'):
        _file(tmp_path, receipt, 'rank.pt')


def test_actual_activity_and_clipped_gradient_are_required():
    guard = object.__new__(FirstUpdateGuard)
    parameter = torch.nn.Parameter(torch.ones(3))
    parameter.grad = torch.ones(3)
    guard.numerics = {'gradients': {'leaf': torch.ones(3)}, 'loss': 1.0, 'gradient_norm': 2.0}
    guard.check_gradients({'leaf': parameter}, {'leaf'}, set(), 1.0, 2.0)
    with pytest.raises(ValueError, match='gradient_activity'):
        guard.check_gradients({'leaf': parameter}, set(), {'leaf'}, 1.0, 2.0)
    parameter.grad[-1] = 0
    with pytest.raises(ValueError, match='tensor_mismatch'):
        guard.check_gradients({'leaf': parameter}, {'leaf'}, set(), 1.0, 2.0)


def test_labels_are_recomputed_not_trusted_from_metadata():
    guard = object.__new__(FirstUpdateGuard)
    ids = torch.tensor([[1, 2, 3]])
    labels = torch.tensor([[-100, 2, 3]])
    metadata = {'input_sha256': tensor_digest(ids), 'labels_sha256': tensor_digest(labels)}
    guard.numerics = {'input': dict(metadata, forward_output={})}
    guard.check_input(ids, labels, metadata.copy())
    changed = labels.clone()
    changed[0, -1] = -100
    with pytest.raises(ValueError, match='labels_sha256_mismatch'):
        guard.check_input(ids, changed, metadata.copy())
