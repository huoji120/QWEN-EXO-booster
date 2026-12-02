"""Fail-closed, first-production-update comparison against an immutable witness.

The witness is native-pipeline-first-update-witness-v1 (FirstUpdateWitness below).
All digests bind physical files. A successful check is not a COMPLETE marker;
callers must collectively admit every rank before publishing a normal checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import TypedDict

import torch

from .native_pipeline_checkpoint import (
    _validate_manifest, _validate_shard, _validate_groups, save_checkpoint_shard,
)

SCHEMA = 'native-pipeline-first-update-witness-v1'


class FileWitness(TypedDict):
    file: str
    sha256: str
    bytes: int


class RankWitness(TypedDict):
    rank: int
    checkpoint: FileWitness
    numerics: FileWitness


class FirstUpdateWitness(TypedDict):
    schema: str
    baseline_run: str
    parent_complete_sha256: str
    baseline_complete_sha256: str
    start_optimizer_step: int
    start_sample_index: int
    source: dict
    training_contract: dict
    sample_order_sha256: str
    ranks: list[RankWitness]


def _require(condition, message):
    if not condition:
        raise ValueError('first_update_guard_' + message)


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
             'invalid_sha256')
    return value


def _json(value):
    return json.loads(json.dumps(value, allow_nan=False))


def validate_options(args):
    path = getattr(args, 'training_first_update_witness', None)
    digest = getattr(args, 'training_first_update_witness_sha256', None)
    _require(bool(path) == bool(digest), 'requires_path_and_sha256')
    if not path:
        return False
    _digest(digest)
    _require(args.mode == 'train' and args.resume_directory and args.sample_order
             and not args.transfer_dataset and not args.verify_one_update and not args.export_numerics,
             'requires_production_same_data_resume')
    _require(args.training_qsa_cache_mib == 192 and args.training_qsa_reuse_kv,
             'requires_cache192_and_reuse_kv')
    _require(not args.training_expert_stream and not args.training_selective_checkpoint_policy
             and not args.training_qsa_trim_future and not args.training_qsa_topk,
             'requires_original_forward')
    return True


def tensor_digest(tensor):
    digest = hashlib.sha256()
    _require(tensor.is_contiguous(), 'noncontiguous_digest_tensor')
    for part in tensor.detach().view(-1).split(2**20):
        digest.update(part.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _same(actual, baseline, label):
    if isinstance(baseline, torch.Tensor):
        _require(isinstance(actual, torch.Tensor) and actual.shape == baseline.shape
                 and actual.dtype == baseline.dtype and actual.is_contiguous() and baseline.is_contiguous(),
                 label + '_tensor_contract')
        for a, b in zip(actual.detach().view(-1).split(2**20), baseline.detach().view(-1).split(2**20)):
            _require(torch.equal(a.cpu().contiguous().view(torch.uint8),
                                 b.cpu().contiguous().view(torch.uint8)), label + '_tensor_mismatch')
    elif isinstance(baseline, dict):
        _require(isinstance(actual, dict) and actual.keys() == baseline.keys(), label + '_keys')
        for key in baseline:
            _same(actual[key], baseline[key], label + '/' + str(key))
    elif isinstance(baseline, (tuple, list)):
        _require(type(actual) is type(baseline) and len(actual) == len(baseline), label + '_sequence')
        for index, (a, b) in enumerate(zip(actual, baseline)):
            _same(a, b, label + '/' + str(index))
    else:
        _require(type(actual) is type(baseline) and actual == baseline, label + '_mismatch')


def _file(root, receipt, expected):
    _require(isinstance(receipt, dict) and set(receipt) == {'file', 'sha256', 'bytes'}, 'file_schema')
    _require(receipt['file'] == expected and type(receipt['bytes']) is int and receipt['bytes'] > 0,
             'file_identity')
    path = (root / expected).resolve()
    _require(path.is_relative_to(root) and path.is_file(), 'file_outside_baseline')
    _require(path.stat().st_size == receipt['bytes'] and _sha(path) == _digest(receipt['sha256']),
             'file_hash_or_size')
    return path


class FirstUpdateGuard:
    def __init__(self, args, rank, state):
        witness_path = Path(args.training_first_update_witness).resolve()
        self.witness_sha256 = _digest(args.training_first_update_witness_sha256)
        _require(_sha(witness_path) == self.witness_sha256, 'witness_hash')
        witness = json.loads(witness_path.read_text(encoding='utf-8'))
        _require(isinstance(witness, dict) and set(witness) == set(FirstUpdateWitness.__annotations__)
                 and witness['schema'] == SCHEMA, 'witness_schema')
        for key in ('start_optimizer_step', 'start_sample_index'):
            _require(type(witness[key]) is int and witness[key] >= 0, 'starting_progress_type')
        self.rank = rank
        self.witness = witness
        self.witness_path = witness_path
        root = Path(witness['baseline_run'])
        _require(root.is_absolute(), 'baseline_absolute_path')
        root = root.resolve()
        output = Path(args.output).resolve()
        _require(not root.is_relative_to(output) and not output.is_relative_to(root)
                 and not witness_path.is_relative_to(output), 'baseline_output_overlap')
        _require(_sha(Path(args.resume_directory) / 'COMPLETE.json') ==
                 _digest(witness['parent_complete_sha256']), 'parent_complete_hash')
        _require(state['progress']['optimizer_step'] == witness['start_optimizer_step']
                 and state['progress']['next_sample_index'] == witness['start_sample_index'], 'starting_progress')
        _require(isinstance(witness['source'], dict) and _json(state['source']) == witness['source'], 'source')
        _require(isinstance(witness['training_contract'], dict)
                 and _json(state['training']) == witness['training_contract'], 'training_contract')
        _require(_sha(args.sample_order) == _digest(witness['sample_order_sha256'])
                 == args.sample_order_sha256 == state['training']['sample_order_sha256'], 'sample_order')
        step = witness['start_optimizer_step'] + 1
        complete_path = root / f'step-{step:06d}' / 'COMPLETE.json'
        _require(_sha(complete_path) == _digest(witness['baseline_complete_sha256']), 'baseline_complete_hash')
        manifest = json.loads(complete_path.read_text(encoding='utf-8'))
        _validate_manifest(manifest)
        _require(manifest['world_size'] == 4 and manifest['progress']['optimizer_step'] == step
                 and manifest['progress']['next_sample_index'] == witness['start_sample_index'] + 1,
                 'baseline_progress')
        ranks = witness['ranks']
        _require(isinstance(ranks, list) and len(ranks) == 4, 'rank_count')
        for index, item in enumerate(ranks):
            _require(isinstance(item, dict) and set(item) == {'rank', 'checkpoint', 'numerics'}
                     and type(item['rank']) is int and item['rank'] == index, 'rank_schema')
            checkpoint = item['checkpoint']
            committed = manifest['shards'][index]
            _require(checkpoint == {'file': f'step-{step:06d}/' + committed['file'],
                                    'sha256': committed['sha256'], 'bytes': committed['bytes']}, 'committed_receipt')
        entry = ranks[rank]
        self.checkpoint_path = _file(root, entry['checkpoint'], f'step-{step:06d}/rank-{rank:05d}.pt')
        self.numerics_path = _file(root, entry['numerics'], f'rank-{rank:02d}/numerics.pt')
        self.baseline = torch.load(self.checkpoint_path, map_location='cpu', mmap=True, weights_only=True)
        self.numerics = torch.load(self.numerics_path, map_location='cpu', mmap=True, weights_only=True)
        _validate_shard(self.baseline)
        _require(self.baseline['rank'] == rank and self.baseline['world_size'] == 4
                 and self.baseline['parameter_names'] == state['parameter_names']
                 == manifest['rank_parameter_names'][rank], 'baseline_ownership')
        for key in ('source', 'training', 'adapter_metadata', 'global_parameter_names', 'global_optimizer_groups'):
            _same(self.baseline[key], state[key], 'baseline/' + key)
        evidence = self.numerics
        _require(isinstance(evidence, dict) and set(evidence) == {
            'schema', 'parameters', 'gradients', 'loss', 'gradient_norm', 'source', 'input', 'capacity_only'}
            and evidence['schema'] == 'native-pipeline-capacity-numerics-v1'
            and evidence['capacity_only'] is False, 'numerics_schema')
        _same(evidence['source'], state['source'], 'numerics/source')
        _same(evidence['parameters'], self.baseline['adapter'], 'numerics/parameters')
        _require(isinstance(evidence['gradients'], dict) and set(evidence['gradients']) <= set(state['parameter_names']),
                 'numerics_gradient_ownership')
        for key in ('loss', 'gradient_norm'):
            _require(type(evidence[key]) is float and math.isfinite(evidence[key]), 'numerics_scalar')
        for key in ('input_sha256', 'labels_sha256'):
            _digest(evidence['input'][key])
        _require(evidence['input']['sample_index'] == witness['start_sample_index']
                 and evidence['input']['capacity_only'] is False
                 and evidence['input']['synthetic_capacity_input'] is False, 'baseline_input')
        _digest(evidence['input']['forward_output']['sha256'])

    def check_input(self, ids, labels, metadata):
        metadata['input_sha256'] = tensor_digest(ids)
        metadata['labels_sha256'] = tensor_digest(labels)
        expected = {key: value for key, value in self.numerics['input'].items() if key != 'forward_output'}
        _same(metadata, expected, 'input')

    def check_forward(self, hidden, metadata):
        metadata['forward_output'] = {'dtype': str(hidden.dtype), 'shape': list(hidden.shape),
                                      'sha256': tensor_digest(hidden)}
        _same(metadata, self.numerics['input'], 'forward')

    def check_gradients(self, parameters, active, inactive, loss, norm):
        baseline = self.numerics['gradients']
        _require(set(active) == set(baseline) and set(inactive) == set(parameters) - set(baseline), 'gradient_activity')
        for name, parameter in parameters.items():
            if name in baseline:
                _same(parameter.grad, baseline[name], 'gradient/' + name)
            else:
                _require(parameter.grad is None, 'inactive_gradient')
        _same(loss, self.numerics['loss'], 'loss')
        _same(norm, self.numerics['gradient_norm'], 'gradient_norm')

    def check_updated(self, directory, optimizer, parameters, state):
        receipt = save_checkpoint_shard(directory, optimizer, parameters, state)
        actual = torch.load(Path(directory) / receipt['file'], map_location='cpu', mmap=True, weights_only=True)
        _validate_shard(actual)
        for key in ('schema', 'rank', 'world_size', 'source', 'training', 'adapter_metadata',
                    'global_parameter_names', 'global_optimizer_groups', 'parameter_names', 'progress', 'rng', 'adapter'):
            _same(actual[key], self.baseline[key], 'updated/' + key)
        ids = _validate_groups(actual['global_optimizer_groups'], actual['global_parameter_names'], actual['training'])
        if actual['parameter_names']:
            _same(actual['optimizer']['param_groups'], self.baseline['optimizer']['param_groups'], 'adam_groups')
            for name in actual['parameter_names']:
                _same(actual['optimizer']['state'][ids[name]], self.baseline['optimizer']['state'][ids[name]], 'adam/' + name)
        else:
            _same(actual['optimizer'], self.baseline['optimizer'], 'adam')
        _require(_sha(self.witness_path) == self.witness_sha256, 'witness_changed')
        _require(_sha(self.checkpoint_path) == self.witness['ranks'][self.rank]['checkpoint']['sha256']
                 and _sha(self.numerics_path) == self.witness['ranks'][self.rank]['numerics']['sha256'], 'baseline_changed')
        return {'schema': SCHEMA, 'witness_sha256': self.witness_sha256, 'rank': self.rank,
                'optimizer_step': state['progress']['optimizer_step'], 'comparison': 'exact',
                'baseline_checkpoint_sha256': self.witness['ranks'][self.rank]['checkpoint']['sha256'],
                'baseline_numerics_sha256': self.witness['ranks'][self.rank]['numerics']['sha256'],
                'private_shard': receipt, 'checkpoint_published': False}
