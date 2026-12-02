"""Causal long-data boundaries and filtered fixed-Think resume bindings."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_exo_booster.native_mid_lora_self_think import (
    _hash, example_from_record, example_to_record, load_profile_tokenizer, prepare_example,
)
from qwen_exo_booster.native_precomputed_think import make_supplied_record, validate_record
from qwen_exo_booster.native_pipeline_training import _dataset, _input


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope='module')
def profile():
    path = os.environ.get('NATIVE_MID_LORA_TEST_PROFILE')
    if not path or not Path(path).is_dir():
        pytest.skip('NATIVE_MID_LORA_TEST_PROFILE is required for real-tokenizer checks')
    tokenizer, binding = load_profile_tokenizer(path)
    vocabulary = json.loads((Path(path) / 'config.json').read_text())['text_config']['vocab_size']
    return path, tokenizer, binding, vocabulary


def test_complete_250k_prefix_is_not_replaced_by_a_short_window(profile):
    _, tokenizer, _, _ = profile
    content = 'x' + ' x' * 249999
    messages = [{'role': 'user', 'content': content}, {'role': 'assistant', 'content': 'Complete.'}]
    example = prepare_example(tokenizer, messages, 1, total_tokens=262144,
                              max_think_tokens=64, preserve_history_reasoning=True)
    decoded = tokenizer.decode(example.question_input_ids, skip_special_tokens=False)
    if content not in decoded:
        raise AssertionError('The complete original causal prefix was cropped')
    assert 250000 <= len(example.question_input_ids) <= 262144
    restored = example_from_record(example_to_record(example))
    assert restored.question_input_ids == example.question_input_ids
    assert restored.ordinary_labels == example.ordinary_labels
    assert restored.provenance['history_reasoning_policy'] == 'preserve_original_text_reasoning'
    with pytest.raises(ValueError, match='token_budget_invalid'):
        prepare_example(tokenizer, messages, 1, total_tokens=262145,
                        max_think_tokens=64, preserve_history_reasoning=True)
    with pytest.raises(ValueError, match='long_context_requires_preserved_history'):
        prepare_example(tokenizer, messages, 1, total_tokens=262144, max_think_tokens=64)


def _subset_case(tmp_path, profile):
    path, tokenizer, binding, vocabulary = profile
    examples = []
    for label in ('amber', 'blue'):
        messages = [{'role': 'user', 'content': 'Return synthetic label ' + label},
                    {'role': 'assistant', 'content': label}]
        examples.append(prepare_example(tokenizer, messages, 1, max_think_tokens=64,
            provenance={'split': 'train', 'task_group': _hash(label), 'profile_binding': binding}))
    original = tmp_path / 'original.jsonl'
    rows = [json.dumps(example_to_record(x)) + '\n' for x in examples]
    original.write_text(''.join(rows), encoding='utf-8')
    subset = tmp_path / 'subset.jsonl'
    subset.write_text(rows[0], encoding='utf-8')
    tokens = list(tokenizer.encode('Synthetic reasoning.', add_special_tokens=False)) + list(examples[0].think_termination_ids)
    record = make_supplied_record(examples[0], tokens, prepared_data_sha256=_sha(original),
        source_sha256=_hash('synthetic source'), source_reasoning_sha256=_hash('synthetic reasoning'),
        reasoning_present=True)
    cache = tmp_path / 'cache.jsonl'
    cache.write_text(json.dumps(record) + '\n', encoding='utf-8')
    training = {'prepared_sha256': _sha(subset), 'precomputed_think_sha256': _sha(cache),
        'precomputed_think_source_sha256': _sha(original), 'precomputed_think_manifest_sha256': None, 'seed': 193}
    args = SimpleNamespace(data=str(subset), profile=path, precomputed_think=str(cache),
        precomputed_think_sha256=_sha(cache),
        precomputed_think_source=None, precomputed_think_manifest=None, transfer_dataset=False, mode='train',
        sample_order=None, sample_order_sha256=None)
    return args, training, original, examples[0], record, vocabulary


def test_filtered_cache_retains_original_source_binding(profile, tmp_path):
    args, training, original, example, record, vocabulary = _subset_case(tmp_path, profile)
    dataset = _dataset(args, training)
    ids, labels, metadata = _input(args, {'progress': {'next_sample_index': 0}},
                                  dataset, 0, vocabulary, 262144)
    expected = validate_record(record, example, prepared_data_sha256=_sha(original))
    assert ids[0].tolist() == expected['input_ids']
    assert labels[0].tolist() == expected['labels']
    assert metadata['sample_hash'] == example.provenance['sample_hash']
    args.precomputed_think_source = str(original)
    assert _dataset(args, training)[4]['precomputed_think_source_sha256'] == _sha(original)
    original.write_text(original.read_text() + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='original_think_source_changed'):
        _dataset(args, training)


def test_new_dataset_transfer_is_explicit_and_checks_superset(profile, tmp_path):
    args, training, original, _, _, _ = _subset_case(tmp_path, profile)
    training['prepared_sha256'] = _hash('previous different dataset')
    with pytest.raises(ValueError, match='transfer_requires_explicit_flag'):
        _dataset(args, training)
    args.transfer_dataset = True
    args.precomputed_think_source = str(original)
    result = _dataset(args, training)
    assert result[4]['prepared_sha256'] == _sha(Path(args.data))
    assert result[4]['precomputed_think_source_sha256'] == _sha(original)
    training['prepared_sha256'] = _sha(Path(args.data))
    with pytest.raises(ValueError, match='requires_distinct_data'):
        _dataset(args, training)


def test_explicit_order_is_bound_and_cannot_repeat_a_target(profile, tmp_path):
    args, training, _, example, _, _ = _subset_case(tmp_path, profile)
    order = tmp_path / 'order.json'
    ordering = {'schema': 'native-pipeline-sample-order-v1',
        'prepared_sha256': _sha(Path(args.data)), 'indices': [0],
        'sample_hashes': [example.provenance['sample_hash']]}
    order.write_text(json.dumps(ordering))
    args.sample_order, args.sample_order_sha256 = str(order), _sha(order)
    with pytest.raises(ValueError, match='sample_order_changed_without_transfer'):
        _dataset(args, training)
    training['sample_order_sha256'] = _sha(order)
    assert _dataset(args, training)[3] == [0]
    ordering['indices'] = [0, 0]
    ordering['sample_hashes'] *= 2
    order.write_text(json.dumps(ordering))
    args.sample_order_sha256 = _sha(order)
    with pytest.raises(ValueError, match='sample_order_coverage_or_identity_mismatch'):
        _dataset(args, training)


def test_transfer_rejects_valid_think_cache_replaced_after_admission(profile, tmp_path):
    args, training, original, example, _, _ = _subset_case(tmp_path, profile)
    args.transfer_dataset = True
    args.precomputed_think_source = str(original)
    training['prepared_sha256'] = '0' * 64
    _dataset(args, training)
    tokens = list(profile[1].encode('Distinct supplied reasoning.', add_special_tokens=False))
    tokens += list(example.think_termination_ids)
    replacement = make_supplied_record(example, tokens, prepared_data_sha256=_sha(original),
        source_sha256=_hash('synthetic source'), source_reasoning_sha256=_hash('distinct reasoning'),
        reasoning_present=True)
    cache = Path(args.precomputed_think)
    cache.write_text(json.dumps(replacement) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='admitted_think_cache_changed'):
        _dataset(args, training)
    args.precomputed_think_sha256 = _sha(cache)
    assert _dataset(args, training)[4]['precomputed_think_sha256'] == args.precomputed_think_sha256
