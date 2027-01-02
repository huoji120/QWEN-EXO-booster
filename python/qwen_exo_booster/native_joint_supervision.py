"""Joint supervision of adjacent, token-identical causal prefixes, never concatenation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from .native_mid_lora_self_think import _hash
from .native_precomputed_think import validate_record

SCHEMA = 'native-pipeline-joint-order-v1'
MAX_TURNS = 4


def _source(example, record, prepared_sha):
    p = example.provenance
    if (record.get('schema') != 'native-supplied-think-v1'
            or record.get('supervision') != 'think_and_answer'
            or record.get('source_sha256') != p.get('source_manifest_sha256')
            or record.get('source_reasoning_sha256') != p.get('source_reasoning_sha256')
            or record.get('reasoning_present') is not p.get('source_reasoning_present')
            or p.get('split') != 'train' or example.generation_input_ids is not None
            or p.get('prefix_policy') != 'complete_original_prefix_no_truncation'
            or p.get('history_reasoning_policy') != 'preserve_original_text_reasoning'):
        raise ValueError('joint_requires_ordered_supplied_history')
    assembled = validate_record(record, example, prepared_data_sha256=prepared_sha)
    key = (p['source_manifest_sha256'], p['source_file_index'], p['source_line'],
           p['source_record_sha256'], p['trajectory_index'], p['task_group'])
    start = len(example.question_input_ids)
    if not start or p['teacher_target_original_index'] != p['target_index']:
        raise ValueError('joint_source_position_invalid')
    labels = assembled['labels']
    count = len(labels) - labels.count(-100)
    if count <= 0 or labels[0] != -100:
        raise ValueError('joint_source_labels_invalid')
    return _Turn(key, p['target_index'], start, assembled['input_ids'], labels, count, p['sample_hash'])


@dataclass
class _Turn:
    key: tuple
    target: int
    start: int
    ids: list[int]
    labels: list[int]
    count: int
    sample: str

    def extends(self, previous):
        # A length match alone is insufficient: templates can re-tokenize even
        # the empty reasoning boundary when a reply becomes history.
        n = len(previous.ids)
        return (self.key == previous.key and self.target > previous.target and self.start >= n
                and self.ids[:n] == previous.ids)


def _turn(train, cache, i):
    example = train[i]
    return _source(example, cache[example.provenance['sample_hash']], train.sha256)


def build_order(train, cache, original, lengths, start_cursor=0):
    """Keep consumed examples as singleton slots so old optimizer cursors still line up."""
    count = len(train)
    if (not 0 <= start_cursor < count or len(lengths) != count
            or original.get('schema') != 'native-pipeline-sample-order-v1'
            or original.get('indices') != list(range(count))
            or original.get('prepared_sha256') != train.sha256
            or len(original['sample_hashes']) != count):
        raise ValueError('joint_requires_complete_physical_order')
    ends, tokens, supervised = [], [], []
    previous = None
    width = breaks = 0
    for i in range(count):
        turn = _turn(train, cache, i)
        if turn.sample != original['sample_hashes'][i] or len(turn.ids) != lengths[i]:
            raise ValueError('joint_corpus_order_or_length_mismatch')
        same = previous is not None and turn.key == previous.key
        if previous is None:
            if turn.key[4] != 0:
                raise ValueError('joint_first_trajectory_invalid')
        elif same:
            if turn.target <= previous.target:
                raise ValueError('joint_targets_not_chronological')
        elif turn.key[4] != previous.key[4] + 1:
            raise ValueError('joint_trajectory_order_invalid')
        compatible = same and turn.extends(previous)
        if same and not compatible:
            breaks += 1
        if i <= start_cursor or not compatible or width == MAX_TURNS:
            ends.append(i + 1)
            tokens.append(len(turn.ids))
            supervised.append(turn.count)
            width = 1
        else:
            ends[-1] = i + 1
            tokens[-1] = len(turn.ids)
            supervised[-1] += turn.count
            width += 1
        previous = turn
    return {'schema': SCHEMA, 'source_order': original, 'cache_sha256': cache.sha256,
            'start_cursor': start_cursor, 'source_ends': ends, 'tokens': tokens,
            'supervised': supervised, 'prefix_breaks': breaks}


class JointOrder:
    """The training cursor indexes updates. source_ends maps it to original rows."""

    def __init__(self, spec, train, cache):
        original = spec['source_order']
        self.ends = spec['source_ends']
        self.lengths = spec['tokens']
        self.supervised = spec['supervised']
        self.start = spec['start_cursor']
        if (spec['schema'] != SCHEMA or spec['cache_sha256'] != cache.sha256
                or original.get('schema') != 'native-pipeline-sample-order-v1'
                or original['prepared_sha256'] != train.sha256
                or any(type(i) is not int for i in original['indices'])
                or original['indices'] != list(range(len(train)))
                or original['sample_hashes'] != [x.provenance['sample_hash'] for x in train]
                or type(self.start) is not int or not 0 <= self.start < len(self.ends)
                or not self.ends or self.ends[-1] != len(train)):
            raise ValueError('joint_order_binding_mismatch')
        prior = 0
        for end, n, valid in zip(self.ends, self.lengths, self.supervised, strict=True):
            if (any(type(x) is not int for x in (end, n, valid)) or not 0 < valid < n <= 262144
                    or not 1 <= end - prior <= MAX_TURNS or (prior < self.start and end != prior + 1)):
                raise ValueError('joint_order_invalid_interval')
            prior = end
        # The original ordered-corpus publisher uses compact JSON with a final LF.
        raw = json.dumps(original, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
        self.origin = hashlib.sha256(raw.encode()).hexdigest()

    def __len__(self):
        return len(self.ends)

    def source_cursor(self, cursor):
        if type(cursor) is not int or not 0 <= cursor <= len(self):
            raise ValueError('joint_cursor_outside_order')
        return self.ends[cursor - 1] if cursor else 0

    def assemble(self, train, cache, cursor):
        start, end = self.source_cursor(cursor), self.source_cursor(cursor + 1)
        # Only keep one full sequence and the current source row resident. Each
        # older turn contributes its original, disjoint label suffix exactly once.
        last = _turn(train, cache, end - 1)
        labels = last.labels
        next_start, next_target = last.start, last.target
        hashes = [last.sample]
        for i in range(end - 2, start - 1, -1):
            turn = _turn(train, cache, i)
            n = len(turn.ids)
            if (turn.key != last.key or turn.target >= next_target or n > next_start
                    or last.ids[:n] != turn.ids):
                raise ValueError('joint_prefix_or_trajectory_changed')
            labels[turn.start:n] = turn.labels[turn.start:]
            next_start, next_target = turn.start, turn.target
            hashes.append(turn.sample)
            del turn
        if (len(last.ids) != self.lengths[cursor]
                or len(labels) - labels.count(-100) != self.supervised[cursor]):
            raise ValueError('joint_coverage_mismatch')
        return last.ids, labels, {'example_index': cursor, 'sample_hash': _hash(hashes[::-1]),
                                 'source_start': start, 'source_end': end, 'joint_turns': end - start}
