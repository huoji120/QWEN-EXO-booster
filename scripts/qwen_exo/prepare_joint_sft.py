"""Compile a CPU-only four-turn schedule over immutable ordered supplied SFT data.

Use --start-cursor with the flat checkpoint's next_sample_index for a continuation.
The returned --steps budget counts updates, not individual assistant replies.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from qwen_exo_booster.native_joint_supervision import JointOrder, build_order
from qwen_exo_booster.native_lazy_training_data import (
    load_precomputed_thinks_lazy, load_prepared_examples_lazy,
)
from qwen_exo_booster.native_mid_lora_self_think import file_sha256


def prepare(receipt_path, receipt_sha256, profile, output, start_cursor=0):
    if file_sha256(receipt_path) != receipt_sha256:
        raise ValueError('joint_receipt_changed')
    receipt = json.loads(Path(receipt_path).read_bytes())
    if (receipt['schema'] != 'native-ordered-supplied-corpus-v1' or receipt['status'] != 'complete'
            or receipt['supervision'] != 'think_and_answer'
            or receipt['prefix_policy'] != 'complete_original_prefix_no_truncation'):
        raise ValueError('joint_requires_complete_supplied_corpus')
    sel = receipt['selection']
    order_path = Path(sel['sample_order'])
    if file_sha256(order_path) != sel['sample_order_sha256']:
        raise ValueError('joint_flat_order_changed')
    original = json.loads(order_path.read_bytes())
    train = load_prepared_examples_lazy(sel['data'], profile=profile)
    if (train.sha256 != sel['data_sha256'] or len(train) != sel['target_count']
            or len(train.split('train')) != len(train)):
        raise ValueError('joint_input_coverage_changed')
    cache = load_precomputed_thinks_lazy(sel['precomputed_think'], train, prepared_data_sha256=train.sha256)
    if cache.sha256 != sel['precomputed_think_sha256']:
        raise ValueError('joint_cache_changed')
    offset = 0
    for index, entry in enumerate(receipt['trajectories']):
        end = entry['end_index']
        if (entry['trajectory_index'] != index or entry['start_index'] != offset or end <= offset
                or entry['accepted_targets'] != end - offset or entry['assistant_targets'] != end - offset
                or train[offset].provenance['trajectory_index'] != index
                or train[end - 1].provenance['trajectory_index'] != index):
            raise ValueError('joint_trajectory_receipt_mismatch')
        offset = end
    if offset != len(train):
        raise ValueError('joint_trajectory_coverage_incomplete')
    spec = build_order(train, cache, original, sel['actual_token_lengths'], start_cursor)
    order = JointOrder(spec, train, cache)
    if order.origin != sel['sample_order_sha256'] or max(order.lengths) > sel['context_limit']:
        raise ValueError('joint_origin_or_context_mismatch')
    # Round-trip every group through the actual loader before publishing.
    for cursor in range(len(order)):
        order.assemble(train, cache, cursor)
    if file_sha256(receipt_path) != receipt_sha256 or any(
            file_sha256(sel[k]) != sel[k + '_sha256'] for k in ('sample_order', 'precomputed_think', 'data')):
        raise ValueError('joint_inputs_changed_during_preparation')
    output = Path(output).resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    dest = output / 'order.json'
    dest.write_text(json.dumps(spec, separators=(',', ':')) + '\n', encoding='utf-8', newline='\n')
    joint = {'source_order_sha256': order.origin, 'start_cursor': order.start,
             'source_ends': order.ends, 'source_count': len(train)}
    selection = dict(sel, sample_order=str(dest), sample_order_sha256=file_sha256(dest),
                     actual_token_lengths=order.lengths, target_count=len(order),
                     min_actual_tokens=min(order.lengths), max_actual_tokens=max(order.lengths), joint=joint)
    summary = {'source_targets': len(train) - start_cursor, 'updates': len(order) - start_cursor,
               'original_tokens': sum(sel['actual_token_lengths'][start_cursor:]),
               'joint_tokens': sum(order.lengths[start_cursor:]),
               'supervised_tokens': sum(order.supervised[start_cursor:]),
               'prefix_breaks_full_corpus': spec['prefix_breaks'], 'max_context': max(order.lengths),
               'sample_order_sha256': selection['sample_order_sha256'], 'training_started': False}
    result = {'schema': 'native-joint-sft-receipt-v1', 'source_receipt_sha256': receipt_sha256,
              'selection': selection, 'summary': summary}
    pending = output / 'receipt.pending.json'
    pending.write_text(json.dumps(result, separators=(',', ':')) + '\n', encoding='utf-8')
    pending.replace(output / 'receipt.json')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', required=True)
    p.add_argument('--receipt-sha256', required=True)
    p.add_argument('--profile', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--start-cursor', type=int, default=0)
    args = p.parse_args()
    os.umask(0o077)
    try:
        result = prepare(args.receipt, args.receipt_sha256, args.profile, args.output, args.start_cursor)
    except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
        # A parser exception may include private input. Only return fixed codes.
        reason = str(exc) if isinstance(exc, ValueError) and str(exc).startswith('joint_') else type(exc).__name__
        print(json.dumps({'status': 'failed', 'reason': reason}))
        return 1
    print(json.dumps(result['summary']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
