"""Summarize native-LoRA loss metadata without reading or exposing token content."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path


def summary(path, windows=(20, 100)):
    count = total_tokens = 0
    loss_sum = weighted_sum = 0.0
    recent = {size: deque(maxlen=size) for size in windows}
    groups = defaultdict(lambda: {'count': 0, 'loss_sum': 0.0, 'tokens': 0, 'weighted_sum': 0.0})
    latest = None
    invalid = []
    fixed_by_revision = defaultdict(list)
    periodic = []
    # A writer may leave an incomplete final physical line; never count it.
    with Path(path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.endswith('\n'):
                break
            event = json.loads(line)
            if event.get('event') == 'fixed_loss_diagnostic':
                value = event.get('loss')
                if type(value) not in (int, float) or not math.isfinite(value):
                    invalid.append(line_number)
                else:
                    fixed_by_revision[event['adapter_revision']].append(value)
            if event.get('event') == 'periodic_fixed_loss_summary':
                periodic.append(event)
            if event.get('event') != 'training_sample':
                continue
            # Exclusion is an attempted sample, not a completed optimizer update.
            # Only the trainer's explicit nonempty reason can bypass loss checks.
            if (isinstance(event.get('excluded'), str) and event['excluded']
                    and 'loss' not in event and 'adapter_revision_after' not in event):
                continue
            loss, tokens = event.get('loss'), event.get('supervised_tokens')
            if (type(loss) not in (int, float) or not math.isfinite(loss)
                    or type(tokens) is not int or tokens <= 0):
                invalid.append(line_number)
                continue
            provenance = event.get('provenance', {})
            cache = event.get('precomputed_think', {})
            # Do not blend teacher answer-only and supplied Think+answer losses.
            origin = provenance.get('source_sha256', 'unknown')
            policy = cache.get('supervision') or provenance.get('supplied_supervision') or 'answer_only'
            key = str(origin) + ':' + str(policy)
            count += 1
            total_tokens += tokens
            loss_sum += loss
            weighted_sum += loss * tokens
            for values in recent.values():
                values.append((loss, tokens))
            group = groups[key]
            group['count'] += 1
            group['loss_sum'] += loss
            group['tokens'] += tokens
            group['weighted_sum'] += loss * tokens
            latest = {'sample_index': event.get('sample_index'), 'loss': loss,
                      'supervised_tokens': tokens, 'seconds': event.get('seconds'),
                      'gradient_norm_before_clip': event.get('gradient_norm_before_clip'),
                      'adapter_revision_after': event.get('adapter_revision_after')}
    def means(values):
        return {'count': len(values),
                'example_mean': sum(x for x, _ in values) / len(values) if values else None,
                'token_weighted_mean': sum(x*n for x, n in values) / sum(n for _, n in values) if values else None}
    return {'updates': count, 'latest': latest, 'supervised_tokens': total_tokens,
            'example_mean': loss_sum / count if count else None,
            'token_weighted_mean': weighted_sum / total_tokens if total_tokens else None,
            'windows': {str(n): means(values) for n, values in recent.items()},
            'source_policy': {key: {'updates': value['count'],
                'example_mean': value['loss_sum'] / value['count'],
                'token_weighted_mean': value['weighted_sum'] / value['tokens'],
                'supervised_tokens': value['tokens']} for key, value in sorted(groups.items())},
            'invalid_loss_lines': invalid,
            'fixed_example_loss': {key: {'count': len(values), 'mean': sum(values)/len(values)}
                                   for key, values in fixed_by_revision.items()},
            'periodic_fixed_loss': periodic,
            'interpretation': 'Changing-example training losses, not matched evaluation or proof of task improvement.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    result = summary(args.events)
    serialized = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        path = Path(args.output)
        temporary = path.with_suffix(path.suffix + '.partial')
        temporary.write_text(serialized, encoding='utf-8')
        temporary.replace(path)
    print(serialized)


if __name__ == '__main__':
    main()
