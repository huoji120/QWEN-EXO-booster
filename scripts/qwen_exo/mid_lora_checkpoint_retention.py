"""Prune only committed checkpoint pairs in one explicitly owned new training run."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path


class CheckpointRetention:
    def __init__(self, training, initial_step, keep_recent=10, milestone_every=100):
        self.training = Path(training).resolve()
        self.directory = self.training / 'checkpoints'
        self.initial_step = initial_step
        if type(initial_step) is not int or initial_step < 0 or keep_recent < 1 or milestone_every < 1:
            raise ValueError('Invalid retention configuration')
        self.keep_recent, self.milestone_every = keep_recent, milestone_every
        self.offset = 0
        self.pairs = {}
        self.removed = set()
        self.journal = self.training / 'checkpoint-retention.jsonl'
        if self.journal.exists():
            for line in self.journal.read_text().splitlines():
                event = json.loads(line)
                if event['event'] == 'prune_intent':
                    self.removed.add(event['step'])

    @staticmethod
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    def record(self, event):
        with self.journal.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event) + '\n');stream.flush();os.fsync(stream.fileno())

    def validate(self, row, allow_missing=False):
        step = row['optimizer_step']
        adapter = Path(row['path'])
        state = Path(row['training_state']['path'])
        expected = self.directory / f'self_think_sft-step-{step:06d}.safetensors'
        if (adapter != expected or state != expected.with_suffix('.training.pt')
                or adapter.is_symlink() or state.is_symlink()
                or adapter.parent.resolve() != self.directory.resolve()
                or state.parent.resolve() != self.directory.resolve()):
            raise ValueError('Checkpoint outside owned training directory')
        for path, digest in ((adapter,row['training_state']['adapter_sha256']),
                             (state,row['training_state']['sha256'])):
            if allow_missing and not path.exists():continue
            if not path.is_file() or self.digest(path) != digest:
                raise ValueError('Committed checkpoint digest mismatch')
        return adapter, state

    def tick(self):
        events = self.training / 'events.jsonl'
        if not events.exists():return {'committed':0,'pruned':0}
        if events.stat().st_size < self.offset:raise ValueError('Training events were truncated')
        changed = False
        with events.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                begin=stream.tell();line=stream.readline()
                if not line or not line.endswith(b'\n'):
                    self.offset=begin;break
                row=json.loads(line)
                if row.get('event') != 'adapter_checkpoint':continue
                step=row['optimizer_step']
                if row.get('arm') != 'self_think_sft' or type(step) is not int or step <= self.initial_step:
                    raise ValueError('Unexpected checkpoint arm or step')
                if step in self.pairs and self.pairs[step] != row:raise ValueError('Checkpoint event collision')
                self.pairs[step]=row;changed=True
        if not self.pairs:return {'committed':0,'pruned':0}
        ordered=sorted(self.pairs)
        if changed:self.validate(self.pairs[ordered[-1]])
        protected=set(ordered[-self.keep_recent:]) | {s for s in ordered if (s-self.initial_step)%self.milestone_every==0}
        pruned=0
        for step in ordered:
            if step in protected:continue
            row=self.pairs[step]
            if step in self.removed:
                # An interrupted intent may have removed only one file.
                paths=[Path(row['path']),Path(row['training_state']['path'])]
                if not any(p.exists() for p in paths):continue
                paths=self.validate(row,allow_missing=True)
            else:
                paths=self.validate(row)
                self.record({'event':'prune_intent','step':step,'adapter_sha256':row['training_state']['adapter_sha256'],
                             'state_sha256':row['training_state']['sha256']})
                self.removed.add(step)
            for path in paths:path.unlink(missing_ok=True)
            self.record({'event':'pruned','step':step});pruned+=1
        return {'committed':len(ordered),'pruned':pruned,'retained_steps':sorted(protected),
                'latest_step':ordered[-1],'initial_step':self.initial_step}
