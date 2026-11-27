"""Validated, disk-backed training views; only row locations/hashes stay resident."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path

from .native_mid_lora_self_think import (
    example_from_record, validate_prepared_profile,
)
from .native_precomputed_think import (
    _example_identity, _json_object, _require_digest, _TEACHER_FIELDS,
    _validate_merge_manifest, validate_record,
)


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class _IndexedRows:
    """Immutable input bytes, validated before publication and hashed on access."""

    def __init__(self, path, consume, *, skip_blank=False):
        self.path = Path(path).resolve()
        self.rows = []
        digest = hashlib.sha256()
        before = _identity(self.path.stat())
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                digest.update(line)
                if not (skip_blank and not line.strip()):
                    consume(line, len(self.rows))
                    self.rows.append((offset, len(line), hashlib.sha256(line).digest()))
                offset += len(line)
        if _identity(self.path.stat()) != before:
            raise ValueError("lazy_training_file_changed")
        self.identity = before
        self.sha256 = digest.hexdigest()

    def read(self, index):
        offset, length, digest = self.rows[index]
        if _identity(self.path.stat()) != self.identity:
            raise ValueError("lazy_training_file_changed")
        with self.path.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(length)
        if hashlib.sha256(raw).digest() != digest:
            raise ValueError("lazy_training_row_changed")
        return raw.decode("utf-8")


class LazyPreparedExamples(Sequence):
    """Sequence views share a validated index, never token arrays; slices stay lazy."""

    def __init__(self, path, *, profile=None):
        splits = {"train": [], "heldout": []}
        groups, samples = {}, {}
        self.sample_indices = {}

        def consume(raw, index):
            example = example_from_record(json.loads(raw.decode("utf-8")))
            metadata = example.provenance
            split, group, sample = (metadata.get(key) for key in ("split", "task_group", "sample_hash"))
            if split not in splits or not group or not sample:
                raise ValueError("prepared_split_provenance_missing")
            if groups.setdefault(group, split) != split or samples.setdefault(sample, split) != split:
                raise ValueError("prepared_train_heldout_prefix_leakage")
            splits[split].append(index)
            self.sample_indices[sample] = index

        self._rows = _IndexedRows(path, consume, skip_blank=True)
        self._indices = range(len(self._rows.rows))
        self._splits = splits
        if profile is not None:
            # Entire original input, not just requested heldout rows, is checked.
            validate_prepared_profile(self, profile)

    @classmethod
    def _view(cls, parent, indices):
        result = object.__new__(cls)
        result._rows = parent._rows
        result._indices = indices
        result._splits = parent._splits
        result.sample_indices = parent.sample_indices
        return result

    @property
    def sha256(self):
        return self._rows.sha256

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self._view(self, self._indices[index])
        return example_from_record(json.loads(self._rows.read(self._indices[index])))

    def split(self, split):
        if split not in self._splits:
            raise ValueError("prepared_split_invalid")
        allowed = set(self._splits[split])
        return self._view(self, [index for index in self._indices if index in allowed])

    def by_sample(self, sample):
        """Root lookup used only for exact original/subset equality preflight."""
        return example_from_record(json.loads(self._rows.read(self.sample_indices[sample])))


class LazyPrecomputedThinks(Mapping):
    """Fixed-cache Mapping with exact coverage/provenance validation at construction."""

    def __init__(self, path, examples, *, prepared_data_sha256, merge_manifest=None):
        if not isinstance(examples, Sequence):
            raise TypeError("lazy_precomputed_think_requires_sequence")
        _require_digest(prepared_data_sha256)
        expected = {}
        for index, example in enumerate(examples):
            sample, _ = _example_identity(example, prepared_data_sha256)
            if sample in expected:
                raise ValueError("precomputed_think_duplicate_example")
            expected[sample] = index
        self._indices = {}
        teacher_binding = None

        def consume(raw, index):
            nonlocal teacher_binding
            record = self._parse(raw.decode("utf-8"))
            sample = _require_digest(record.get("sample_hash"))
            if sample in self._indices:
                raise ValueError("precomputed_think_duplicate_record")
            if sample not in expected:
                raise ValueError("precomputed_think_extra_record")
            validate_record(record, examples[expected[sample]], prepared_data_sha256=prepared_data_sha256)
            binding = ((record["schema"], record["source_sha256"]) if record["schema"] == "native-supplied-think-v1"
                       else (record["schema"], *(record[key] for key in _TEACHER_FIELDS)))
            if merge_manifest is None and teacher_binding is not None and binding != teacher_binding:
                raise ValueError("precomputed_think_teacher_inconsistent")
            teacher_binding = binding
            self._indices[sample] = index

        try:
            self._rows = _IndexedRows(path, consume)
        except (OSError, UnicodeError):
            raise ValueError("precomputed_think_file_unreadable") from None
        if self._indices.keys() != expected.keys():
            raise ValueError("precomputed_think_missing_records")
        if merge_manifest is not None:
            # Existing source digest, variant identity and exact row equality
            # checks run unchanged against this disk-backed Mapping.
            _validate_merge_manifest(merge_manifest, path, self, prepared_data_sha256)

    @staticmethod
    def _parse(raw):
        if not raw.strip():
            raise ValueError("precomputed_think_blank_row")
        try:
            record = json.loads(raw, object_pairs_hook=_json_object)
        except (ValueError, RecursionError):
            raise ValueError("precomputed_think_json_invalid") from None
        if not isinstance(record, dict):
            raise ValueError("precomputed_think_record_invalid")
        return record

    @property
    def sha256(self):
        return self._rows.sha256

    def __len__(self):
        return len(self._indices)

    def __iter__(self):
        return iter(self._indices)

    def __contains__(self, sample):
        return sample in self._indices

    def __getitem__(self, sample):
        return self._parse(self._rows.read(self._indices[sample]))


def load_prepared_examples_lazy(path, *, split=None, profile=None):
    examples = LazyPreparedExamples(path, profile=profile)
    return examples if split is None else examples.split(split)


def load_precomputed_thinks_lazy(path, examples, *, prepared_data_sha256, merge_manifest=None):
    return LazyPrecomputedThinks(path, examples, prepared_data_sha256=prepared_data_sha256,
                                 merge_manifest=merge_manifest)
