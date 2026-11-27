"""Synthetic lazy data contracts; no GPU, tokenizer downloads or private text."""
from dataclasses import replace
import gc
import json
import weakref

import pytest

from qwen_exo_booster import native_lazy_training_data as lazy
from qwen_exo_booster.native_mid_lora_self_think import (
    ADAPTER_POLICY, PreparedExample, _hash, example_to_record, file_sha256,
    generation_plan, load_prepared_examples,
)
from qwen_exo_booster.native_precomputed_think import make_supplied_record, validate_record


def _example(index, *, split="train", recovered=False):
    question, answer, ordinary = (1, 2), (3, 4), (1, 2, 3, 4)
    metadata = {"sample_hash": _hash(index), "task_group": _hash([split, index]), "split": split,
                "question_sha256": _hash(question), "answer_sha256": _hash(answer),
                "ordinary_sha256": _hash(ordinary), "ordinary_prefix_tokens": 2,
                "answer_separator_tokens": 0, "adapter_policy": ADAPTER_POLICY,
                "ordinary_policy": "empty_think_matched_template", "reasoning_effort": "xhigh",
                "supplied_supervision": "think_and_answer"}
    result = PreparedExample(question, answer, 8, metadata, ordinary, (-100, -100, 3, 4),
                             (9,), 32, answer, (10,), (8, 9), (11,))
    if recovered:
        full = (5, 6, *question)
        result = replace(result, generation_input_ids=full, generation_context_tokens=64,
            provenance={**metadata, "generation_question_sha256": _hash(full),
                        "generation_question_tokens": len(full),
                        "generation_prefix_policy": "full_original_history_no_truncation"})
    return result


def _save(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


def test_lazy_sequence_order_views_seeded_cursor_and_no_retained_tokens(tmp_path, monkeypatch):
    import torch
    examples = [_example(i, split="heldout" if i == 2 else "train", recovered=i == 1) for i in range(4)]
    path = _save(tmp_path / "prepared.jsonl", map(example_to_record, examples))
    references = []
    parse = lazy.example_from_record

    def track(record):
        value = parse(record)
        references.append(weakref.ref(value))
        return value

    monkeypatch.setattr(lazy, "example_from_record", track)
    actual = lazy.load_prepared_examples_lazy(path)
    gc.collect()
    assert not any(ref() is not None for ref in references)
    eager = load_prepared_examples(path)
    assert actual.sha256 == file_sha256(path)
    assert list(actual) == eager == examples
    assert isinstance(actual[::-1], lazy.LazyPreparedExamples)
    assert list(actual[::-1]) == examples[::-1]
    train = actual.split("train")
    eager_train = [example for example in eager if example.provenance["split"] == "train"]
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(193)).tolist()
    for cursor in range(9):
        index = order[cursor % len(order)]
        assert train[index] == eager_train[index]
        assert generation_plan(train[index]) == generation_plan(eager_train[index])
    assert train._rows is actual._rows
    assert actual.split("heldout")[:0]._rows is actual._rows
    assert actual.by_sample(examples[1].provenance["sample_hash"]) == examples[1]
    assert len(actual[-1:]) == 1
    with pytest.raises(IndexError):
        _ = actual[len(actual)]


def test_lazy_supplied_cache_exact_labels_and_mutation_isolation(tmp_path):
    examples = [_example(i, recovered=i == 1) for i in range(2)]
    prepared = lazy.load_prepared_examples_lazy(_save(tmp_path / "data.jsonl", map(example_to_record, examples)))
    records = [make_supplied_record(example, [7, 9], prepared_data_sha256=prepared.sha256,
        source_sha256=_hash("source"), source_reasoning_sha256=_hash("reason"),
        reasoning_present=True, supervision="think_and_answer") for example in examples]
    cache = lazy.load_precomputed_thinks_lazy(_save(tmp_path / "cache.jsonl", reversed(records)), prepared,
                                             prepared_data_sha256=prepared.sha256)
    assert dict(cache) == {row["sample_hash"]: row for row in reversed(records)}
    for example, record in zip(examples, records):
        actual = cache[example.provenance["sample_hash"]]
        assert validate_record(actual, example, prepared_data_sha256=prepared.sha256) == validate_record(
            record, example, prepared_data_sha256=prepared.sha256)
        actual["token_ids"].clear()
        assert cache[record["sample_hash"]] == record
    with pytest.raises(KeyError):
        _ = cache[_hash("absent")]


@pytest.mark.parametrize("mutation", ["replace", "append", "same_size"])
def test_lazy_read_rejects_file_changes_after_preflight(tmp_path, mutation):
    path = _save(tmp_path / "data.jsonl", [example_to_record(_example(0))])
    data = lazy.load_prepared_examples_lazy(path)
    raw = path.read_bytes()
    if mutation == "replace":
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_bytes(raw)
        replacement.replace(path)
    elif mutation == "append":
        with path.open("ab") as stream:
            stream.write(b"\n")
    else:
        path.write_bytes(raw.replace(b'"total_tokens": 32', b'"total_tokens": 31'))
    with pytest.raises(ValueError):
        _ = data[0]


def test_lazy_validates_ignored_split_and_profile_before_return(tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (profile / name).write_text('{"max_position_embeddings": 64}', encoding="utf-8")
    binding = {name: file_sha256(profile / name) for name in
               ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
    examples = [_example(0), _example(1, split="heldout", recovered=True)]
    examples = [replace(x, provenance={**x.provenance, "profile_binding": binding}) for x in examples]
    path = _save(tmp_path / "prepared.jsonl", map(example_to_record, examples))
    assert list(lazy.load_prepared_examples_lazy(path, split="train", profile=profile)) == examples[:1]
    invalid = replace(examples[1], provenance={**examples[1].provenance, "profile_binding": {}})
    _save(path, map(example_to_record, [examples[0], invalid]))
    with pytest.raises(ValueError, match="prepared_profile_fingerprint_mismatch"):
        lazy.load_prepared_examples_lazy(path, split="train", profile=profile)


def test_lazy_split_leakage_and_late_row_digest_fail_preflight(tmp_path):
    first = _example(0)
    second = _example(1, split="heldout")
    second = replace(second, provenance={**second.provenance, "task_group": first.provenance["task_group"]})
    path = _save(tmp_path / "data.jsonl", map(example_to_record, [first, second]))
    with pytest.raises(ValueError, match="prefix_leakage"):
        lazy.load_prepared_examples_lazy(path, split="train")
    invalid = example_to_record(_example(1, split="heldout"))
    invalid["ordinary_input_ids"] = [1, 2, 3, 5]
    _save(path, [example_to_record(first), invalid])
    with pytest.raises(ValueError, match="digest_mismatch"):
        lazy.load_prepared_examples_lazy(path, split="train")
