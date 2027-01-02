"""CPU-only ordered supplied-corpus contracts using generated synthetic inputs."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_exo_booster.native_lazy_training_data import (
    LazyPreparedExamples, load_precomputed_thinks_lazy, load_prepared_examples_lazy,
)
from qwen_exo_booster.native_precomputed_think import validate_record

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/prepare_ordered_supplied_corpus.py"
_SPEC = importlib.util.spec_from_file_location("prepare_ordered_supplied_corpus", _SCRIPT)
prep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prep)


class SyntheticTokenizer:
    """Character codec with atomic native framing, not a model/tokenizer mock run."""

    eos_token_id = 3
    markers = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3,
               "<think>": 4, "</think>": 5}

    def __init__(self):
        self.tool_renders = 0

    def encode(self, text, add_special_tokens=False):
        result = []
        while text:
            for marker, value in self.markers.items():
                if text.startswith(marker):
                    result.append(value)
                    text = text[len(marker):]
                    break
            else:
                result.append(ord(text[0]) + 100)
                text = text[1:]
        return result

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize
        text = ""
        if tools:
            self.tool_renders += 1
            text += json.dumps(tools, sort_keys=True)
        for message in messages:
            text += "<|im_start|>" + message["role"] + "\n"
            if message["role"] == "assistant":
                text += "<think>\n" + message.get("reasoning_content", "") + "\n</think>\n\n"
            text += message["content"]
            if message.get("tool_calls"):
                text += json.dumps(message["tool_calls"], sort_keys=True)
            text += "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n"
        return text


def _call(identity="synthetic-call"):
    return {"role": "assistant", "content": None, "reasoning_content": "synthetic reasoning",
            "tool_calls": [{"id": identity, "type": "function",
                            "function": {"name": "synthetic", "arguments": '{"value":1}'}}]}


def _trajectory():
    return {"tools": [{"type": "function", "function": {"name": "synthetic",
             "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}}}}],
            "messages": [{"role": "user", "content": "synthetic question"}, _call(),
                         {"role": "tool", "tool_call_id": "synthetic-call", "content": None},
                         {"role": "assistant", "content": "synthetic answer"}]}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    profile = tmp_path / "profile"
    profile.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (profile / name).write_text('{"max_position_embeddings":262144}', encoding="utf-8")
    binding = {path.name: prep._sha(path) for path in profile.iterdir()}
    tokenizer = SyntheticTokenizer()
    monkeypatch.setattr(prep, "load_profile_tokenizer", lambda _profile: (tokenizer, binding))

    def build(file_rows=None, cap=262144):
        if file_rows is None:
            file_rows = [("z.jsonl", [_trajectory(), _trajectory()]),
                         ("a.jsonl", [{"messages": [{"role": "user", "content": "synthetic final"}, _call()]}])]
        entries = []
        for name, rows in file_rows:
            path = source / name
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            entries.append({"path": name, "sha256": prep._sha(path), "records": len(rows)})
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps({"files": entries}), encoding="utf-8")
        return SimpleNamespace(source_manifest=str(manifest), source_root=str(source),
                               profile=str(profile), output=str(tmp_path / "out"), context_tokens=cap)
    return build, tokenizer


def test_complete_order_tools_duplicate_identity_and_lazy_cache(setup):
    build, tokenizer = setup
    args = build()
    receipt = prep.prepare(args)
    assert receipt["schema"] == "native-ordered-supplied-corpus-v1"
    assert receipt["counts"]["records"] == 3
    assert receipt["counts"]["assistant_targets"] == receipt["counts"]["accepted_targets"] == 5
    assert receipt["counts"]["pending_final_tool_calls"] == 1
    assert receipt["counts"]["without_source_think"] == 2
    assert [(row["source_file"], row["source_line"], row["start_index"], row["end_index"])
            for row in receipt["trajectories"]] == [("z.jsonl", 1, 0, 2), ("z.jsonl", 2, 2, 4), ("a.jsonl", 1, 4, 5)]
    selection = receipt["selection"]
    examples = load_prepared_examples_lazy(selection["data"], profile=args.profile)
    assert isinstance(examples, LazyPreparedExamples)
    assert examples[0].provenance["original_sample_hash"] == examples[2].provenance["original_sample_hash"]
    assert examples[0].provenance["sample_hash"] != examples[2].provenance["sample_hash"]
    for example in examples:
        provenance = example.provenance
        assert provenance["sample_hash"] == prep._hash({"schema": "native-merged-example-v1",
            "original_sample_hash": provenance["original_sample_hash"],
            "original_record_sha256": provenance["original_record_sha256"]})
        assert example.generation_input_ids is None
        assert provenance["prefix_policy"] == "complete_original_prefix_no_truncation"
    assert tokenizer.tool_renders > 0
    order = json.loads(Path(selection["sample_order"]).read_text(encoding="utf-8"))
    assert order["schema"] == "native-pipeline-sample-order-v1"
    assert order["indices"] == list(range(5))
    assert order["sample_hashes"] == [example.provenance["sample_hash"] for example in examples]
    assert order["prepared_sha256"] == selection["data_sha256"]
    cache = load_precomputed_thinks_lazy(selection["precomputed_think"], examples,
                                       prepared_data_sha256=selection["data_sha256"])
    for index, example in enumerate(examples):
        record = cache[example.provenance["sample_hash"]]
        assert record["source_sha256"] == receipt["source_manifest_sha256"]
        assert record["prepared_data_sha256"] == selection["data_sha256"]
        assembled = validate_record(record, example, prepared_data_sha256=selection["data_sha256"])
        assert len(assembled["input_ids"]) == selection["actual_token_lengths"][index]
        first = len(example.question_input_ids)
        last = first + len(record["token_ids"])
        assert all(label == -100 for label in assembled["labels"][:first])
        expected = record["token_ids"] if record["reasoning_present"] else [-100] * (last - first)
        assert assembled["labels"][first:last] == expected
    assert {path.name for path in Path(args.output).iterdir()} == {
        "prepared.jsonl", "think-cache.jsonl", "order.json", "receipt.json"}


def _joint_case(setup, start=0):
    from qwen_exo_booster.native_pipeline_training import _dataset

    spec = importlib.util.spec_from_file_location('prepare_joint', _SCRIPT.with_name('prepare_joint_sft.py'))
    joint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(joint)
    row = _trajectory()
    for i in range(4):
        row['messages'].extend([{'role': 'user', 'content': 'next'},
                                {'role': 'assistant', 'content': 'output ' + str(i),
                                 'reasoning_content': 'why' * i}])
    args = setup[0]([('flat.jsonl', [row, row])])
    base = prep.prepare(args)['selection']
    path = Path(args.output) / 'receipt.json'
    result = joint.prepare(path, prep._sha(path), args.profile, path.parent.parent / 'joint', start)
    sel = result['selection']
    train = {'prepared_sha256': base['data_sha256'], 'precomputed_think_sha256': base['precomputed_think_sha256'],
             'sample_order_sha256': base['sample_order_sha256']}
    opts = SimpleNamespace(profile=args.profile, data=sel['data'], precomputed_think=sel['precomputed_think'],
                           precomputed_think_sha256=sel['precomputed_think_sha256'], mode='train',
                           precomputed_think_source=None, precomputed_think_manifest=None, transfer_dataset=False,
                           sample_order=sel['sample_order'], sample_order_sha256=sel['sample_order_sha256'])
    return opts, train, _dataset(opts, train), result


def test_joint_causal_loss_and_gradients_match_separate_targets(setup):
    import torch
    from qwen_exo_booster.native_context_model import _IndexedContextCE
    from qwen_exo_booster.native_pipeline_training import _input

    args, _, dataset, result = _joint_case(setup)
    examples, train, cache, order, _ = dataset
    assert order.ends == [4, 6, 10, 12]  # identical trajectories still have distinct boundaries
    assert result['summary']['source_targets'] == 12 and result['summary']['updates'] == 4
    assert result['summary']['joint_tokens'] < result['summary']['original_tokens']
    ids, labels, meta = _input(args, {'progress': {'next_sample_index': 0}}, dataset, 0, 256, 262144)
    assert meta['source_start'] == 0 and meta['source_end'] == 4
    generator = torch.Generator().manual_seed(42)
    emb = torch.randn(256, 8, generator=generator, requires_grad=True)
    head = torch.randn(256, 8, generator=generator)

    def hidden(tokens):
        return emb[tokens].cumsum(1) / 20

    expected = torch.full_like(labels, -100)
    sums, count = [], 0
    for i in range(4):
        example = train[i]
        original = validate_record(cache[example.provenance['sample_hash']], example,
                                   prepared_data_sha256=examples.sha256)
        prefix = torch.tensor([original['input_ids']])
        target = torch.tensor([original['labels']])
        assert torch.equal(prefix, ids[:, :prefix.size(1)])
        active = target != -100
        assert (expected[:, :prefix.size(1)][active] == -100).all()
        expected[:, :prefix.size(1)][active] = target[active]
        count += int(active.sum())
        logits = hidden(prefix)[:, :-1] @ head.T
        sums.append(torch.nn.functional.cross_entropy(logits.flatten(0, 1), target[:, 1:].flatten(), reduction='sum'))
    assert torch.equal(expected, labels) and count == meta['supervised_tokens']
    reference = sum(sums) / count
    joint = _IndexedContextCE.apply(hidden(ids)[:, :-1], head, labels[:, 1:], count, 9, False)
    torch.testing.assert_close(reference, joint)
    torch.testing.assert_close(torch.autograd.grad(reference, emb)[0], torch.autograd.grad(joint, emb)[0])
    with pytest.raises(ValueError, match='capacity_exceeded'):
        _input(args, {'progress': {'next_sample_index': 0}}, dataset, 0, 256, ids.numel() - 1)


def test_joint_resume_mid_trajectory_and_invalid_ranges(setup):
    from qwen_exo_booster.native_joint_supervision import JointOrder
    from qwen_exo_booster.native_pipeline_training import _check_order_cursor, _input

    args, original, dataset, result = _joint_case(setup, 1)
    _, train, cache, order, _ = dataset
    assert order.ends == [1, 5, 6, 10, 12]
    old, new = original['sample_order_sha256'], args.sample_order_sha256
    _check_order_cursor(order, {'next_sample_index': 1}, old, new, False)
    with pytest.raises(ValueError, match='transition_cursor'):
        _check_order_cursor(order, {'next_sample_index': 2}, old, new, False)
    resume = {'next_sample_index': 2, 'joint_source_cursor': 5}
    _check_order_cursor(order, resume, new, new, False)
    _, _, meta = _input(args, {'progress': resume}, dataset, 0, 256, 262144)
    assert (meta['source_start'], meta['source_end']) == (5, 6)
    with pytest.raises(ValueError, match='resume_cursor'):
        _check_order_cursor(order, dict(resume, joint_source_cursor=4), new, new, False)
    with pytest.raises(ValueError, match='required_on_resume'):
        _check_order_cursor([], resume, new, old, False)
    spec = json.loads(Path(args.sample_order).read_text())
    spec['source_ends'][1] = 6
    with pytest.raises(ValueError, match='invalid_interval'):
        JointOrder(spec, train, cache)
    order.ends[2] = 7
    with pytest.raises(ValueError, match='prefix_or_trajectory'):
        order.assemble(train, cache, 2)


def test_joint_splits_at_history_retokenization(setup, monkeypatch):
    build, tokenizer = setup
    render = tokenizer.apply_chat_template

    def changed(messages, **kwargs):
        text = render(messages, **kwargs)
        if len(messages) >= 3:
            text = text.replace('synthetic reasoning', 'different reasoning')
        return text

    monkeypatch.setattr(tokenizer, 'apply_chat_template', changed)
    _, _, dataset, result = _joint_case((build, tokenizer))
    assert dataset[3].ends == [1, 5, 6, 7, 11, 12]
    assert result['summary']['prefix_breaks_full_corpus'] == 2


def test_structural_normalization_preserves_arguments_and_reasoning():
    row = _trajectory()
    row["messages"][1]["thinking"] = "synthetic second field"
    messages, tools, count, pending = prep._normalize_record(row)
    assert messages[1]["content"] == ""
    assert messages[2]["content"] == ""
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"value": 1}
    assert messages[1]["reasoning_content"] == "synthetic reasoning\nsynthetic second field"
    assert "reasoning_content" not in messages[3]
    assert count == 2 and pending == 0 and tools == row["tools"]


@pytest.mark.parametrize("change,code", [
    (lambda row: row["messages"].insert(2, {"role": "user", "content": "synthetic"}), "unsettled_tool_batch"),
    (lambda row: row["messages"][2].update(tool_call_id="synthetic-unknown"), "orphan_tool_result"),
    (lambda row: row["messages"].append(_call()), "duplicate_tool_call_id"),
    (lambda row: row["messages"][1]["tool_calls"][0]["function"].update(arguments="[]"), "source_tool_arguments_invalid"),
    (lambda row: row["messages"][1].update(reasoning_content=42), "source_message_shape_invalid"),
    (lambda row: row["messages"][3].update(content="<think>synthetic</think>answer"), "inline_reasoning_requires_explicit_field"),
])
def test_invalid_pairing_and_shapes_fail_closed(setup, change, code):
    build, _ = setup
    row = _trajectory()
    change(row)
    args = build([("source.jsonl", [row])])
    with pytest.raises(prep.PreparationError) as caught:
        prep.prepare(args)
    assert caught.value.details["reason"] == code
    assert caught.value.details["file_index"] == 0
    assert caught.value.details["source_line"] == 1
    assert not (Path(args.output) / "receipt.json").exists()
    assert (Path(args.output) / "failure.json").exists()


def test_final_pending_call_is_preserved_without_feedback(setup):
    build, _ = setup
    args = build([("source.jsonl", [{"messages": [{"role": "user", "content": "synthetic"}, _call()]}])])
    result = prep.prepare(args)
    assert result["selection"]["target_count"] == 1
    assert result["counts"]["pending_final_tool_calls"] == 1
    assert result["trajectories"][0]["assistant_targets"] == 1


@pytest.mark.parametrize("fault,code", [("hash", "source_file_sha_mismatch"),
    ("count", "source_record_count_mismatch"), ("blank", "source_json_invalid"),
    ("overlength", "full_prefix_context_overflow")])
def test_hash_count_blank_and_capacity_are_never_exclusions(setup, fault, code):
    build, _ = setup
    args = build([("source.jsonl", [_trajectory()])], cap=128 if fault == "overlength" else 262144)
    manifest = Path(args.source_manifest)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    if fault == "hash":
        value["files"][0]["sha256"] = "0" * 64
    elif fault == "count":
        value["files"][0]["records"] = 2
    elif fault == "blank":
        source = Path(args.source_root) / "source.jsonl"
        with source.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        value["files"][0]["sha256"] = prep._sha(source)
    manifest.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(prep.PreparationError) as caught:
        prep.prepare(args)
    assert caught.value.details["reason"] == code
    assert not (Path(args.output) / "receipt.json").exists()


def test_source_rechecked_after_lazy_validation(setup, monkeypatch):
    build, _ = setup
    args = build()
    load = prep.load_precomputed_thinks_lazy

    def mutate_after_validation(*positional, **keywords):
        result = load(*positional, **keywords)
        with (Path(args.source_root) / "z.jsonl").open("ab") as stream:
            stream.write(b"\n")
        return result

    monkeypatch.setattr(prep, "load_precomputed_thinks_lazy", mutate_after_validation)
    with pytest.raises(prep.PreparationError) as caught:
        prep.prepare(args)
    assert caught.value.details["reason"] == "source_file_sha_mismatch"
    assert not (Path(args.output) / "receipt.json").exists()


def test_cli_sanitizes_library_diagnostics_and_exception_text(setup, monkeypatch, capsys):
    build, _ = setup
    args = build()

    def unsafe_tokenizer(_profile):
        print("SYNTHETIC_PRIVATE_DIAGNOSTIC")
        raise RuntimeError("SYNTHETIC_PRIVATE_EXCEPTION")

    monkeypatch.setattr(prep, "load_profile_tokenizer", unsafe_tokenizer)
    argv = ["--source-manifest", args.source_manifest, "--source-root", args.source_root,
            "--profile", args.profile, "--output", args.output]
    assert prep.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "SYNTHETIC_PRIVATE" not in captured.out
    assert "Traceback" not in captured.out
    assert json.loads(captured.out)["errors"] == [{"reason": "profile_invalid"}]


def test_manifest_duplicate_files_and_traversal_rejected(setup):
    build, _ = setup
    args = build()
    manifest = Path(args.source_manifest)
    original = json.loads(manifest.read_text(encoding="utf-8"))
    for value in ({"files": [original["files"][0], original["files"][0]]},
                  {"files": [{**original["files"][0], "path": "../outside.jsonl"}]}):
        manifest.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(prep.PreparationError):
            prep.prepare(args)
        assert not Path(args.output).exists()
