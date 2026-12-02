"""Prepare a complete, ordered supplied-reasoning corpus without model generation.

Manifest: {"files": [{"path": "relative.jsonl", "sha256": "...", "records": 1}]}.
Only the manifest order, physical JSONL line order and assistant message order
are used. Success publishes receipt.json last; failure never publishes a receipt.
No truncation, deduplication, generated reasoning or synthetic tool feedback.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import tempfile

from qwen_exo_booster.native_lazy_training_data import (
    load_precomputed_thinks_lazy, load_prepared_examples_lazy,
)
from qwen_exo_booster.native_mid_lora_recovery import _generation_message
from qwen_exo_booster.native_mid_lora_self_think import (
    _hash, _ids, clean_message, example_from_record, example_to_record,
    load_profile_tokenizer, prepare_example,
)
from qwen_exo_booster.native_pipeline_dataset import ToolTokenizer
from qwen_exo_booster.native_precomputed_think import make_supplied_record, validate_record

SCHEMA = "native-ordered-supplied-corpus-v1"
ORDER_SCHEMA = "native-pipeline-sample-order-v1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_OVERFLOW_CODES = frozenset({
    "answer_exceeds_total_budget", "complete_prefix_insufficient_think_budget",
    "ordinary_complete_prefix_overflow",
})


class PreparationError(Exception):
    """Only fixed codes and numeric coordinates can cross the CLI boundary."""

    def __init__(self, code, *, file_index=None, source_line=None, target_index=None):
        super().__init__(code)
        self.details = {"reason": code}
        for name, value in (("file_index", file_index), ("source_line", source_line),
                            ("target_index", target_index)):
            if value is not None:
                self.details[name] = value


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dump(stream, value):
    json.dump(value, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    stream.write("\n")


def _save(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        _dump(stream, value)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PreparationError("duplicate_json_key")
        result[key] = value
    return result


def _constant(_value):
    raise PreparationError("nonfinite_json")


def _json(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_constant)


def _manifest(path, root):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    value = _json(raw.decode("utf-8-sig"))
    files = value.get("files") if isinstance(value, dict) else None
    if not isinstance(files, list) or not files:
        raise PreparationError("source_manifest_invalid")
    resolved, seen = [], set()
    for index, entry in enumerate(files):
        coords = {"file_index": index}
        if not isinstance(entry, dict):
            raise PreparationError("source_manifest_entry_invalid", **coords)
        name, expected, records = (entry.get(key) for key in ("path", "sha256", "records"))
        if (not isinstance(name, str) or not name or Path(name).is_absolute()
                or PureWindowsPath(name).drive or PureWindowsPath(name).root
                or ".." in PureWindowsPath(name).parts or "\\" in name
                or not isinstance(expected, str) or _SHA.fullmatch(expected) is None
                or type(records) is not int or records < 1):
            raise PreparationError("source_manifest_entry_invalid", **coords)
        source = (root / name).resolve()
        if not source.is_relative_to(root) or source in seen or not source.is_file():
            raise PreparationError("source_path_invalid", **coords)
        seen.add(source)
        resolved.append({"path": name, "resolved": source, "sha256": expected, "records": records})
    return resolved, digest


def _normalize_record(row):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
        raise PreparationError("source_record_invalid")
    tools = row.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise PreparationError("source_tools_invalid")
        for tool in tools:
            if (not isinstance(tool, dict) or tool.get("type") != "function"
                    or not isinstance(tool.get("function"), dict)
                    or not isinstance(tool["function"].get("name"), str)):
                raise PreparationError("source_tools_invalid")
    messages = row["messages"]
    pending, seen = set(), set()
    assistants = 0
    for index, message in enumerate(messages):
        coords = {"target_index": index}
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise PreparationError("source_message_invalid", **coords)
        role = message["role"]
        if pending and role != "tool":
            raise PreparationError("unsettled_tool_batch", **coords)
        if message.get("content") is None:
            message["content"] = ""
        try:
            message = _generation_message(message)
            cleaned = clean_message(message)
        except Exception:
            raise PreparationError("source_message_shape_invalid", **coords) from None
        # The native cleaner strips inline Think from targets; never silently
        # discard an unsupported source representation at that boundary.
        if cleaned["content"] != message["content"]:
            raise PreparationError("inline_reasoning_requires_explicit_field", **coords)
        messages[index] = message
        calls = message.get("tool_calls")
        if calls is None:
            message.pop("tool_calls", None)
            calls = []
        if not isinstance(calls, list) or (calls and role != "assistant"):
            raise PreparationError("source_tool_calls_invalid", **coords)
        for call in calls:
            if (not isinstance(call, dict) or call.get("type", "function") != "function"
                    or not isinstance(call.get("id"), str) or not call["id"]
                    or not isinstance(call.get("function"), dict)):
                raise PreparationError("source_tool_call_invalid", **coords)
            identity = call["id"]
            if identity in seen:
                raise PreparationError("duplicate_tool_call_id", **coords)
            seen.add(identity)
            pending.add(identity)
            function = call["function"]
            if not isinstance(function.get("name"), str) or not function["name"]:
                raise PreparationError("source_tool_call_invalid", **coords)
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = _json(arguments)
                except Exception:
                    raise PreparationError("source_tool_arguments_invalid", **coords) from None
            if not isinstance(arguments, dict):
                raise PreparationError("source_tool_arguments_invalid", **coords)
            function["arguments"] = arguments
        if role == "tool":
            identity = message.get("tool_call_id")
            if not isinstance(identity, str) or identity not in pending:
                raise PreparationError("orphan_tool_result", **coords)
            pending.remove(identity)
        assistants += role == "assistant"
    if not assistants:
        raise PreparationError("trajectory_has_no_assistant_targets")
    # A final assistant action is a valid causal target even without feedback.
    # Pending calls are allowed only because no subsequent non-tool turn exists.
    return messages, tools, assistants, len(pending)


def _variant(example):
    original = example.provenance["sample_hash"]
    record_digest = _hash(example_to_record(example))
    sample = _hash({"schema": "native-merged-example-v1",
                    "original_sample_hash": original, "original_record_sha256": record_digest})
    return replace(example, provenance={**example.provenance,
        "sample_hash": sample, "original_sample_hash": original,
        "original_record_sha256": record_digest,
        "sample_identity_schema": "native-merged-example-v1"})


def _check_supervision(example, record, prepared_sha, cap):
    assembled = validate_record(record, example, prepared_data_sha256=prepared_sha)
    inputs, labels = assembled["input_ids"], assembled["labels"]
    question = len(example.question_input_ids)
    think_end = question + len(record["token_ids"])
    if len(inputs) > cap:
        raise PreparationError("full_prefix_context_overflow")
    expected_think = record["token_ids"] if record["reasoning_present"] else [-100] * len(record["token_ids"])
    if (len(inputs) != len(labels) or any(value != -100 for value in labels[:question])
            or labels[question:think_end] != expected_think
            or labels[think_end:] != list(example.answer_suffix_labels)
            or any(label != -100 and label != token for token, label in zip(inputs, labels))):
        raise PreparationError("supplied_supervision_mismatch")
    return len(inputs)


def prepare(args):
    """Stream one source trajectory / prepared target at a time; return metadata."""
    coords = {}
    stage = "source_manifest_invalid"
    output_created = False
    output = Path(args.output).resolve()
    try:
        root = Path(args.source_root).resolve()
        files, manifest_sha = _manifest(args.source_manifest, root)
        stage = "profile_invalid"
        tokenizer, binding = load_profile_tokenizer(args.profile)
        config = _json((Path(args.profile) / "config.json").read_text(encoding="utf-8"))
        capacity = config.get("text_config", config).get("max_position_embeddings")
        if (type(capacity) is not int or type(args.context_tokens) is not int
                or not 2 <= args.context_tokens <= min(262144, capacity)):
            raise PreparationError("context_tokens_outside_model_capacity")
        stage = "output_directory_unavailable"
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        output_created = True
        output.chmod(0o700)
        data_path, cache_path = output / "prepared.jsonl", output / "think-cache.jsonl"
        trajectories, samples, lengths = [], [], []
        counts = {"source_files": len(files), "records": 0, "assistant_targets": 0,
                  "accepted_targets": 0, "with_supplied_think": 0,
                  "without_source_think": 0, "pending_final_tool_calls": 0}
        # The spool contains only exact supplied token IDs. It is disk-backed and
        # automatically removed on success or failure; no whole-corpus arrays.
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", newline="\n", dir=output) as thoughts:
            with data_path.open("x", encoding="utf-8", newline="\n") as prepared:
                for file_index, entry in enumerate(files):
                    coords = {"file_index": file_index}
                    stage = "source_file_unreadable"
                    if _sha(entry["resolved"]) != entry["sha256"]:
                        raise PreparationError("source_file_sha_mismatch", **coords)
                    digest, records = hashlib.sha256(), 0
                    with entry["resolved"].open("rb") as stream:
                        for source_line, raw in enumerate(stream, 1):
                            digest.update(raw)
                            coords = {"file_index": file_index, "source_line": source_line}
                            stage = "source_json_invalid"
                            record_sha = hashlib.sha256(raw).hexdigest()
                            row = _json(raw.decode("utf-8-sig" if source_line == 1 else "utf-8"))
                            messages, tools, assistant_count, pending = _normalize_record(row)
                            records += 1
                            trajectory_index = counts["records"]
                            counts["records"] += 1
                            counts["assistant_targets"] += assistant_count
                            counts["pending_final_tool_calls"] += pending
                            start = len(samples)
                            wrapped = ToolTokenizer(tokenizer, tools)
                            for target, message in enumerate(messages):
                                if message["role"] != "assistant":
                                    continue
                                coords["target_index"] = target
                                stage = "target_preparation_invalid"
                                reason = message.get("reasoning_content", "")
                                tokens = _ids(wrapped, reason + "\n</think>")
                                provenance = {
                                    "source_manifest_sha256": manifest_sha,
                                    "source_sha256": entry["sha256"], "source_file": entry["path"],
                                    "source_file_index": file_index, "source_line": source_line,
                                    "source_record_sha256": record_sha, "trajectory_index": trajectory_index,
                                    "teacher_target_original_index": target,
                                    "task_group": _hash([manifest_sha, file_index, source_line]),
                                    "split": "train", "split_seed": "manifest_physical_line_assistant_order",
                                    "profile_binding": binding,
                                    "source_reasoning_sha256": hashlib.sha256(reason.encode("utf-8")).hexdigest(),
                                    "source_reasoning_present": bool(reason),
                                    "supplied_supervision": "think_and_answer",
                                }
                                try:
                                    example = prepare_example(wrapped, messages, target,
                                        total_tokens=args.context_tokens, max_think_tokens=len(tokens),
                                        min_think_tokens=len(tokens), provenance=provenance,
                                        preserve_history_reasoning=True)
                                except ValueError as error:
                                    code = "full_prefix_context_overflow" if str(error) in _OVERFLOW_CODES else "target_preparation_invalid"
                                    raise PreparationError(code, **coords) from None
                                example = _variant(example)
                                record = example_to_record(example)
                                example_from_record(record)
                                sample = example.provenance["sample_hash"]
                                _dump(prepared, record)
                                _dump(thoughts, {"sample_hash": sample, "token_ids": tokens})
                                samples.append(sample)
                                counts["accepted_targets"] += 1
                                counts["with_supplied_think" if reason else "without_source_think"] += 1
                                del record, example, tokens
                            trajectories.append({"trajectory_index": trajectory_index,
                                "source_file": entry["path"], "source_line": source_line,
                                "start_index": start, "end_index": len(samples),
                                "assistant_targets": assistant_count, "accepted_targets": len(samples) - start})
                            del row, messages, wrapped
                    coords = {"file_index": file_index}
                    if digest.hexdigest() != entry["sha256"] or _sha(entry["resolved"]) != entry["sha256"]:
                        raise PreparationError("source_file_sha_mismatch", **coords)
                    if records != entry["records"]:
                        raise PreparationError("source_record_count_mismatch", **coords)
            coords = {}
            stage = "prepared_profile_validation_failed"
            prepared_sha = _sha(data_path)
            examples = load_prepared_examples_lazy(data_path, profile=args.profile)
            if examples.sha256 != prepared_sha or len(examples) != len(samples):
                raise PreparationError("prepared_coverage_mismatch")
            if len(set(samples)) != len(samples) or counts["accepted_targets"] != counts["assistant_targets"]:
                raise PreparationError("assistant_target_coverage_mismatch")
            thoughts.seek(0)
            with cache_path.open("x", encoding="utf-8", newline="\n") as cached:
                for example in examples:
                    metadata = example.provenance
                    coords = {"file_index": metadata["source_file_index"],
                              "source_line": metadata["source_line"], "target_index": metadata["target_index"]}
                    stage = "supplied_cache_validation_failed"
                    thought = _json(thoughts.readline())
                    if thought["sample_hash"] != metadata["sample_hash"]:
                        raise PreparationError("supplied_cache_order_mismatch", **coords)
                    record = make_supplied_record(example, thought["token_ids"],
                        prepared_data_sha256=prepared_sha, source_sha256=manifest_sha,
                        source_reasoning_sha256=metadata["source_reasoning_sha256"],
                        reasoning_present=metadata["source_reasoning_present"], supervision="think_and_answer")
                    lengths.append(_check_supervision(example, record, prepared_sha, args.context_tokens))
                    _dump(cached, record)
                    del thought, record
                if thoughts.read(1):
                    raise PreparationError("supplied_cache_coverage_mismatch")
        coords = {}
        stage = "lazy_cache_validation_failed"
        cache = load_precomputed_thinks_lazy(cache_path, examples, prepared_data_sha256=prepared_sha)
        if len(cache) != len(samples):
            raise PreparationError("supplied_cache_coverage_mismatch")
        stage = "source_recheck_failed"
        for file_index, entry in enumerate(files):
            if _sha(entry["resolved"]) != entry["sha256"]:
                raise PreparationError("source_file_sha_mismatch", file_index=file_index)
        if _sha(args.source_manifest) != manifest_sha:
            raise PreparationError("source_manifest_sha_mismatch")
        stage = "receipt_publication_failed"
        order_path = output / "order.json"
        _save(order_path, {"schema": ORDER_SCHEMA, "prepared_sha256": prepared_sha,
                           "indices": list(range(len(samples))), "sample_hashes": samples})
        receipt = {"schema": SCHEMA, "status": "complete", "source_manifest_sha256": manifest_sha,
            "profile_binding": binding, "supervision": "think_and_answer",
            "context_limit": args.context_tokens, "counts": counts,
            "ordering": "manifest_file_physical_line_assistant_chronological",
            "prefix_policy": "complete_original_prefix_no_truncation",
            "no_generation": True, "training_started": False, "trajectories": trajectories,
            "selection": {"data": str(data_path), "data_sha256": prepared_sha,
                "precomputed_think": str(cache_path), "precomputed_think_sha256": cache.sha256,
                "sample_order": str(order_path), "sample_order_sha256": _sha(order_path),
                "target_count": len(samples), "actual_token_lengths": lengths,
                "min_actual_tokens": min(lengths), "max_actual_tokens": max(lengths),
                "context_limit": args.context_tokens}}
        # Rename a complete receipt rather than exposing partially written JSON.
        receipt_tmp = output / "receipt.pending.json"
        _save(receipt_tmp, receipt)
        receipt_tmp.replace(output / "receipt.json")
        return receipt
    except Exception as error:
        if isinstance(error, PreparationError):
            details = {**coords, **error.details}
        else:
            details = {**coords, "reason": stage}
        if output_created:
            try:
                _save(output / "failure.json", {"schema": SCHEMA, "status": "failed", "errors": [details]})
            except Exception:
                pass
        raise PreparationError(details.pop("reason"), **details) from None


class _Parser(argparse.ArgumentParser):
    def error(self, _message):
        raise PreparationError("arguments_invalid")


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--context-tokens", type=int, default=262144)
    try:
        args = parser.parse_args(argv)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        # Third-party templates/tokenizers may embed source text in diagnostics.
        with open(os.devnull, "w", encoding="utf-8") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            result = prepare(args)
        public = {"schema": SCHEMA, "status": "complete", "counts": result["counts"],
                  "source_manifest_sha256": result["source_manifest_sha256"]}
        print(json.dumps(public, separators=(",", ":")))
        return 0
    except PreparationError as error:
        print(json.dumps({"schema": SCHEMA, "status": "failed", "errors": [error.details]}, separators=(",", ":")))
        return 1
    except KeyboardInterrupt:
        print(json.dumps({"schema": SCHEMA, "status": "failed", "errors": [{"reason": "interrupted"}]}))
        return 130
    except Exception:
        print(json.dumps({"schema": SCHEMA, "status": "failed", "errors": [{"reason": "preparation_failed"}]}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
