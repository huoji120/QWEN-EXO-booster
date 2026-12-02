"""Content-blind causal-window preparation and explicit continuation selection.

The build command preserves the original accepted target universe and supplied
Think/answer supervision. Selection emits standalone, hash-bound data/cache/order
files; consuming callers must use that order without applying another shuffle.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .native_mid_lora_self_think import (
    _hash, _ids, example_from_record, example_to_record,
    load_profile_tokenizer, prepare_example,
)
from .native_mid_lora_recovery import _units
from .native_precomputed_think import make_supplied_record, validate_record

SOURCE_SHA = "38812db96588c7940324fd0308d76b1fd1b877ad733a99f8a9becf5748e2d0f4"
OLD_DATA_SHA = "08639050643484c0c6b9ac99215dfdddc811d87e997db12a8894025a244b8217"
OLD_CACHE_SHA = "d94e87ca2f849b38c9cdffc7d25d3109b523bb1e35cc42fc8207596ee9d5e487"
CATALOG_SCHEMA = "native-pipeline-continuation-catalog-v1"
STATE_SHA = "6c255d429b613fd49b0af1284cddc3906705a8dfff8b0406211cf0e75c3f22e7"
ADAPTER_SHA = "d4c8326bfc3deeaaff7a349d648200652e7d534909c4add0ee9658a24e1ffe4b"


class ToolTokenizer:
    def __init__(self, tokenizer, tools):
        self.tokenizer, self.tools = tokenizer, tools

    def __getattr__(self, n):
        return getattr(self.tokenizer, n)

    def __call__(self, *a, **k):
        return self.tokenizer(*a, **k)

    def apply_chat_template(self, messages, **kwargs):
        assert 'tools' not in kwargs
        return self.tokenizer.apply_chat_template(messages, tools=self.tools, **kwargs)


def tokenizer_helper_proof(helper):
    """Compare audited class AST without executing any external helper code."""
    def class_ast(path):
        tree = ast.parse(Path(path).read_text())
        matches = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ToolTokenizer"]
        if len(matches) != 1:
            raise ValueError("tool_tokenizer_class_count_mismatch")
        return ast.dump(matches[0], include_attributes=False)
    external, local = class_ast(helper), class_ast(__file__)
    if external != local:
        raise ValueError("tool_tokenizer_class_ast_mismatch")
    return {"helper_sha256": sha(helper), "class_ast_sha256": hashlib.sha256(local.encode()).hexdigest(),
        "method_ast_equivalent": True, "external_code_executed": False}


def parent_pair(training_state):
    state = Path(training_state)
    adapter = state.with_name(state.name.removesuffix(".training.pt") + ".safetensors")
    if sha(state) != STATE_SHA or sha(adapter) != ADAPTER_SHA:
        raise ValueError("original_7308_parent_pair_sha_mismatch")
    return {"training_state": str(state.resolve()), "training_state_sha256": STATE_SHA,
        "adapter": str(adapter.resolve()), "adapter_sha256": ADAPTER_SHA}


def profile_binding(profile):
    return {name: sha(Path(profile) / name) for name in
        ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}


def validate_profile_rows(data, binding):
    count = 0
    with Path(data).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["provenance"].get("profile_binding") != binding:
                raise ValueError("original_prepared_profile_binding_mismatch")
            count += 1
    return count


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def dump(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def identity(provenance):
    return f"{provenance['source_line']}:{provenance['teacher_target_original_index']}"


def index_rows(path, key):
    offsets = {}
    with Path(path).open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            record = json.loads(line)
            name = key(record)
            if name in offsets:
                raise ValueError("duplicate_dataset_identity")
            offsets[name] = offset
    return offsets


def read_row(stream, offset):
    stream.seek(offset)
    return json.loads(stream.readline())


def sliding(tokenizer, messages, target, budget, provenance, cap):
    """Original genuine64 policy, parameterized only by total context capacity."""
    history = messages[:target]
    users = [i for i, message in enumerate(history) if message["role"] == "user"]
    if not users:
        raise ValueError("target_without_user_root")
    protected = {users[0], users[-1], target - 1}
    protected.update(i for i, message in enumerate(history) if message["role"] == "system")
    removable = [unit for unit in _units(history) if not protected.intersection(unit)]

    def attempt(count):
        removed = {i for unit in removable[:count] for i in unit}
        kept = [i for i in range(target) if i not in removed]
        compact = [messages[i] for i in kept] + [messages[target]]
        try:
            example = prepare_example(tokenizer, compact, len(kept), total_tokens=cap,
                max_think_tokens=budget, min_think_tokens=budget,
                provenance=provenance, preserve_history_reasoning=True)
        except ValueError as error:
            if str(error) in {"complete_prefix_insufficient_think_budget", "ordinary_complete_prefix_overflow"}:
                return None, kept
            raise
        return example, kept

    example, kept = attempt(0)
    count = 0
    if example is None:
        core, _ = attempt(len(removable))
        if core is None:
            raise ValueError("protected_atomic_context_exceeds_capacity")
        low, high = 1, len(removable)
        while low < high:
            middle = (low + high) // 2
            candidate, _ = attempt(middle)
            if candidate is None:
                low = middle + 1
            else:
                high = middle
        count = low
        example, kept = attempt(count)
        if example is None or example.answer_suffix_ids != core.answer_suffix_ids:
            raise ValueError("sliding_target_changed")
    removed = sorted(set(range(target)) - set(kept))
    metadata = dict(example.provenance)
    metadata.update(target_index=target, original_target_index=target,
        training_target_index=len(kept), training_kept_message_indices=kept,
        removed_message_indices=removed, removed_unit_count=count,
        tool_output_hiding=False,
        prefix_policy="oldest_complete_units_removed_no_body_hiding" if removed else "complete_original_prefix_no_truncation",
        source_target_sha256=_hash(messages[target]), pipeline_context_limit=cap)
    return replace(example, provenance=metadata)


def validate_pairing(messages):
    pending, seen = set(), set()
    for message in messages:
        if message["role"] == "assistant" and pending:
            raise ValueError("unsettled_tool_batch")
        for call in message.get("tool_calls") or []:
            if call["id"] in seen:
                raise ValueError("duplicate_tool_call_id")
            seen.add(call["id"])
            pending.add(call["id"])
        if message["role"] == "tool":
            if message["tool_call_id"] not in pending:
                raise ValueError("orphan_tool_result")
            pending.remove(message["tool_call_id"])
    if pending:
        raise ValueError("missing_tool_result")
    return len(seen)


def validate_supervision(example, cache, prepared_sha, cap):
    assembled = validate_record(cache, example, prepared_data_sha256=prepared_sha)
    inputs, labels = assembled["input_ids"], assembled["labels"]
    question = len(example.question_input_ids)
    tokens = cache["token_ids"]
    expected_think = tokens if cache["reasoning_present"] else [-100] * len(tokens)
    expected_labels = [-100] * question + expected_think + list(example.answer_suffix_labels)
    if labels != expected_labels or len(inputs) > cap:
        raise ValueError("supplied_supervision_or_capacity_mismatch")
    if any(label != -100 and label != token for token, label in zip(inputs, labels)):
        raise ValueError("noncausal_label")
    return len(inputs)


def describe(data, cache, cap, lengths, identities):
    return {"data": str(data.resolve()), "data_sha256": sha(data),
        "precomputed_think": str(cache.resolve()), "precomputed_think_sha256": sha(cache),
        "context_limit": cap, "target_count": len(identities),
        "target_identities": identities, "min_actual_tokens": min(lengths),
        "max_actual_tokens": max(lengths), "actual_token_lengths": lengths}


def build(source_dir, output_dir, profile, training_state):
    import jsonschema
    import torch

    source, output = Path(source_dir), Path(output_dir)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    output.chmod(0o700)
    pair = parent_pair(training_state)
    raw, old_data, old_cache = source / "input/pass_openai.jsonl", source / "prepared64/prepared.jsonl", source / "prepared64/think-cache.jsonl"
    for path, expected in ((raw, SOURCE_SHA), (old_data, OLD_DATA_SHA), (old_cache, OLD_CACHE_SHA)):
        if sha(path) != expected:
            raise ValueError("original_asset_sha_mismatch")
    binding = profile_binding(profile)
    if validate_profile_rows(old_data, binding) != 188:
        raise ValueError("original_profile_binding_count_mismatch")
    coordinates_path = source / "coordinates.json"
    if not coordinates_path.exists():
        coordinates_path = source / "prepared64/coordinates.json"
    coordinates = json.loads(coordinates_path.read_text())
    if len(coordinates) != 188:
        raise ValueError("original_target_count_mismatch")
    ids = [f"{row['source_line']}:{row['target_index']}" for row in coordinates]
    old_index = index_rows(old_data, lambda row: identity(row["provenance"]))
    if list(old_index) != ids or len(set(ids)) != 188:
        raise ValueError("original_coordinate_order_mismatch")
    old_cache_index = index_rows(old_cache, lambda row: row["sample_hash"])
    state = torch.load(training_state, map_location="cpu", mmap=True, weights_only=True)
    progress, training = state["progress"], state["training"]
    order = torch.randperm(188, generator=torch.Generator().manual_seed(193)).tolist()
    if (progress["next_sample_index"] != 125 or progress["optimizer_step"] != 7308
            or progress["optimizer_session_step"] != 4175
            or progress["accepted_example_indices"] != order[:125]
            or training["seed"] != 193 or training["learning_rate"] != 1.5e-5
            or training["prepared_sha256"] != OLD_DATA_SHA
            or training["precomputed_think_sha256"] != OLD_CACHE_SHA):
        raise ValueError("checkpoint_continuation_binding_mismatch")
    proof = {"training_state": str(Path(training_state).resolve()), "training_state_sha256": sha(training_state),
        "optimizer_step": 7308, "optimizer_session_step": 4175, "logical_old_cursor": 125,
        "seed": 193, "learning_rate": 1.5e-5, "accepted_example_indices": order[:125],
        "permutation": order, "accepted_indices_match_seed_permutation": True,
        "completed_target_identities": [ids[i] for i in order[:125]],
        "remaining_target_identities": [ids[i] for i in order[125:]]}
    proof.update(parent_pair=pair, profile_binding=binding,
        original_prepared_profile_rows_verified=188)
    del state
    save(output / "continuation-proof.json", proof)
    tokenizer, tokenizer_binding = load_profile_tokenizer(profile)
    if tokenizer_binding != binding:
        raise ValueError("profile_changed_during_preparation")
    helper = source / "helpers/prepare_seed8_v3.py"
    helper_proof = tokenizer_helper_proof(helper)
    rows = [json.loads(line) for line in raw.open(encoding="utf-8") if line.strip()]
    manifest = json.loads((source / "input/manifest.json").read_text())
    if len(rows) != manifest["n"] or len(rows) != 3:
        raise ValueError("source_trajectory_count_mismatch")
    tool_calls = 0
    for line, row in enumerate(rows, 1):
        if row["crash"]["on_target"] is not False or len(row["tools"]) != 4:
            raise ValueError("source_admission_metadata_changed")
        messages = row["messages"]
        if len(messages) != manifest["samples"][line - 1]["n_messages"]:
            raise ValueError("source_message_count_mismatch")
        validators = {tool["function"]["name"]: jsonschema.Draft202012Validator(tool["function"]["parameters"]) for tool in row["tools"]}
        for message in messages:
            if message.get("content") is None:
                message["content"] = ""
            for call in message.get("tool_calls") or []:
                arguments = call["function"]["arguments"]
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                if not isinstance(arguments, dict) or not validators[call["function"]["name"]].is_valid(arguments):
                    raise ValueError("source_tool_arguments_invalid")
                call["function"]["arguments"] = arguments
        tool_calls += validate_pairing(messages)
    if tool_calls != 209:
        raise ValueError("source_tool_call_count_mismatch")
    windows = {}
    old_lengths = []
    with old_data.open("rb") as data_stream, old_cache.open("rb") as cache_stream:
        for coordinate, target_id in zip(coordinates, ids):
            example = example_from_record(read_row(data_stream, old_index[target_id]))
            if coordinate["sample_hash"] != example.provenance["sample_hash"]:
                raise ValueError("original_sample_hash_mismatch")
            cached = read_row(cache_stream, old_cache_index[coordinate["sample_hash"]])
            message = rows[coordinate["source_line"] - 1]["messages"][coordinate["target_index"]]
            if tuple(cached["token_ids"]) != _ids(tokenizer, (message.get("reasoning_content") or "") + "\n</think>"):
                raise ValueError("original_reasoning_changed")
            old_lengths.append(validate_supervision(example, cached, OLD_DATA_SHA, 65536))
            row = rows[coordinate["source_line"] - 1]
            regenerated = sliding(ToolTokenizer(tokenizer, row["tools"]),
                row["messages"], coordinate["target_index"], len(cached["token_ids"]),
                example.provenance, 65536)
            for field in ("question_input_ids", "answer_suffix_ids", "answer_suffix_labels",
                          "ordinary_input_ids", "ordinary_labels", "allowed_think_tokens"):
                if getattr(regenerated, field) != getattr(example, field):
                    raise ValueError("original_64k_rerender_not_token_exact")
            validate_supervision(regenerated, cached, OLD_DATA_SHA, 65536)
            if (regenerated.provenance["training_kept_message_indices"] != coordinate["kept_indices"]
                    or regenerated.provenance["removed_message_indices"] != coordinate["removed_indices"]):
                raise ValueError("original_64k_atomic_units_changed")
    windows["65536"] = describe(old_data, old_cache, 65536, old_lengths, ids)
    for cap in (131072, 262144):
        directory = output / str(cap)
        directory.mkdir(mode=0o700)
        data, cache = directory / "prepared.jsonl", directory / "think-cache.jsonl"
        with data.open("x", encoding="utf-8") as prepared, old_data.open("rb") as original:
            for coordinate, target_id in zip(coordinates, ids):
                previous = example_from_record(read_row(original, old_index[target_id]))
                row = rows[coordinate["source_line"] - 1]
                target = coordinate["target_index"]
                message = row["messages"][target]
                reason = message.get("reasoning_content") or ""
                tokens = _ids(tokenizer, reason + "\n</think>")
                provenance = copy.deepcopy(previous.provenance)
                provenance["profile_binding"] = binding
                wrapped = ToolTokenizer(tokenizer, row["tools"])
                example = sliding(wrapped, row["messages"], target, len(tokens), provenance, cap)
                if (example.answer_suffix_ids != previous.answer_suffix_ids
                        or example.answer_suffix_labels != previous.answer_suffix_labels
                        or example.provenance["source_reported_on_target"] is not False
                        or example.provenance["success_label_verified"] is not False):
                    raise ValueError("original_answer_or_provenance_changed")
                kept = example.provenance["training_kept_message_indices"]
                validate_pairing([row["messages"][i] for i in kept])
                if kept != sorted(set(kept)) or any(i >= target for i in kept):
                    raise ValueError("noncausal_context")
                dump(prepared, example_to_record(example))
        prepared_sha = sha(data)
        lengths = []
        with data.open(encoding="utf-8") as prepared, cache.open("x", encoding="utf-8") as cached:
            for line in prepared:
                example = example_from_record(json.loads(line))
                p = example.provenance
                message = rows[p["source_line"] - 1]["messages"][p["teacher_target_original_index"]]
                reason = message.get("reasoning_content") or ""
                reason_sha = hashlib.sha256(reason.encode()).hexdigest()
                if reason_sha != p["source_reasoning_sha256"]:
                    raise ValueError("original_reasoning_sha_changed")
                record = make_supplied_record(example, _ids(tokenizer, reason + "\n</think>"),
                    prepared_data_sha256=prepared_sha, source_sha256=SOURCE_SHA,
                    source_reasoning_sha256=reason_sha, reasoning_present=bool(reason), supervision="think_and_answer")
                lengths.append(validate_supervision(example, record, prepared_sha, cap))
                dump(cached, record)
        windows[str(cap)] = describe(data, cache, cap, lengths, ids)
        print(json.dumps({"window": cap, "count": len(lengths), "max_actual_tokens": max(lengths)}), flush=True)
    if sha(raw) != SOURCE_SHA:
        raise ValueError("source_changed_during_preparation")
    catalog = {"schema": CATALOG_SCHEMA, "source_sha256": SOURCE_SHA,
        "full_target_count": 188, "initial_cursor": 125, "logical_old_cursor": 125,
        "seed": 193, "ordered_target_identities": [ids[i] for i in order],
        "remaining_coordinate_order": proof["remaining_target_identities"],
        "windows": windows, "continuation_proof": str((output / "continuation-proof.json").resolve()),
        "continuation_proof_sha256": sha(output / "continuation-proof.json"),
        "validated_tool_calls": tool_calls, "source_reported_off_target": 3,
        "success_label_verified": False, "provided_think_preserved": True,
        "tool_output_hiding": False, "target_truncation": False, "no_generation": True,
        "helper_sha256": sha(helper), "sliding_policy": "original_genuine64_complete_atomic_units_parameterized_capacity"}
    catalog.update(parent_pair=pair, profile_binding=binding, tokenizer_helper=helper_proof,
        original_prepared_profile_rows_verified=188, original_64k_token_proof="performed_in_this_build")
    save(output / "catalog.json", catalog)
    save(output / "remaining-identities.json", proof["remaining_target_identities"])
    save(output / "replay-identities.json", catalog["ordered_target_identities"])
    return {"catalog": str((output / "catalog.json").resolve()), "target_count": 188, "remaining": 63}


def select(catalog_path, ordered_target_identities, window, output_dir, training_root=None):
    catalog = json.loads(Path(catalog_path).read_text())
    if catalog.get("schema") != CATALOG_SCHEMA:
        raise ValueError("continuation_catalog_schema_mismatch")
    pair = catalog.get("parent_pair", {})
    if (pair.get("training_state_sha256") != STATE_SHA or pair.get("adapter_sha256") != ADAPTER_SHA
            or catalog.get("original_prepared_profile_rows_verified") != 188
            or not catalog.get("tokenizer_helper", {}).get("method_ast_equivalent")):
        raise ValueError("continuation_catalog_provenance_not_attested")
    requested = json.loads(Path(ordered_target_identities).read_text())
    if (not isinstance(requested, list) or not requested or any(not isinstance(item, str) for item in requested)
            or len(set(requested)) != len(requested)
            or not set(requested).issubset(catalog["ordered_target_identities"])):
        raise ValueError("selection_target_identities_invalid")
    source = catalog["windows"][str(window)]
    data, cache = Path(source["data"]), Path(source["precomputed_think"])
    if training_root is not None:
        root = Path(training_root).resolve()
        data = root / data.relative_to("/training") if data.is_relative_to("/training") else data
        cache = root / cache.relative_to("/training") if cache.is_relative_to("/training") else cache
    if sha(data) != source["data_sha256"] or sha(cache) != source["precomputed_think_sha256"]:
        raise ValueError("catalog_artifact_sha_mismatch")
    data_index = index_rows(data, lambda row: identity(row["provenance"]))
    cache_index = index_rows(cache, lambda row: row["sample_hash"])
    output = Path(output_dir)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    output.chmod(0o700)
    selected_data, selected_cache = output / "prepared.jsonl", output / "think-cache.jsonl"
    sample_hashes = []
    with data.open("rb") as original, selected_data.open("x", encoding="utf-8") as selected:
        for name in requested:
            record = read_row(original, data_index[name])
            record["provenance"]["pipeline_context_limit"] = window
            sample_hashes.append(record["provenance"]["sample_hash"])
            dump(selected, record)
    prepared_sha = sha(selected_data)
    lengths = []
    with cache.open("rb") as original, selected_data.open(encoding="utf-8") as prepared, selected_cache.open("x", encoding="utf-8") as selected:
        for line in prepared:
            example = example_from_record(json.loads(line))
            record = read_row(original, cache_index[example.provenance["sample_hash"]])
            validate_supervision(example, record, source["data_sha256"], window)
            record["prepared_data_sha256"] = prepared_sha
            lengths.append(validate_supervision(example, record, prepared_sha, window))
            dump(selected, record)
    order_path = output / "order.json"
    save(order_path, {"schema": "native-pipeline-sample-order-v1", "prepared_sha256": prepared_sha,
        "indices": list(range(len(requested))), "sample_hashes": sample_hashes})
    result = describe(selected_data, selected_cache, window, lengths, requested)
    result.update(schema="native-pipeline-continuation-selection-v1",
        ordered_target_identities=requested, sample_order=str(order_path.resolve()),
        sample_order_sha256=sha(order_path), logical_old_cursor=catalog["logical_old_cursor"],
        catalog_sha256=sha(catalog_path))
    save(output / "selection.json", result)
    return result


def attest_existing(source_dir, output_dir, profile, training_state):
    """Add immutable v2 provenance receipts without rerunning tokenization.

    The original successful build/source/catalog remain the evidence for its
    64K rerender proof. This command only verifies new parent/profile/helper
    guards and the unchanged existing artifact bytes.
    """
    source, output = Path(source_dir), Path(output_dir)
    output.chmod(0o700)
    pair = parent_pair(training_state)
    binding = profile_binding(profile)
    helper_proof = tokenizer_helper_proof(source / "helpers/prepare_seed8_v3.py")
    old_catalog_path = output / "catalog.json"
    old_proof_path = output / "continuation-proof.json"
    old_source_path = output / "preparation-source-v1.py"
    expected = ((old_catalog_path, "3735169b2f00ab50a63e6189b4c79b8f6a82f1cee05afc7fa8a1fc1a751d8383"),
        (old_proof_path, "0da2e2a97b54e07aaec0a2966678d35ac05d11a82b4e9416ffc623d29c5dfe9b"),
        (old_source_path, "f7bbaa9cd6087451fcbed2e96a02740ff2773e88184305cf54ac46286964c267"),
        (source / "input/pass_openai.jsonl", SOURCE_SHA),
        (source / "prepared64/prepared.jsonl", OLD_DATA_SHA),
        (source / "prepared64/think-cache.jsonl", OLD_CACHE_SHA))
    for path, digest in expected:
        if sha(path) != digest:
            raise ValueError("existing_build_evidence_sha_mismatch")
    catalog = json.loads(old_catalog_path.read_text())
    proof = json.loads(old_proof_path.read_text())
    if (proof["training_state_sha256"] != STATE_SHA
            or catalog["continuation_proof_sha256"] != sha(old_proof_path)
            or catalog["helper_sha256"] != helper_proof["helper_sha256"]):
        raise ValueError("original_build_proof_binding_mismatch")
    verified_rows = {}
    for window, entry in catalog["windows"].items():
        for field in ("data", "precomputed_think"):
            if sha(entry[field]) != entry[field + "_sha256"]:
                raise ValueError("existing_window_artifact_changed")
        count = validate_profile_rows(entry["data"], binding)
        if count != 188:
            raise ValueError("existing_window_profile_row_count_mismatch")
        verified_rows[window] = count
    for directory in output.rglob("*"):
        if directory.is_dir():
            directory.chmod(0o700)
    evidence = {"catalog": str(old_catalog_path.resolve()), "catalog_sha256": sha(old_catalog_path),
        "continuation_proof": str(old_proof_path.resolve()), "continuation_proof_sha256": sha(old_proof_path),
        "preparation_source": str(old_source_path.resolve()), "preparation_source_sha256": sha(old_source_path),
        "original_64k_rerender": "preserved_prior_successful_build_not_rerun",
        "retokenization_performed": False}
    proof.update(parent_pair=pair, profile_binding=binding, tokenizer_helper=helper_proof,
        verified_profile_rows=verified_rows, prior_build_evidence=evidence, attestation_version=2)
    proof_path = output / "continuation-proof-v2.json"
    save(proof_path, proof)
    catalog.update(parent_pair=pair, profile_binding=binding, tokenizer_helper=helper_proof,
        original_prepared_profile_rows_verified=188, verified_profile_rows=verified_rows,
        original_64k_token_proof="preserved_prior_successful_build_not_rerun",
        prior_build_evidence=evidence, attestation_version=2,
        continuation_proof=str(proof_path.resolve()), continuation_proof_sha256=sha(proof_path))
    catalog_path = output / "catalog-v2.json"
    save(catalog_path, catalog)
    selections = []
    for receipt_path in output.glob("*/selection.json"):
        receipt = json.loads(receipt_path.read_text())
        for field in ("data", "precomputed_think", "sample_order"):
            artifact = receipt_path.parent / Path(receipt[field]).name
            if sha(artifact) != receipt[field + "_sha256"]:
                raise ValueError("existing_selection_artifact_changed")
        count = validate_profile_rows(receipt_path.parent / "prepared.jsonl", binding)
        if count != receipt["target_count"]:
            raise ValueError("existing_selection_profile_row_count_mismatch")
        receipt.update(catalog_sha256=sha(catalog_path), parent_pair=pair,
            attestation_version=2, prior_selection_sha256=sha(receipt_path))
        versioned_path = receipt_path.with_name("selection-v2.json")
        save(versioned_path, receipt)
        selections.append(str(versioned_path.resolve()))
    return {"catalog": str(catalog_path.resolve()), "catalog_sha256": sha(catalog_path),
        "continuation_proof_sha256": sha(proof_path), "verified_profile_rows": verified_rows,
        "parent_pair": pair, "selection_receipts": selections, "retokenization_performed": False,
        "output_directory_mode": oct(output.stat().st_mode & 0o777)}
