"""Isolated full-context capacity/update probes; never a production trainer.

Importing this module and parsing arguments do not import torch or initialize CUDA.
All updates start from the supplied adapter with fresh Adam and are test-only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import time


def file_sha256(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_case(row, *, model_cap, vocab_size):
    """Validate without decoding tokens, dropping labels, or shortening context."""
    if not isinstance(row, dict) or not isinstance(row.get("case_id"), str) or not row["case_id"]:
        raise ValueError("case_id must be a nonempty string")
    ids, labels = row.get("input_ids"), row.get("labels")
    if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels):
        raise ValueError("input_ids and labels must be equal-length lists")
    if not 2 <= len(ids) <= model_cap:
        raise ValueError("case length outside model capacity; cropping is forbidden")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in ids):
        raise ValueError("input token outside vocabulary")
    if any(type(label) is not int or label not in (-100, token) for token, label in zip(ids, labels)):
        raise ValueError("labels must match input_ids or be -100")
    if labels[0] != -100:
        raise ValueError("first label has no causal predecessor and must be ignored")
    positions = [index for index, label in enumerate(labels) if label != -100]
    if not positions:
        raise ValueError("case has no causally supervised tokens")
    return {"case_id": row["case_id"], "sequence_tokens": len(ids),
            "supervised_tokens": len(positions), "label_first": positions[0],
            "label_last": positions[-1], "label_coverage": len(positions) / (len(ids) - 1)}


def index_cases(path, *, model_cap, vocab_size):
    records, seen = [], set()
    with Path(path).open("rb") as source:
        line_number = 0
        while True:
            offset = source.tell()
            raw = source.readline()
            if not raw:
                break
            line_number += 1
            if not raw.strip():
                raise ValueError("blank input JSONL row")
            info = validate_case(json.loads(raw), model_cap=model_cap, vocab_size=vocab_size)
            if info["case_id"] in seen:
                raise ValueError("duplicate case_id")
            seen.add(info["case_id"])
            records.append({**info, "offset": offset, "line_number": line_number,
                            "row_sha256": hashlib.sha256(raw).hexdigest(), "kind": "actual"})
    return records


def read_case(path, record):
    with Path(path).open("rb") as source:
        source.seek(record["offset"])
        raw = source.readline()
    if hashlib.sha256(raw).hexdigest() != record["row_sha256"]:
        raise ValueError("input JSONL changed after preflight")
    return json.loads(raw)


@contextmanager
def execution_config(suffix, *, checkpoint_group_size, offload_checkpoints):
    """Memory policy is execution-only; saved adapter identity is never rewritten."""
    canonical = suffix.config
    suffix.config = replace(canonical, gradient_checkpointing=True,
                            checkpoint_group_size=checkpoint_group_size,
                            offload_checkpoints=offload_checkpoints)
    try:
        yield
    finally:
        suffix.config = canonical


def _same_tree(left, right, torch):
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and torch.equal(left.cpu(), right.cpu()))
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            _same_tree(left[key], right[key], torch) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            _same_tree(a, b, torch) for a, b in zip(left, right))
    return left == right


def validate_oracle_length(length, model_cap=4096):
    if type(length) is not int or (length != 0 and not 2 <= length <= min(model_cap, 4096)):
        raise ValueError("oracle length must be zero or in [2, min(model_cap, 4096)]")


def _gradient_comparison(baseline, gradients, baseline_loss, candidate_loss):
    """Compare complete active vectors, treating absent routed leaves as zero."""
    keys = sorted(set(baseline) | set(gradients))
    difference_squared = reference_squared = candidate_squared = dot_product = 0.0
    maximum = 0.0
    worst_tensor = None
    differing_tensors = 0
    for name in keys:
        old, new = baseline.get(name), gradients.get(name)
        if old is None:
            delta = new.double()
        elif new is None:
            delta = -old.double()
        else:
            if old.shape != new.shape or old.dtype != new.dtype:
                raise ValueError("oracle gradient tensor contract changed")
            delta = new.double() - old.double()
        tensor_maximum = float(delta.abs().max())
        if tensor_maximum > maximum:
            maximum, worst_tensor = tensor_maximum, name
        differing_tensors += int(tensor_maximum != 0.0)
        difference_squared += float(delta.square().sum())
        if old is not None:
            reference_squared += float(old.double().square().sum())
        if new is not None:
            candidate_squared += float(new.double().square().sum())
        if old is not None and new is not None:
            dot_product += float((old.double() * new.double()).sum())
    return {
        "loss_abs_difference": abs(candidate_loss - baseline_loss),
        "gradient_abs_max_difference": maximum,
        "gradient_abs_max_tensor": worst_tensor,
        "gradient_differing_tensor_count": differing_tensors,
        "gradient_l2_difference": math.sqrt(difference_squared),
        "baseline_gradient_l2": math.sqrt(reference_squared),
        "candidate_gradient_l2": math.sqrt(candidate_squared),
        "gradient_cosine": (dot_product / math.sqrt(reference_squared * candidate_squared)
                            if reference_squared and candidate_squared else None),
        "gradient_relative_l2": (math.sqrt(difference_squared / reference_squared)
                                 if reference_squared else None),
        "active_names_equal": baseline.keys() == gradients.keys(),
        "active_names_symmetric_difference": sorted(set(baseline) ^ set(gradients)),
        "gradient_values_exact": maximum == 0.0 and baseline.keys() == gradients.keys(),
    }


def compare_short_oracle(reference, suffix, input_ids, labels, *, query_chunk_size,
                         checkpoint_group_size, offload_checkpoints, emit):
    """Measure native and bounded repeat loss/grad drift, without optimizer updates.

    Exactness is reported, not asserted: BF16 rounding and router discontinuities
    must remain visible. This measurement alone is not a numerical acceptance gate.
    """
    from contextlib import nullcontext
    import numpy as np
    import torch
    from qwen_exo_booster.native_mid_lora import collect_prefix
    from qwen_exo_booster.native_mid_lora_experiment import (
        _adapter_gradient_parameters, _assert_only_adapter, _finite_tensors,
    )
    from qwen_exo_booster.native_long_context_qsa import bounded_qsa

    tensors = suffix._adapter_tensors()
    versions = {name: tensor._version for name, tensor in tensors.items()}
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    python_rng, numpy_rng = random.getstate(), np.random.get_state()

    def restore_rng():
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state_all(cuda_rng)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)

    baseline = bounded_baseline = None
    result = {"sequence_tokens": input_ids.shape[1],
              "supervised_tokens": int((labels[:, 1:] != -100).sum()),
              "optimizer_steps": 0, "numerical_acceptance_claimed": False}
    try:
        with execution_config(suffix, checkpoint_group_size=checkpoint_group_size,
                              offload_checkpoints=offload_checkpoints):
            for mode in ("native", "native_repeat", "bounded", "bounded_repeat"):
                suffix.zero_grad(set_to_none=True)
                restore_rng()
                torch.cuda.reset_peak_memory_stats(input_ids.device)
                started = time.perf_counter()
                context = (bounded_qsa(reference, query_chunk_size=query_chunk_size)
                           if mode in ("bounded", "bounded_repeat") else nullcontext())
                with context as attention_report:
                    emit("oracle_before_prefix", oracle_mode=mode)
                    state = collect_prefix(reference, input_ids, first_layer=suffix.config.first_layer)
                    emit("oracle_after_prefix", oracle_mode=mode)
                    emit("oracle_before_forward", oracle_mode=mode)
                    loss = suffix.loss(state, labels, chunk_size=128)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("nonfinite oracle loss")
                    emit("oracle_after_forward", oracle_mode=mode, loss=float(loss.detach()))
                    emit("oracle_before_backward", oracle_mode=mode)
                    loss.backward()
                    torch.cuda.synchronize(input_ids.device)
                    active, _ = _adapter_gradient_parameters(suffix)
                    if not _finite_tensors(parameter.grad for parameter in active):
                        raise FloatingPointError("nonfinite oracle gradients")
                    _assert_only_adapter(reference, suffix)
                    gradients = {name: parameter.grad.detach().cpu().clone()
                                 for name, parameter in tensors.items() if parameter.grad is not None}
                    measured = {"loss": float(loss.detach()), "active_parameter_tensors": len(gradients),
                                "seconds": time.perf_counter() - started}
                    measured["memory"] = emit("oracle_after_backward", oracle_mode=mode, **measured)["memory"]
                    if attention_report is not None:
                        measured["bounded_qsa"] = attention_report
                    if baseline is None:
                        baseline = gradients
                    else:
                        measured.update(_gradient_comparison(
                            baseline, gradients, result["native"]["loss"], measured["loss"]))
                        measured["comparison_reference"] = "native"
                    if mode == "bounded":
                        bounded_baseline = gradients
                    elif mode == "bounded_repeat":
                        measured["vs_bounded"] = _gradient_comparison(
                            bounded_baseline, gradients, result["bounded"]["loss"], measured["loss"])
                        measured["vs_bounded"]["comparison_reference"] = "bounded"
                    result[mode] = measured
                    del gradients, loss, state, active
        result["adapter_versions_unchanged"] = all(tensor._version == versions[name] for name, tensor in tensors.items())
        if not result["adapter_versions_unchanged"]:
            raise AssertionError("oracle mutated adapter weights")
        return result
    finally:
        suffix.zero_grad(set_to_none=True)
        restore_rng()


def run(args):
    if not args.authorize_gpu or not args.authorize_test_update:
        raise ValueError("both --authorize-gpu and --authorize-test-update are required")
    for name in ("checkpoint_group_size", "query_chunk_size", "packed_cache_mib", "accumulation_steps", "synthetic_supervised_tokens"):
        if type(getattr(args, name)) is not int or getattr(args, name) <= 0:
            raise ValueError(name + " must be positive")
    if not math.isfinite(args.learning_rate) or not 0 < args.learning_rate <= 1e-3:
        raise ValueError("learning rate must be finite and in (0, 1e-3]")
    if not args.input_jsonl and not args.lengths and not args.oracle_only:
        raise ValueError("provide --input-jsonl and/or --lengths, or --oracle-only")
    if args.oracle_only and not args.oracle_length:
        raise ValueError("--oracle-only requires positive --oracle-length")
    if not args.device.startswith("cuda:"):
        raise ValueError("this runner requires an explicit cuda:N device")
    profile, adapter, output = (Path(value).expanduser().resolve()
                                for value in (args.profile, args.adapter, args.output))
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Private capacity probe output must remain outside the source tree")
    if output.exists() or output.is_relative_to(profile) or output.is_relative_to(adapter.parent):
        raise ValueError("output must be a new isolated directory outside profile and source checkpoint directory")
    config_path = profile / "config.json"
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = raw_config.get("text_config", raw_config)
    model_cap, vocab_size = text_config["max_position_embeddings"], text_config["vocab_size"]
    validate_oracle_length(args.oracle_length, model_cap)
    if args.checkpoint_group_size > text_config["num_hidden_layers"]:
        raise ValueError("checkpoint group exceeds model layer count")
    if text_config.get("num_experts") != 512 or text_config.get("num_experts_per_tok") != 10:
        raise ValueError("probe requires the current 512-expert/top10 native base")
    source_hashes = {str(adapter): file_sha256(adapter), str(config_path): file_sha256(config_path)}
    records = []
    input_path = Path(args.input_jsonl).expanduser().resolve() if args.input_jsonl else None
    if input_path is not None:
        source_hashes[str(input_path)] = file_sha256(input_path)
        records = index_cases(input_path, model_cap=model_cap, vocab_size=vocab_size)
    actual_ids = {record["case_id"] for record in records}
    for ordinal, length in enumerate(args.lengths or []):
        if not 2 <= length <= model_cap:
            raise ValueError("synthetic length outside model capacity; cropping is forbidden")
        case_id = f"synthetic-{ordinal}-{length}"
        if case_id in actual_ids:
            raise ValueError("synthetic case_id collides with actual input")
        records.append({"case_id": case_id, "sequence_tokens": length, "kind": "synthetic"})
    if not records and not args.oracle_only:
        raise ValueError("no input cases")

    import torch
    from safetensors import safe_open
    from qwen_exo_booster.native_mid_lora import (
        MidLoraConfig, build_persistent_mid_lora, collect_prefix, load_mid_lora_reference,
    )
    from qwen_exo_booster.native_mid_lora_experiment import (
        _adapter_gradient_parameters, _advance_inactive_offsets, _assert_only_adapter,
        _finite_tensors, _initialize_optimizer_states, _restore_training_state,
        _roundtrip, _save_training_state,
    )
    from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation
    from qwen_exo_booster.native_long_context_qsa import bounded_qsa
    import numpy as np

    with safe_open(str(adapter), framework="pt", device="cpu") as source:
        metadata = json.loads((source.metadata() or {}).get("native_mid_lora", "null"))
    if not isinstance(metadata, dict) or metadata.get("schema") != "native-mid-lora-shared-routed-v5-fp32-block8":
        raise ValueError("expected complete native full-routed v5 adapter metadata")
    config_values = dict(metadata["config"])
    config_values["target_modules"] = tuple(config_values.get("target_modules", ("down_proj",)))
    canonical = MidLoraConfig(**config_values)
    canonical.validate(text_config["num_hidden_layers"])
    if (canonical.first_layer, canonical.last_layer, canonical.rank, canonical.alpha,
            canonical.routed_rank, canonical.routed_alpha, canonical.target_modules) != (
            16, 31, 32, 16.0, 4, 8.0, ("gate_proj", "up_proj", "down_proj")):
        raise ValueError("probe requires complete current layers16-31 shared32/16 routed4/8 adapter")
    if canonical.to_dict() != metadata["config"]:
        raise ValueError("adapter metadata cannot roundtrip exactly")

    output.mkdir(parents=True, exist_ok=False)
    report = {"schema": "native-long-context-capacity-v1", "test_only": True,
              "production_resume_eligible": False, "optimizer_initialization": "fresh_adam_not_training_resume",
              "source_hashes": source_hashes, "adapter_metadata": metadata,
              "model_cap": model_cap, "max_case_length": max((r["sequence_tokens"] for r in records), default=0),
              "case_count": len(records), "case_results": [], "optimizer_steps": 0,
              "execution": {"checkpoint_group_size": args.checkpoint_group_size,
                            "offload_checkpoints": args.offload_checkpoints,
                            "query_chunk_size": args.query_chunk_size,
                            "packed_cache_mib": args.packed_cache_mib,
                            "accumulation_steps": args.accumulation_steps,
                            "synthetic_supervised_tokens": args.synthetic_supervised_tokens,
                            "objective": "supervised_cross_entropy",
                            "loss_reduction": "mean_of_case_mean_selected_token_loss",
                            "learning_rate": args.learning_rate},
              "cropping": False, "rewards_used": False, "gpu_validated": False}
    started = time.perf_counter()
    reference = suffix = optimizer = None
    events = (output / "progress.jsonl").open("x", encoding="utf-8", buffering=1)
    previous_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32

    def emit(stage, **extra):
        memory = {}
        if torch.cuda.is_initialized():
            memory = {"allocated_bytes": torch.cuda.memory_allocated(args.device),
                      "reserved_bytes": torch.cuda.memory_reserved(args.device),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(args.device)}
        for name in ("memory.current", "memory.high", "memory.max", "memory.events", "memory.peak", "memory.pressure"):
            path = Path("/sys/fs/cgroup") / name
            if path.is_file():
                memory[name] = path.read_text().strip()
        event = {"stage": stage, "elapsed_seconds": time.perf_counter() - started,
                 "memory": memory, **extra}
        events.write(json.dumps(event, allow_nan=False) + "\n")
        print(json.dumps(event, allow_nan=False), flush=True)
        return event

    def sync():
        torch.cuda.synchronize(args.device)

    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        report["bf16_reduced_precision_reduction"] = False
        report["allow_tf32"] = False
        emit("before_load")
        torch.cuda.set_device(args.device)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        reference = load_mid_lora_reference(profile, device=args.device, dtype=torch.bfloat16)
        reference.native_checkpoint.packed_cache_bytes = args.packed_cache_mib * (1 << 20)
        report["stable_linear_policy"] = install_frozen_fp32_accumulation(reference)
        suffix = build_persistent_mid_lora(reference, canonical)
        suffix.load_adapter(adapter)
        _assert_only_adapter(reference, suffix)
        sync()
        emit("after_model_load")
        if args.oracle_length:
            oracle_ids = torch.tensor([[1 + ((index * 17 + args.seed) % (vocab_size - 1))
                                       for index in range(args.oracle_length)]], device=args.device, dtype=torch.int64)
            oracle_labels = oracle_ids.clone()
            oracle_labels[:, :max(1, args.oracle_length - 64)] = -100
            report["short_oracle"] = compare_short_oracle(reference, suffix, oracle_ids, oracle_labels,
                query_chunk_size=args.query_chunk_size, checkpoint_group_size=args.checkpoint_group_size,
                offload_checkpoints=args.offload_checkpoints, emit=emit)
            emit("oracle_complete", result=report["short_oracle"])
            del oracle_ids, oracle_labels
            if args.oracle_only:
                report["oracle_only"] = True
                return report
        parameters = list(suffix.adapter_parameters())
        names = list(suffix._adapter_tensors())
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, betas=(.9, .999),
                                      eps=1e-8, weight_decay=0., foreach=False)
        _initialize_optimizer_states(optimizer)
        offsets = dict.fromkeys(names, 0)
        inactive = dict.fromkeys(suffix.optional_parameter_names(), 0)
        sync()
        emit("after_load")
        with bounded_qsa(reference, query_chunk_size=args.query_chunk_size) as qsa_report:
            report["bounded_qsa"] = qsa_report
            with execution_config(suffix, checkpoint_group_size=args.checkpoint_group_size,
                                  offload_checkpoints=args.offload_checkpoints):
                for group_start in range(0, len(records), args.accumulation_steps):
                    group = records[group_start:group_start + args.accumulation_steps]
                    optimizer.zero_grad(set_to_none=True)
                    suffix.begin_adapter_step()
                    torch.cuda.reset_peak_memory_stats(args.device)
                    for record in group:
                        if record["kind"] == "actual":
                            row = read_case(input_path, record)
                        else:
                            length = record["sequence_tokens"]
                            ids = [1 + ((index * 17 + args.seed) % (vocab_size - 1)) for index in range(length)]
                            labels = [-100] * length
                            label_start = max(1, length - args.synthetic_supervised_tokens)
                            labels[label_start:] = ids[label_start:]
                            row = {"case_id": record["case_id"], "input_ids": ids, "labels": labels}
                        info = {**record, **validate_case(row, model_cap=model_cap, vocab_size=vocab_size)}
                        info.pop("offset", None)
                        ids = torch.tensor([row["input_ids"]], dtype=torch.int64, device=args.device)
                        labels = torch.tensor([row["labels"]], dtype=torch.int64, device=args.device)
                        del row
                        emit("before_prefix", case=info)
                        phase = time.perf_counter()
                        state = collect_prefix(reference, ids, first_layer=canonical.first_layer)
                        info["input_ids_sha256"] = state.input_sha256
                        sync()
                        emit("after_prefix", case_id=info["case_id"], seconds=time.perf_counter() - phase)
                        emit("before_forward", case_id=info["case_id"])
                        phase = time.perf_counter()
                        loss = suffix.loss(state, labels, chunk_size=128)
                        sync()
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("nonfinite selected-token loss")
                        info["loss"] = float(loss.detach())
                        emit("after_forward", case_id=info["case_id"], loss=info["loss"], seconds=time.perf_counter() - phase)
                        emit("before_backward", case_id=info["case_id"])
                        phase = time.perf_counter()
                        (loss / len(group)).backward()
                        sync()
                        active, skipped = _adapter_gradient_parameters(suffix)
                        if not _finite_tensors(p.grad for p in active):
                            raise FloatingPointError("nonfinite adapter gradient")
                        _assert_only_adapter(reference, suffix)
                        info["backward_memory"] = emit("after_backward", case_id=info["case_id"],
                            seconds=time.perf_counter() - phase, active_parameter_tensors=len(active),
                            inactive_parameter_tensors=len(skipped))["memory"]
                        info["test_update_verified"] = False
                        report["case_results"].append(info)
                        del loss, state, ids, labels
                    norm = torch.nn.utils.clip_grad_norm_(active, 1., error_if_nonfinite=True)
                    if not bool(torch.isfinite(norm)) or float(norm) <= 0:
                        raise FloatingPointError("zero or nonfinite adapter gradient norm")
                    witness_name, witness = next((name, parameter) for name, parameter in suffix._adapter_tensors().items()
                        if ".shared_expert." in name and parameter.grad is not None and bool(parameter.grad.abs().max() > 0))
                    before = witness.detach().cpu().clone()
                    _advance_inactive_offsets(suffix, offsets, inactive)
                    emit("before_update", case_ids=[r["case_id"] for r in group])
                    phase = time.perf_counter()
                    optimizer.step()
                    sync()
                    if not _finite_tensors(parameters) or torch.equal(before, witness.detach().cpu()):
                        raise FloatingPointError("nonfinite or unchanged adapter after test update")
                    report["optimizer_steps"] += 1
                    emit("after_update", optimizer_step=report["optimizer_steps"],
                         case_ids=[r["case_id"] for r in group], seconds=time.perf_counter() - phase,
                         gradient_norm_before_clip=float(norm), nonzero_update_witness=witness_name)
                    for info in report["case_results"][-len(group):]:
                        info["test_update_verified"] = True
                        info["optimizer_step"] = report["optimizer_steps"]
                    del before, active, skipped
        optimizer.zero_grad(set_to_none=True)
        emit("before_save_reload")
        final_adapter = output / "test-only-final.safetensors"
        report["adapter_roundtrip"] = _roundtrip(suffix, final_adapter)
        state_path = output / "test-only-final.training-state.pt"
        report["state_file"] = _save_training_state(state_path, optimizer=optimizer,
            adapter_path=final_adapter, parameter_names=names,
            progress={"optimizer_step": report["optimizer_steps"], "optimizer_session_step": report["optimizer_steps"],
                      "parameter_step_offsets": offsets, "parameter_birth_steps": dict.fromkeys(names, 0),
                      "parameter_inactive_steps": inactive, "next_sample_index": len(records)},
            training={"config": canonical.to_dict(), "learning_rate": args.learning_rate,
                      "test_only": True, "production_resume_eligible": False, "source_hashes": source_hashes,
                      "execution": report["execution"]})
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if not _same_tree(saved["optimizer"], optimizer.state_dict(), torch):
            raise AssertionError("saved Adam differs from live Adam")
        optimizer.state.clear()
        _restore_training_state(saved, optimizer, names)
        numpy_state = np.random.get_state()
        current_rng = {"torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all(),
                       "python": random.getstate(),
                       "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:])}
        if not _same_tree(saved["optimizer"], optimizer.state_dict(), torch) or not _same_tree(saved["rng"], current_rng, torch):
            raise AssertionError("Adam/RNG reload differs from saved values")
        if saved["training"]["source_hashes"] != source_hashes or saved["adapter_sha256"] != file_sha256(final_adapter):
            raise AssertionError("saved checkpoint provenance mismatch")
        report["adam_rng_roundtrip_exact"] = True
        emit("after_save_reload")
        report["gpu_validated"] = True
    except BaseException as error:
        report["failure_type"] = type(error).__name__
        emit("failed", failure_type=type(error).__name__)
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_reduction
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        unchanged = all(Path(path).is_file() and file_sha256(path) == digest for path, digest in source_hashes.items())
        report["source_hashes_unchanged"] = unchanged
        report["elapsed_seconds"] = time.perf_counter() - started
        if not unchanged:
            report["gpu_validated"] = False
            report["source_integrity_failure"] = True
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        events.close()
        if suffix is not None:
            suffix.close()
        if reference is not None:
            reference.close()
        if not unchanged:
            raise RuntimeError("immutable source changed during test")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="Original native base profile")
    parser.add_argument("--adapter", required=True, help="Complete current v5 source adapter (read-only)")
    parser.add_argument("--output", required=True, help="New private test-only directory outside the source tree")
    parser.add_argument("--input-jsonl", help="Pretokenized full-context case_id/input_ids/labels rows")
    parser.add_argument("--lengths", nargs="+", type=int, help="Synthetic capacity probes; never crop actual cases")
    parser.add_argument("--oracle-length", type=int, default=256,
                        help="Native-repeat/bounded loss+gradient comparison before updates; 0 disables, max4096")
    parser.add_argument("--oracle-only", action="store_true",
                        help="Stop after short oracle measurements, before allocating Adam or running updates")
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--authorize-test-update", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint-group-size", type=int, default=1)
    parser.add_argument("--offload-checkpoints", action="store_true")
    parser.add_argument("--query-chunk-size", type=int, default=64)
    parser.add_argument("--packed-cache-mib", type=int, default=256)
    parser.add_argument("--accumulation-steps", type=int, default=1,
                        help="Sequential cases per one optimizer update; one graph at a time")
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--seed", type=int, default=193)
    parser.add_argument("--synthetic-supervised-tokens", type=int, default=2048,
                        help="Tail token labels for synthetic capacity cases; actual case labels are never changed")
    args = parser.parse_args(argv)
    if not args.authorize_gpu or not args.authorize_test_update:
        parser.error("explicit --authorize-gpu and --authorize-test-update are required; no GPU work started")
    result = run(args)
    print(json.dumps({"output": str(Path(args.output).resolve()), "gpu_validated": result["gpu_validated"],
                      "optimizer_steps": result["optimizer_steps"], "test_only": True}), flush=True)
    return 0
