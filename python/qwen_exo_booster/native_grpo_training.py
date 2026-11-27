"""One optimizer update over a frozen, bounded group of native Agent rollouts.

Offline preparation is separate. This module never contacts the serving API or
executes captured tools. Old-policy probabilities must pass an exact-context
reference-backend gate before any gradient or optimizer update is attempted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch

from qwen_exo_booster.native_grpo_data import load_batch
from qwen_exo_booster.native_grpo_objective import chunked_grpo_loss, selected_logprobs
from qwen_exo_booster.native_mid_lora import (
    MidLoraConfig, build_persistent_mid_lora, collect_prefix, load_mid_lora_reference,
)
from qwen_exo_booster.native_mid_lora_experiment import (
    _restore_training_state, _save_training_state,
)
from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation


OBJECTIVE = "native-agent-grpo-v1"
OLD_LOGPROB_MAX_ERROR = 1e-4


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def tokenizer_sha256(profile: str | Path) -> str:
    """Bind the local tokenizer vocabulary, settings and exact chat template."""
    from qwen_exo_booster.native_grpo_data import canonical_sha256
    root = Path(profile)
    return canonical_sha256({name: file_sha256(root / name) for name in
                             ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")})


def validate_training_inputs(batch_path, profile, initial_adapter, reference_adapter):
    """CPU-only identity/capacity checks; never generates, allocates GPU or writes."""
    batch = load_batch(batch_path)
    if batch["group_size"] != 10:
        raise ValueError("grpo_training_requires_ten_rollouts_per_task")
    profile = Path(profile).resolve(strict=True)
    actor = batch["actor"]
    if file_sha256(profile / "config.json") != actor["profile_config_sha256"]:
        raise ValueError("grpo_profile_config_identity_mismatch")
    if tokenizer_sha256(profile) != actor["tokenizer_sha256"]:
        raise ValueError("grpo_tokenizer_identity_mismatch")
    if file_sha256(initial_adapter) != actor["adapter_sha256"]:
        raise ValueError("grpo_actor_adapter_identity_mismatch")
    reference_sha = file_sha256(reference_adapter)
    config = json.loads((profile / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    # Use the serving envelope validator, not a full native model allocation.
    # This trainer constructs precisely the default rank8 shared-down suffix.
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    from qwen_exo_booster.native_mid_lora_serving import _adapter
    identity = NativePLEIdentity.from_profile(profile).to_dict()
    for path, digest in ((initial_adapter, actor['adapter_sha256']),
                         (reference_adapter, reference_sha)):
        tensors, metadata = _adapter(Path(path), digest, identity, text)
        if (metadata['schema'] != 'native-mid-lora-shared-down-v2-fp32'
                or metadata['config'] != MidLoraConfig().to_dict()):
            raise ValueError('grpo_requires_default_rank8_shared_down_adapter')
        del tensors
    vocab = text["vocab_size"]
    capacity = min(32768, int(text["max_position_embeddings"]))
    if batch["max_tokens"] > capacity:
        raise ValueError("grpo_batch_exceeds_model_capacity")
    for group in batch["groups"]:
        for rollout in group["rollouts"]:
            if any(token >= vocab for token in rollout["final_input_ids"]):
                raise ValueError("grpo_final_context_token_outside_vocabulary")
            for step in rollout["steps"]:
                if any(token >= vocab for token in step["input_ids"] + step["output_ids"]):
                    raise ValueError("grpo_token_outside_vocabulary")
    if not any(r["advantage"] != 0 for g in batch["groups"] for r in g["rollouts"]):
        raise ValueError("grpo_all_groups_have_tied_rewards")
    return batch, reference_sha


def _step_tensors(step, device):
    inputs = step["input_ids"] + step["output_ids"]
    labels = [-100] * len(step["input_ids"]) + step["output_ids"]
    return (torch.tensor([inputs], dtype=torch.int64, device=device),
            torch.tensor([labels], dtype=torch.int64, device=device))


def _score(reference, suffix, step):
    ids, labels = _step_tensors(step, reference.model.embed_tokens.weight.device)
    with torch.no_grad():
        prefix = collect_prefix(reference, ids, first_layer=suffix.config.first_layer)
        hidden = suffix.forward_hidden(prefix)
        values = selected_logprobs(hidden, suffix.lm_head.weight, labels)
    return values.detach().cpu()


def score_batch(reference, suffix, batch, actor_adapter, reference_adapter):
    """Score all old/ref actions before updating; keep only small CPU logprob arrays."""
    suffix.load_adapter(actor_adapter)
    scores = {}
    maximum_error = 0.0
    for group in batch["groups"]:
        for rollout in group["rollouts"]:
            for index, step in enumerate(rollout["steps"]):
                actual = _score(reference, suffix, step)
                recorded = torch.tensor(step["old_logprobs"], dtype=actual.dtype)
                if actual.shape != recorded.shape or not torch.isfinite(actual).all():
                    raise ValueError("grpo_old_policy_score_invalid")
                error = float((actual - recorded).abs().max())
                maximum_error = max(maximum_error, error)
                if error > OLD_LOGPROB_MAX_ERROR:
                    raise ValueError(f"grpo_old_policy_backend_mismatch:max_abs={error:.9g}")
                scores[(rollout["rollout_id"], index)] = {"old": recorded, "reference": actual}
    # Use measured reference scores, not the potentially rounded recorded scores.
    if file_sha256(actor_adapter) != file_sha256(reference_adapter):
        suffix.load_adapter(reference_adapter)
        for group in batch["groups"]:
            for rollout in group["rollouts"]:
                for index, step in enumerate(rollout["steps"]):
                    values = _score(reference, suffix, step)
                    if not torch.isfinite(values).all():
                        raise ValueError("grpo_reference_policy_score_invalid")
                    scores[(rollout["rollout_id"], index)]["reference"] = values
    suffix.load_adapter(actor_adapter)
    return scores, maximum_error


def update_batch(reference, suffix, batch, scores, optimizer, *, beta=.02,
                 clip_epsilon=.2, clip_norm=1., chunk_size=128):
    """Accumulate one mean-per-trajectory update; no step between turns/groups."""
    if (not math.isfinite(beta) or beta < 0 or not math.isfinite(clip_epsilon)
            or not 0 < clip_epsilon < 1 or not math.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError("grpo_invalid_update_settings")
    parameters = list(suffix.adapter_parameters())
    parameter_ids = {id(parameter) for parameter in parameters}
    optimizer.zero_grad(set_to_none=True)
    groups = len(batch["groups"])
    loss_total = 0.0
    turns = action_tokens = 0
    for group in batch["groups"]:
        group_size = len(group["rollouts"])
        for rollout in group["rollouts"]:
            normalizer = groups * group_size * rollout["action_tokens"]
            for index, step in enumerate(rollout["steps"]):
                ids, labels = _step_tensors(step, reference.model.embed_tokens.weight.device)
                prefix = collect_prefix(reference, ids, first_layer=suffix.config.first_layer)
                hidden = suffix.forward_hidden(prefix)
                score = scores[(rollout["rollout_id"], index)]
                loss = chunked_grpo_loss(
                    hidden, suffix.lm_head.weight, labels,
                    score["old"].to(hidden.device), score["reference"].to(hidden.device),
                    rollout["advantage"], normalizer=normalizer,
                    clip_epsilon=clip_epsilon, beta=beta, chunk_size=chunk_size,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("grpo_nonfinite_loss")
                loss_total += float(loss.detach())
                loss.backward()
                turns += 1
                action_tokens += len(step["output_ids"])
                del loss, hidden, prefix, ids, labels
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
        raise FloatingPointError("grpo_missing_or_nonfinite_adapter_gradient")
    if any(p.requires_grad and id(p) not in parameter_ids
           for p in reference.parameters()):
        raise RuntimeError("grpo_unexpected_trainable_base_parameter")
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=True)
    if not float(norm) > 0:
        raise ValueError("grpo_zero_policy_gradient")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError("grpo_nonfinite_adapter_after_update")
    return {"objective_loss": loss_total, "gradient_norm_before_clip": float(norm),
            "turns": turns, "action_tokens": action_tokens, "optimizer_updates": 1}


def run_training(*, batch_path, profile, initial_adapter, reference_adapter, output,
                 authorize_gpu=False, authorize_training=False, learning_rate=1e-6,
                 beta=.02, clip_epsilon=.2, clip_norm=1., seed=193,
                 resume_training_state=None):
    if not authorize_gpu or not authorize_training:
        raise PermissionError("GRPO requires both --authorize-gpu and --authorize-training")
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1e-3:
        raise ValueError("grpo_invalid_learning_rate")
    if (not math.isfinite(beta) or beta < 0 or not math.isfinite(clip_epsilon)
            or not 0 < clip_epsilon < 1 or not math.isfinite(clip_norm) or clip_norm <= 0):
        raise ValueError("grpo_invalid_objective_settings")
    batch, reference_sha = validate_training_inputs(batch_path, profile, initial_adapter, reference_adapter)
    output = Path(output).resolve()
    repo = Path(__file__).resolve().parents[2]
    if output.is_relative_to(repo):
        raise ValueError("grpo_private_output_must_be_outside_source_tree")
    output.mkdir(parents=True, exist_ok=False)
    settings = {"objective": OBJECTIVE, "profile_config_sha256": batch["actor"]["profile_config_sha256"],
                "tokenizer_sha256": batch["actor"]["tokenizer_sha256"], "reference_adapter_sha256": reference_sha,
                "learning_rate": learning_rate, "beta": beta, "clip_epsilon": clip_epsilon,
                "clip_norm": clip_norm, "seed": seed}
    resume = None
    if resume_training_state:
        resume = torch.load(resume_training_state, map_location="cpu", weights_only=True)
        if (resume.get("schema") != "native-mid-lora-training-state-v1"
                or resume.get("progress", {}).get("arm") != OBJECTIVE
                or resume.get("adapter_sha256") != file_sha256(initial_adapter)
                or any(resume.get("training", {}).get(k) != v for k, v in settings.items())):
            raise ValueError("grpo_resume_identity_or_settings_mismatch")
        if resume["training"].get("batch_sha256") == batch["batch_sha256"]:
            raise ValueError("grpo_batch_already_consumed_recollect_current_policy")
    previous_bf16 = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    reference = suffix = None
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.manual_seed(seed)
        reference = load_mid_lora_reference(profile, device="cuda:0", dtype=torch.bfloat16)
        install_frozen_fp32_accumulation(reference)
        suffix = build_persistent_mid_lora(reference, MidLoraConfig())
        scores, error = score_batch(reference, suffix, batch, initial_adapter, reference_adapter)
        optimizer = torch.optim.AdamW(list(suffix.adapter_parameters()), lr=learning_rate,
                                      betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
        names = [name + ending for name in suffix.target_names for ending in (".lora_A", ".lora_B")]
        previous_steps = _restore_training_state(resume, optimizer, names) if resume else 0
        metrics = update_batch(reference, suffix, batch, scores, optimizer,
                               beta=beta, clip_epsilon=clip_epsilon, clip_norm=clip_norm)
        checkpoint = output / f"grpo-step-{previous_steps + 1:06d}.safetensors"
        pending = checkpoint.with_suffix(".safetensors.partial")
        suffix.save_adapter(pending)
        with pending.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(pending, checkpoint)
        companion = _save_training_state(
            checkpoint.with_suffix(".training.pt"), optimizer=optimizer, adapter_path=checkpoint,
            parameter_names=names,
            progress={"arm": OBJECTIVE, "optimizer_step": previous_steps + 1,
                      "optimizer_session_step": previous_steps + 1, "next_sample_index": 0},
            training={**settings, "batch_sha256": batch["batch_sha256"],
                      "actor_adapter_sha256": batch["actor"]["adapter_sha256"],
                      "reference_dtype": "bfloat16", "fp32_linear_accumulation": True,
                      "old_logprob_max_error": error, "initial_optimizer": "resumed_grpo" if resume else "fresh_grpo_not_sft"},
        )
        report = {"status": "completed", **metrics, "learning_rate": learning_rate, "beta": beta,
                  "groups": len(batch["groups"]), "old_logprob_max_error": error,
                  "batch_sha256": batch["batch_sha256"], "adapter": str(checkpoint),
                  "training_state": companion, "deployed": False}
        _atomic_json(output / "receipt.json", report)
        return report
    except BaseException as error:
        _atomic_json(output / "failure.json", {"status": "failed", "error_type": type(error).__name__,
                     "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
                     "batch_sha256": batch["batch_sha256"], "deployed": False})
        raise
    finally:
        if suffix is not None:
            suffix.close()
        if reference is not None:
            reference.close()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_bf16


def verify_cpu(output):
    """Synthetic 3x10 preparation, policy scoring, native backward and checkpoint.

    No real corpus, serving requests or CUDA allocation. This verifies mechanics,
    not real sampling-backend parity or 32K GPU capacity.
    """
    from qwen_exo_booster.native_grpo_data import (
        SAMPLING, canonical_sha256, prepare_batch,
    )
    from qwen_exo_booster.native_ple_training_backend import _tiny_native_ple_fixture

    if torch.cuda.is_initialized():
        raise RuntimeError("grpo_cpu_smoke_requires_fresh_cpu_process")
    output = Path(output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("grpo_private_output_must_be_outside_source_tree")
    output.mkdir(parents=True, exist_ok=False)
    with _tiny_native_ple_fixture() as (profile, reference, _, _, _):
        reference.requires_grad_(False)
        reference.set_ple_window(mode="off")
        reference.eval()
        install_frozen_fp32_accumulation(reference)
        suffix = build_persistent_mid_lora(reference, MidLoraConfig(first_layer=1, last_layer=1, rank=2, alpha=4.))
        try:
            actor_path = output / "synthetic-initial.safetensors"
            suffix.save_adapter(actor_path)
            actor = {"adapter_sha256": file_sha256(actor_path),
                     "profile_config_sha256": file_sha256(profile / "config.json"),
                     "tokenizer_sha256": "0" * 64}
            rollouts, judgments = [], []
            for task in range(3):
                for index in range(10):
                    first = {"input_ids": [1, 4, 7 + task], "output_ids": [10 + index, 40 + task],
                             "finish_reason": "stop", "action_complete": True, "tools_settled": True}
                    second = {"input_ids": first["input_ids"] + first["output_ids"] + [3],
                              "output_ids": [20 + index], "finish_reason": "stop",
                              "action_complete": True, "tools_settled": True}
                    for step in (first, second):
                        step["old_logprobs"] = _score(reference, suffix, step).tolist()
                    record = {"schema": "native-agent-grpo-rollout-v1", "task_id": f"synthetic-task-{task}",
                              "rollout_id": f"synthetic-rollout-{task}-{index}", "actor": actor,
                              "sampling": dict(SAMPLING), "memory_enabled": False,
                              "stop_reason": "budget", "steps": [first, second],
                              "final_input_ids": second["input_ids"] + second["output_ids"]}
                    rollouts.append(record)
                    judgments.append({"schema": "native-agent-grpo-score-v1", "task_id": record["task_id"],
                                      "rollout_id": record["rollout_id"], "rollout_sha256": canonical_sha256(record),
                                      "reward": float(index >= 5), "evidence": ["Synthetic objective fixture only"],
                                      "judge_id": "synthetic-smoke", "verifier": {"status": "unknown", "artifact_sha256": None}})
            for name, records in (("rollouts.jsonl", rollouts), ("scores.jsonl", judgments)):
                with (output / name).open("x", encoding="utf-8") as stream:
                    for record in records:
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            prepare_batch(output / "rollouts.jsonl", output / "scores.jsonl", output / "batch.json")
            batch = load_batch(output / "batch.json")
            scores, error = score_batch(reference, suffix, batch, actor_path, actor_path)
            parameters = list(suffix.adapter_parameters())
            before = [p.detach().clone() for p in parameters]
            frozen = [(p, p.detach().clone()) for p in reference.parameters() if not p.requires_grad]
            optimizer = torch.optim.AdamW(parameters, lr=1e-6, betas=(.9, .999), eps=1e-8,
                                          weight_decay=0., foreach=False)
            metrics = update_batch(reference, suffix, batch, scores, optimizer, chunk_size=2)
            if not any(not torch.equal(a, p) for a, p in zip(before, parameters)):
                raise AssertionError("grpo_smoke_adapter_did_not_update")
            if any(not torch.equal(p, old) for p, old in frozen):
                raise AssertionError("grpo_smoke_frozen_weight_changed")
            final = output / "synthetic-grpo-step-000001.safetensors"
            suffix.save_adapter(final)
            names = [name + ending for name in suffix.target_names for ending in (".lora_A", ".lora_B")]
            state = _save_training_state(final.with_suffix(".training.pt"), optimizer=optimizer,
                adapter_path=final, parameter_names=names,
                progress={"arm": OBJECTIVE, "optimizer_step": 1, "optimizer_session_step": 1, "next_sample_index": 0},
                training={"objective": OBJECTIVE, "learning_rate": 1e-6, "batch_sha256": batch["batch_sha256"]})
            saved = torch.load(state["path"], map_location="cpu", weights_only=True)
            restored = torch.optim.AdamW(parameters, lr=1e-6, betas=(.9, .999), eps=1e-8,
                                         weight_decay=0., foreach=False)
            assert _restore_training_state(saved, restored, names) == 1
            receipt = {"status": "completed", "synthetic": True, "device": "cpu",
                       "groups": 3, "rollouts": 30, **metrics, "old_logprob_max_error": error,
                       "frozen_weights_unchanged": True, "optimizer_restored": True,
                       "training_state": state, "live_model_validated": False}
            _atomic_json(output / "receipt.json", receipt)
            return receipt
        finally:
            suffix.close()
