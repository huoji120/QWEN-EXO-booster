"""One full-batch Agent GRPO update on four one-GPU Ulysses/ZeRO-1 hosts.

Import and validation are CPU-only. Actual training requires both authorizations,
four torchrun workers, hash-bound assets and an independent RL checkpoint lineage.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

from .native_dgx_grpo_data import load_batch, canonical_sha256

OBJECTIVE = "native-dgx-grpo-v1"
OLD_LOGPROB_MAX_ERROR = 1e-4


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tokenizer_sha256(profile):
    root = Path(profile)
    return canonical_sha256({name: file_sha256(root / name) for name in
                             ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")})


def _validate_batch_contexts(batch, text, max_context_tokens):
    capacity = min(max_context_tokens, int(text["max_position_embeddings"]))
    if batch["max_tokens"] > capacity:
        raise ValueError("dgx_grpo_batch_exceeds_capacity")
    vocabulary = text["vocab_size"]
    for group in batch["groups"]:
        for rollout in group["rollouts"]:
            if len(rollout["final_input_ids"]) > capacity:
                raise ValueError("dgx_grpo_settled_context_exceeds_capacity")
            if any(token >= vocabulary for token in rollout["final_input_ids"]):
                raise ValueError("dgx_grpo_token_outside_vocabulary")
            for step in rollout["steps"]:
                ids = step["input_ids"] + step["output_ids"]
                if not 36 <= len(ids) <= capacity:
                    raise ValueError("dgx_grpo_step_requires_36_to_capacity_tokens")
                if any(token >= vocabulary for token in ids):
                    raise ValueError("dgx_grpo_token_outside_vocabulary")
    if not any(r["advantage"] != 0 for g in batch["groups"] for r in g["rollouts"]):
        raise ValueError("dgx_grpo_all_groups_have_tied_rewards")


def validate_training_inputs(batch_path, profile, initial_adapter, reference_adapter, *, max_context_tokens=262144):
    """Validate settled contexts and both complete original adapter envelopes on CPU."""
    if type(max_context_tokens) is not int or not 36 <= max_context_tokens <= 262144:
        raise ValueError("dgx_grpo_invalid_context_limit")
    batch = load_batch(batch_path)
    root = Path(profile).resolve(strict=True)
    actor = batch["actor"]
    if file_sha256(root / "config.json") != actor["profile_config_sha256"]:
        raise ValueError("dgx_grpo_profile_identity_mismatch")
    if tokenizer_sha256(root) != actor["tokenizer_sha256"]:
        raise ValueError("dgx_grpo_tokenizer_identity_mismatch")
    if file_sha256(initial_adapter) != actor["adapter_sha256"]:
        raise ValueError("dgx_grpo_actor_identity_mismatch")
    reference_sha = file_sha256(reference_adapter)
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    _validate_batch_contexts(batch, text, max_context_tokens)
    from .native_ple_knowledge import NativePLEIdentity
    from .native_mid_lora_serving import _adapter
    from .native_mid_lora import MidLoraConfig
    from .native_context_model import _context_adapter_shapes
    identity = NativePLEIdentity.from_profile(root).to_dict()
    actor_metadata = None
    for path, digest in ((initial_adapter, actor["adapter_sha256"]), (reference_adapter, reference_sha)):
        tensors, metadata = _adapter(Path(path), digest, identity, text)
        values = dict(metadata["config"])
        if "target_modules" in values:
            values["target_modules"] = tuple(values["target_modules"])
        cfg = MidLoraConfig(**values)
        expected = _context_adapter_shapes(cfg, text)
        if cfg.first_layer != 16 or cfg.last_layer != 47 or set(tensors) != set(expected):
            raise ValueError("dgx_grpo_requires_complete_layers_16_47_adapter")
        if metadata["shapes"] != {name: list(shape) for name, shape in expected.items()}:
            raise ValueError("dgx_grpo_adapter_geometry_mismatch")
        if actor_metadata is not None and metadata != actor_metadata:
            raise ValueError("dgx_grpo_actor_reference_geometry_or_identity_mismatch")
        actor_metadata = metadata
        del tensors
    return batch, reference_sha


def _turns(batch):
    for group in batch["groups"]:
        for rollout in group["rollouts"]:
            normalizer = len(batch["groups"]) * len(group["rollouts"]) * rollout["action_tokens"]
            for index, step in enumerate(rollout["steps"]):
                yield rollout, index, step, normalizer


def _admitted(operation, phase):
    from .native_pipeline_communication import admit
    value, error = None, None
    try:
        value = operation()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    admit(error, 4, "dgx_grpo_" + phase)
    return value


def _prepare_step(model, step, rank, group):
    import torch
    from .native_context_collectives import ContextLayout
    def prepare():
        device = model.reference.model.embed_tokens.weight.device
        ids = torch.tensor([step["input_ids"] + step["output_ids"]], dtype=torch.int64, device=device)
        labels = torch.tensor([[-100] * len(step["input_ids"]) + step["output_ids"]], dtype=torch.int64, device=device)
        model.layout = ContextLayout.from_total(ids.shape[1], rank, 4, group)
        model.begin_step()
        return ids, labels
    return _admitted(prepare, "step_allocation")


def ordered_scores(parts, count):
    """Assemble global action order and reject missing/duplicate owner positions."""
    import torch
    result = torch.empty(count, dtype=torch.float32)
    expected = 0
    for positions, values in parts:
        if positions != list(range(expected, expected + len(positions))) or len(positions) != len(values):
            raise ValueError("dgx_grpo_score_owner_order")
        tensor = torch.tensor(values, dtype=torch.float32)
        if not bool(torch.isfinite(tensor).all()) or bool((tensor > 0).any()):
            raise ValueError("dgx_grpo_nonfinite_or_positive_score")
        result[expected:expected + len(values)] = tensor
        expected += len(values)
    if expected != count:
        raise ValueError("dgx_grpo_score_coverage")
    return result


def _score(model, step, rank, group, head_chunk_size):
    import torch
    from .native_dgx_grpo_objective import context_selected_logprobs
    from .native_pipeline_communication import metadata_all
    ids, labels = _prepare_step(model, step, rank, group)
    with torch.no_grad(), model.execution_context(ids):
        hidden = model.forward(ids)
        def project():
            mixed = model.reference.model.hyper_connection_mixer(hidden)
            action, values = context_selected_logprobs(mixed, model.reference.lm_head.weight,
                labels, model.layout, chunk_size=head_chunk_size)
            return action.cpu().tolist(), values.cpu().tolist()
        local = _admitted(project, "score_projection")
    parts = metadata_all(local, 4)
    return _admitted(lambda: ordered_scores(parts, len(step["output_ids"])), "score_order")


def score_batch(model, batch, actor_adapter, reference_adapter, rank, group, *, head_chunk_size=128):
    import torch
    _admitted(lambda: model.suffix.load_adapter(actor_adapter), "actor_load")
    scores, maximum_error = {}, 0.0
    for rollout, index, step, _ in _turns(batch):
        actual = _score(model, step, rank, group, head_chunk_size)
        def compare():
            recorded = torch.tensor(step["old_logprobs"], dtype=actual.dtype)
            if recorded.shape != actual.shape:
                raise ValueError("dgx_grpo_old_policy_shape")
            error = float((actual - recorded).abs().max())
            if not math.isfinite(error) or error > OLD_LOGPROB_MAX_ERROR:
                raise ValueError(f"dgx_grpo_old_policy_backend_mismatch:{error:.9g}")
            return recorded, error
        recorded, error = _admitted(compare, "old_policy_parity")
        maximum_error = max(maximum_error, error)
        scores[(rollout["rollout_id"], index)] = {"old": recorded, "reference": actual}
    if file_sha256(actor_adapter) != file_sha256(reference_adapter):
        _admitted(lambda: model.suffix.load_adapter(reference_adapter), "reference_load")
        for rollout, index, step, _ in _turns(batch):
            scores[(rollout["rollout_id"], index)]["reference"] = _score(model, step, rank, group, head_chunk_size)
    _admitted(lambda: model.suffix.load_adapter(actor_adapter), "actor_restore")
    return scores, maximum_error


class BatchActivity:
    """Union route evidence across turns without changing the shared SFT model."""
    def __init__(self, model):
        self.model = model
        self.active = set()

    def record(self):
        self.active.update(self.model.active_parameter_names())

    def named_adapter_tensors(self):
        return self.model.named_adapter_tensors()

    def active_parameter_names(self):
        return self.active

    def optional_parameter_names(self):
        return self.model.optional_parameter_names()


def update_batch(model, batch, scores, optimizer, rank, group, *, beta=.02,
                 clip_epsilon=.2, clip_norm=1., head_chunk_size=128):
    import torch
    import torch.distributed as dist
    from .native_dgx_grpo_objective import context_grpo_loss
    from .native_context_optimizer import owned_parameters, reduce_gradients, broadcast_parameters
    from .native_pipeline_training import _global_clip, _finite_parameters
    parameters = model.named_adapter_tensors()
    owned = owned_parameters(parameters, rank)
    for parameter in parameters.values():
        parameter.grad = None
    activity = BatchActivity(model)
    total, turns, tokens = 0.0, 0, 0
    for rollout, index, step, normalizer in _turns(batch):
        ids, labels = _prepare_step(model, step, rank, group)
        with model.execution_context(ids):
            hidden = model.forward(ids)
            def project():
                mixed = model.reference.model.hyper_connection_mixer(hidden)
                score = scores[(rollout["rollout_id"], index)]
                return context_grpo_loss(mixed, model.reference.lm_head.weight, labels, model.layout,
                    score["old"].to(hidden.device), score["reference"].to(hidden.device), rollout["advantage"],
                    normalizer=normalizer, beta=beta, clip_epsilon=clip_epsilon, chunk_size=head_chunk_size)
            loss = _admitted(project, "loss")
            # Zero-action ranks backpropagate zero local derivatives through every
            # layer's full-context exchange; no rank may skip this backward.
            loss.backward()
            activity.record()
        value = loss.detach().float()
        dist.all_reduce(value, group=group)
        total += float(value)
        turns += 1
        tokens += len(step["output_ids"])
        del ids, labels, hidden, loss, value
    reduction = reduce_gradients(activity, model.layout, group=group)
    norm = _global_clip(owned, reduction.owned_active, list(parameters), clip_norm,
                        next(iter(parameters.values())).device, group)
    _admitted(optimizer.step, "optimizer_update")
    _finite_parameters(owned, next(iter(parameters.values())).device, group)
    broadcast_parameters(parameters, group=group)
    return {"objective_loss": total, "gradient_norm_before_clip": norm, "turns": turns,
            "action_tokens": tokens, "optimizer_updates": 1}, reduction.owned_inactive


def run_training(*, batch_path, profile, initial_adapter, reference_adapter, output,
                 resume_directory=None, weight_manifest=None, weight_manifest_sha256=None,
                 max_context_tokens=262144, query_chunk_size=128, head_chunk_size=128,
                 clip_norm=1., beta=.02, clip_epsilon=.2, learning_rate=1e-6, seed=193,
                 collective_timeout_seconds=21600, offload_checkpoints=False,
                 authorize_gpu=False, authorize_training=False):
    if not authorize_gpu or not authorize_training:
        raise PermissionError("DGX GRPO requires --authorize-gpu and --authorize-training")
    for value, name in ((learning_rate, "learning_rate"), (clip_norm, "clip_norm"),
                        (beta, "beta"), (clip_epsilon, "clip_epsilon")):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("dgx_grpo_invalid_" + name)
    if not 0 < learning_rate <= 1e-3 or not clip_norm > 0 or beta < 0 or not 0 < clip_epsilon < 1:
        raise ValueError("dgx_grpo_invalid_objective_settings")
    if (type(query_chunk_size) is not int or not 1 <= query_chunk_size <= 128
            or type(head_chunk_size) is not int or not 1 <= head_chunk_size <= 128
            or type(collective_timeout_seconds) is not int or collective_timeout_seconds < 1
            or type(seed) is not int or type(offload_checkpoints) is not bool):
        raise ValueError("dgx_grpo_invalid_execution_settings")
    if not weight_manifest or not weight_manifest_sha256:
        raise ValueError("dgx_grpo_bound_weight_manifest_required")
    rank, world = int(os.environ.get("RANK", "-1")), int(os.environ.get("WORLD_SIZE", "0"))
    if world != 4 or rank not in range(4) or int(os.environ.get("LOCAL_RANK", "-1")) != 0:
        raise ValueError("dgx_grpo_requires_four_nodes_one_gpu_each")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("dgx_grpo_requires_deterministic_cublas_environment")
    import torch
    import torch.distributed as dist
    import random
    import numpy as np
    from datetime import timedelta
    from .native_context_model import load_context_model
    from .native_context_collectives import ContextLayout
    from .native_context_optimizer import owned_parameters
    from .native_pipeline_kernel_policy import deterministic_fla_kernels
    from .native_pipeline_assets import verify_pipeline_assets
    from .native_pipeline_communication import metadata_all
    from .native_pipeline_checkpoint import _durable_write, _sync_directory
    from .native_dgx_grpo_checkpoint import fresh_state, advance_state, load_checkpoint, save_checkpoint
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    old_bf16 = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    model, data_group = None, None
    timeout = timedelta(seconds=collective_timeout_seconds)
    try:
        dist.init_process_group("gloo", init_method="env://", rank=rank, world_size=4, timeout=timeout)
        batch, reference_sha = _admitted(lambda: validate_training_inputs(batch_path, profile,
            initial_adapter, reference_adapter, max_context_tokens=max_context_tokens), "input_validation")
        assets = _admitted(lambda: verify_pipeline_assets(profile, weight_manifest, weight_manifest_sha256), "assets")
        def output_path():
            path = Path(output).resolve()
            if path.is_relative_to(Path(__file__).resolve().parents[2]) or path.exists():
                raise ValueError("dgx_grpo_output_requires_new_private_directory")
            if resume_directory and path.is_relative_to(Path(resume_directory).resolve()):
                raise ValueError("dgx_grpo_output_cannot_mutate_parent_checkpoint")
            return path
        destination = _admitted(output_path, "output")
        settings = {"objective": OBJECTIVE, "profile_config_sha256": batch["actor"]["profile_config_sha256"],
            "tokenizer_sha256": batch["actor"]["tokenizer_sha256"], "reference_adapter_sha256": reference_sha,
            "assets": assets, "learning_rate": learning_rate, "beta": beta, "clip_epsilon": clip_epsilon,
            "clip_norm": clip_norm, "seed": seed, "max_context_tokens": max_context_tokens,
            "query_chunk_size": query_chunk_size, "head_chunk_size": head_chunk_size,
            "offload_checkpoints": offload_checkpoints, "collective_timeout_seconds": collective_timeout_seconds,
            "parallel_execution": "ulysses_cp4_zero1", "gradient_reduction": "descending_rank_fp32",
            "full_sequence_backward": True, "bf16_reduced_precision_reduction": False}
        contract = {"settings": settings, "batch": batch["batch_sha256"], "actor": batch["actor"],
                    "resume": bool(resume_directory)}
        if any(item != contract for item in metadata_all(contract, 4)):
            raise ValueError("dgx_grpo_cross_rank_contract_mismatch")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        data_group = dist.new_group(backend="nccl", timeout=timeout)
        kernel = deterministic_fla_kernels()
        kernel_report = _admitted(kernel.__enter__, "kernel_policy")
        try:
            binding = {key: kernel_report[key] for key in ("scope", "triton_version", "fla_version", "source_hashes")}
            if any(item != binding for item in metadata_all(binding, 4)):
                raise ValueError("dgx_grpo_kernel_policy_mismatch")
            settings["kernel_policy"] = binding
            first = next(_turns(batch))[2]
            layout = ContextLayout.from_total(len(first["input_ids"]) + len(first["output_ids"]), rank, 4, data_group)
            model = _admitted(lambda: load_context_model(profile, initial_adapter, layout, device=device,
                query_chunk_size=query_chunk_size, offload_checkpoints=offload_checkpoints,
                fp32_linear_accumulation=True), "model_load")
            parameters = owned_parameters(model.named_adapter_tensors(), rank)
            scores, error = score_batch(model, batch, initial_adapter, reference_adapter, rank, data_group,
                                         head_chunk_size=head_chunk_size)
            # Resume is deliberately after all scoring: restore saved RNG only
            # once, immediately before gradient computation, not before probes.
            if resume_directory:
                optimizer, state = load_checkpoint(resume_directory, parameters, rank, settings,
                    model.adapter_metadata, batch["actor"]["adapter_sha256"], batch["batch_sha256"])
            else:
                optimizer = _admitted(lambda: torch.optim.AdamW(list(parameters.values()), lr=learning_rate,
                    betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False), "fresh_rl_adam")
                state = fresh_state(rank, model.adapter_metadata, settings)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
            metrics, inactive = update_batch(model, batch, scores, optimizer, rank, data_group,
                beta=beta, clip_epsilon=clip_epsilon, clip_norm=clip_norm, head_chunk_size=head_chunk_size)
            advance_state(state, inactive, batch["batch_sha256"])
            def export(path):
                temporary = path.with_name(path.name + ".partial")
                if path.exists() or temporary.exists():
                    raise ValueError("dgx_grpo_adapter_export_already_exists")
                model.suffix.save_adapter(temporary)
                with temporary.open("rb") as stream:
                    os.fsync(stream.fileno())
                receipt = {"file": path.name, "sha256": file_sha256(temporary), "bytes": temporary.stat().st_size}
                temporary.replace(path)
                _sync_directory(path.parent)
                return receipt
            manifest = save_checkpoint(destination, optimizer, parameters, state, export)
            report = {"status": "completed", **metrics, "optimizer_step": state["optimizer_step"],
                "batch_sha256": batch["batch_sha256"], "old_logprob_max_error": error,
                "complete": str(destination / "COMPLETE.json"), "adapter": manifest["adapter"],
                "full_sequence_backward": True, "deployed": False}
            if rank == 0:
                _durable_write(destination / "receipt.json", lambda f: f.write(json.dumps(report, allow_nan=False).encode()))
            return report
        finally:
            kernel.__exit__(None, None, None)
    finally:
        if model is not None:
            model.close()
        if dist.is_initialized():
            if data_group is not None:
                dist.destroy_process_group(data_group)
            dist.destroy_process_group()
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old_bf16
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
