"""CPU-only GRPO admission, route-union and independent RL checkpoint contracts."""
from types import SimpleNamespace
import copy
import json

import pytest
import torch

from qwen_exo_booster import native_dgx_grpo_training as training
from qwen_exo_booster import native_dgx_grpo_checkpoint as checkpoint


def test_training_requires_both_explicit_authorizations(tmp_path):
    for gpu, authorized in ((False, False), (True, False), (False, True)):
        with pytest.raises(PermissionError):
            training.run_training(batch_path="absent", profile="absent", initial_adapter="absent",
                reference_adapter="absent", output=tmp_path / "out",
                authorize_gpu=gpu, authorize_training=authorized)
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("parts,count", [([([1], [-1.])], 1),
    ([([0], [-1.]), ([0], [-2.])], 2), ([([], [])], 1),
    ([([0], [float("nan")])], 1), ([([0], [.1])], 1)])
def test_global_score_coverage_rejects_bad_owners(parts, count):
    with pytest.raises(ValueError):
        training.ordered_scores(parts, count)


def test_global_score_order_includes_empty_owners():
    actual = training.ordered_scores([([], []), ([0], [-1.]), ([], []), ([1, 2], [-2., -3.])], 3)
    torch.testing.assert_close(actual, torch.tensor([-1., -2., -3.]))


def test_policy_mismatch_admitted_before_reference_switch(monkeypatch):
    calls = []
    model = SimpleNamespace(suffix=SimpleNamespace(load_adapter=lambda path: calls.append(path)))
    batch = {"groups": [{"rollouts": [{"rollout_id": "r", "action_tokens": 1,
        "steps": [{"old_logprobs": [-2.]}]}]}]}
    monkeypatch.setattr(training, "_admitted", lambda op, phase: op())
    monkeypatch.setattr(training, "_score", lambda *args: torch.tensor([-1.]))
    with pytest.raises(ValueError, match="old_policy_backend_mismatch"):
        training.score_batch(model, batch, "actor", "reference", 0, None)
    assert calls == ["actor"]


def test_reference_scores_preserve_measured_values(monkeypatch):
    model = SimpleNamespace(suffix=SimpleNamespace(load_adapter=lambda path: None))
    batch = {"groups": [{"rollouts": [{"rollout_id": "r", "action_tokens": 1,
        "steps": [{"old_logprobs": [-1.00001]}]}]}]}
    monkeypatch.setattr(training, "_admitted", lambda op, phase: op())
    monkeypatch.setattr(training, "_score", lambda *args: torch.tensor([-1.]))
    monkeypatch.setattr(training, "file_sha256", lambda path: "same")
    scores, error = training.score_batch(model, batch, "actor", "reference", 0, None)
    assert 0 < error < 1e-4
    assert scores[("r", 0)]["reference"].item() == -1.
    assert scores[("r", 0)]["old"].item() != -1.


def test_activity_unions_earlier_turn_routes():
    active = {"shared", "expert-first"}
    model = SimpleNamespace(active_parameter_names=lambda: active,
        optional_parameter_names=lambda: {"expert-first", "expert-last"},
        named_adapter_tensors=lambda: {})
    batch = training.BatchActivity(model)
    batch.record()
    active = {"shared", "expert-last"}
    batch.record()
    assert batch.active_parameter_names() == {"shared", "expert-first", "expert-last"}


def _metadata():
    targets = [f"model.layers.{layer}.mlp.shared_expert.down_proj" for layer in (16, 20, 24, 28)]
    return {"schema": "native-mid-lora-attention-gdn-v6-fp32-block8", "identity": {"base": "fixed"},
        "config": {}, "targets": targets,
        "shapes": {target + suffix: [2, 2] for target in targets for suffix in (".lora_A", ".lora_B")},
        "adapter_dtype": "torch.float32", "weight_reference": "fixture"}


def _payload(rank=0):
    metadata = _metadata()
    state = checkpoint.fresh_state(rank, metadata, {"learning_rate": 1e-6, "base_sha256": "b" * 64})
    parameters = {name: torch.nn.Parameter(torch.ones(2, 2)) for name in state["parameter_ages"]}
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=1e-6, betas=(.9, .999), eps=1e-8,
                                 weight_decay=0., foreach=False)
    active = next(iter(parameters))
    parameters[active].grad = torch.ones_like(parameters[active])
    optimizer.step()
    inactive = set(parameters) - {active}
    checkpoint.advance_state(state, inactive, "a" * 64)
    payload = {**state, "parameter_names": list(parameters),
               "adapter": {name: p.detach().clone() for name, p in parameters.items()},
               "optimizer": checkpoint._cpu(optimizer.state_dict()), "rng": checkpoint._capture_rng()}
    return payload, parameters


def test_rl_checkpoint_parameter_ages_preserve_inactive_adam():
    payload, parameters = _payload()
    assert checkpoint.validate_payload(payload) == list(parameters)
    first, second = payload["parameter_names"]
    assert payload["parameter_ages"][first] == {"birth": 0, "inactive": 0, "updates": 1}
    assert payload["parameter_ages"][second] == {"birth": 0, "inactive": 1, "updates": 0}
    assert 1 not in payload["optimizer"]["state"]
    with pytest.raises(ValueError, match="batch_already_consumed"):
        checkpoint.advance_state(payload, set(), "a" * 64)


@pytest.mark.parametrize("defect", ["sft", "age", "moment", "owner", "hash", "settings"])
def test_invalid_rl_payload_rejected(defect):
    payload, _ = _payload()
    first = payload["parameter_names"][0]
    if defect == "sft":
        payload["schema"] = "native-pipeline-lora-shard-v1"
    elif defect == "age":
        payload["parameter_ages"][first]["updates"] = 2
    elif defect == "moment":
        payload["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif defect == "owner":
        payload["rank"] = 1
    elif defect == "hash":
        payload["consumed_batches"] = ["short"]
    else:
        payload["optimizer"]["param_groups"][0]["lr"] = .1
    with pytest.raises(ValueError):
        checkpoint.validate_payload(payload)


def _checkpoint_files(root):
    payloads, receipts, parameters = [], [], None
    for rank in range(4):
        payload, params = _payload(rank)
        payloads.append(payload)
        path = root / f"rank-{rank:02d}.pt"
        torch.save(payload, path)
        receipts.append({"file": path.name, "bytes": path.stat().st_size, "sha256": checkpoint._sha256(path)})
        if rank == 0:
            parameters = params
    manifest = checkpoint.assemble_manifest([checkpoint._summary(p) for p in payloads], receipts,
        {"file": "adapter.safetensors", "bytes": 1, "sha256": "c" * 64})
    (root / "COMPLETE.json").write_text(json.dumps(manifest, sort_keys=True))
    return payloads[0], parameters, manifest


def test_resume_restores_rl_adam_and_rng_after_all_rank_staging(tmp_path, monkeypatch):
    payload, parameters, manifest = _checkpoint_files(tmp_path)
    monkeypatch.setattr(checkpoint, "_exchange", lambda operation, *args, **kwargs: [operation()] * 4)
    torch.manual_seed(999)
    optimizer, state = checkpoint.load_checkpoint(tmp_path, parameters, 0, payload["settings"],
        payload["adapter_metadata"], "c" * 64, "d" * 64)
    assert state["optimizer_step"] == 1
    assert torch.equal(torch.get_rng_state(), payload["rng"]["torch_cpu"])
    assert optimizer.state[next(iter(parameters.values()))]["step"].item() == 1
    assert len(optimizer.state) == 1
    assert manifest["schema"] == checkpoint.COMPLETE_SCHEMA


@pytest.mark.parametrize("defect", ["consumed", "wrong_actor", "corrupt_shard", "foreign_complete", "live_actor"])
def test_resume_rejections_leave_live_weights_and_rng_untouched(tmp_path, monkeypatch, defect):
    payload, parameters, manifest = _checkpoint_files(tmp_path)
    monkeypatch.setattr(checkpoint, "_exchange", lambda operation, *args, **kwargs: [operation()] * 4)
    batch, actor = "d" * 64, "c" * 64
    if defect == "consumed":
        batch = "a" * 64
    elif defect == "wrong_actor":
        actor = "e" * 64
    elif defect == "corrupt_shard":
        (tmp_path / "rank-00.pt").write_bytes(b"broken")
    elif defect == "foreign_complete":
        manifest["schema"] = "native-pipeline-lora-complete-v1"
        (tmp_path / "COMPLETE.json").write_text(json.dumps(manifest))
    else:
        with torch.no_grad():
            next(iter(parameters.values())).add_(1)
    before = {name: p.detach().clone() for name, p in parameters.items()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        checkpoint.load_checkpoint(tmp_path, parameters, 0, payload["settings"], payload["adapter_metadata"], actor, batch)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(before[name], p) for name, p in parameters.items())


@pytest.mark.parametrize("length,accepted", [(35, False), (36, True), (262144, True), (262145, False)])
def test_full_context_bounds_include_actions_and_observations(length, accepted):
    rollout = {"advantage": 1., "final_input_ids": [1] * length,
               "steps": [{"input_ids": [1] * (length - 1), "output_ids": [2]}]}
    batch = {"max_tokens": 262144, "groups": [{"rollouts": [rollout]}]}
    text = {"max_position_embeddings": 262144, "vocab_size": 8}
    if accepted:
        training._validate_batch_contexts(batch, text, 262144)
    else:
        with pytest.raises(ValueError):
            training._validate_batch_contexts(batch, text, 262144)


def test_four_owner_manifest_rejects_missing_and_divergent_owners(tmp_path):
    payload, parameters, manifest = _checkpoint_files(tmp_path)
    summaries = [checkpoint._summary(_payload(rank)[0]) for rank in range(4)]
    with pytest.raises(ValueError, match="four_owners"):
        checkpoint.assemble_manifest(summaries[:3], manifest["owners"], manifest["adapter"])
    summaries[2]["settings"]["base_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="owner_divergence"):
        checkpoint.assemble_manifest(summaries, manifest["owners"], manifest["adapter"])
