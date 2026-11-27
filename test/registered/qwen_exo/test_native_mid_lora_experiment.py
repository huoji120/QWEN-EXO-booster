"""CPU-only contracts for native mid-LoRA experiment selection/evaluation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from qwen_exo_booster import native_mid_lora_experiment as experiment


@pytest.mark.parametrize("arms", [("ordinary_sft",), ("ordinary_sft", "self_think_sft")])
def test_run_experiment_rejects_unsupported_arm_selection_before_output(tmp_path, arms):
    output = tmp_path / "experiment"
    with pytest.raises(ValueError, match="arms must be self_think_sft"):
        experiment.run_experiment(
            profile="unused-profile", output=output, mode="experiment",
            device="cpu", arms=arms,
        )
    assert not output.exists()


def test_answer_evaluation_masks_supplied_think_without_mutating_training_labels():
    example = SimpleNamespace(
        answer_suffix_ids=(8, 9, 10),
        answer_suffix_labels=(-100, 9, 10),
        provenance={"answer_separator_tokens": 1},
    )
    assembled = {
        "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "labels": [-100, -100, -100, 4, 5, 6, 7, -100, 9, 10],
    }
    original_labels = list(assembled["labels"])

    answer_view, answer_start = experiment._answer_evaluation_view(assembled, example)

    assert answer_start == 8
    assert answer_view["input_ids"] == assembled["input_ids"]
    assert answer_view["labels"] == [-100] * 8 + [9, 10]
    assert assembled["labels"] == original_labels


@pytest.mark.parametrize("targets", [(), ("up_proj", "gate_proj"), ("down_proj", "down_proj"),
                                     ("gate",), ["down_proj"]])
def test_shared_projection_config_rejects_noncanonical_targets(targets):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig
    with pytest.raises(ValueError, match="target_modules"):
        MidLoraConfig(rank=32, target_modules=targets).validate(48)


def test_shared_projection_config_preserves_legacy_and_layer_major_order():
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, _targets
    assert "target_modules" not in MidLoraConfig().to_dict()
    config = MidLoraConfig(first_layer=16, last_layer=17, rank=32,
                           target_modules=("gate_proj", "up_proj", "down_proj"))
    config.validate(48)
    assert config.to_dict()["target_modules"] == ["gate_proj", "up_proj", "down_proj"]
    assert _targets(config) == [f"model.layers.{layer}.mlp.shared_expert.{projection}"
                               for layer in (16, 17)
                               for projection in ("gate_proj", "up_proj", "down_proj")]
    with pytest.raises(ValueError, match="rank32"):
        MidLoraConfig(target_modules=("gate_proj", "down_proj")).validate(48)


def test_rank32_projection_preserves_ordered_block8_arithmetic_and_zero_b():
    import torch
    from torch.nn import functional as F
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, SharedProjectionLoRA
    torch.manual_seed(193)
    base = torch.nn.Linear(11, 7, bias=False)
    adapter = SharedProjectionLoRA(base, MidLoraConfig(rank=32, alpha=16.))
    inputs = torch.randn(2, 3, 11)
    assert torch.equal(adapter(inputs), base(inputs))
    adapter(inputs).square().sum().backward()
    assert torch.count_nonzero(adapter.lora_A.grad) == 0
    assert torch.count_nonzero(adapter.lora_B.grad) > 0
    assert base.weight.grad is None
    with torch.no_grad():
        adapter.lora_B.normal_()
        delta = F.linear(F.linear(inputs, adapter.lora_A[:8]), adapter.lora_B[:, :8].contiguous())
        for start in (8, 16, 24):
            delta = delta + F.linear(F.linear(inputs, adapter.lora_A[start:start + 8]),
                                     adapter.lora_B[:, start:start + 8].contiguous())
        assert torch.equal(adapter(inputs), base(inputs) + delta * .5)


@pytest.mark.parametrize("targets", [("down_proj",), ("gate_proj", "up_proj", "down_proj")])
def test_rank32_native_backward_roundtrip_and_schema(targets):
    from qwen_exo_booster.native_mid_lora import verify_tiny_mid_lora_backward
    result = verify_tiny_mid_lora_backward(target_modules=targets, rank=32, alpha=16.)
    assert result["optimizer_steps"] == 0
    assert result["adapter_roundtrip_exact"]
    assert len(result["targets"]) == len(targets)
    assert result["adapter_schema"] == ("native-mid-lora-shared-down-v3-fp32-block8"
        if len(targets) == 1 else "native-mid-lora-shared-mlp-v4-fp32-block8")


def test_fixed_loss_diagnostics_preserve_masks_and_fixed_identity(monkeypatch):
    examples = [SimpleNamespace(ordinary_input_ids=(1, 2, 3, 4, 5, 6),
                               ordinary_labels=(-100, 2, 3, -100, 5, 6),
                               provenance={"sample_hash": str(index), "source": "synthetic"})
                for index in range(2)]
    cases = experiment._fixed_loss_cases(examples, [1, 0])
    assert cases[0][1]["sample_hash"] == "1"
    assert cases[0][1]["supervised_label_spans"] == [[1, 3], [4, 6]]
    assert cases[0][1]["supervised_tokens"] == 4
    assert cases[0][0]["labels"] == examples[0].ordinary_labels
    losses = iter([2., 3., 1.5, 3.5])
    monkeypatch.setattr(experiment, "_answer_nll", lambda *_args: next(losses))
    events = []
    before = experiment._fixed_loss_diagnostics(None, None, cases, revision="initial-step4376",
                                                emit=lambda *args: events.append(args))
    after = experiment._fixed_loss_diagnostics(None, None, cases, revision="after", before=before,
                                               emit=lambda *args: events.append(args))
    assert [row["delta_from_before"] for row in after] == [-.5, .5]
    assert all(row["in_sample"] and not row["semantic_reasoning_proof"] for row in after)
    assert all("input_ids" not in row and "labels" not in row for _, row in events)
    with pytest.raises(ValueError, match="identity/order"):
        experiment._fixed_loss_diagnostics(None, None, cases[::-1], revision="bad", before=before,
                                            emit=lambda *_: None)


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_invalid_packed_cache_rejected_before_any_model_or_output(tmp_path, capacity):
    output = tmp_path / "unused"
    with pytest.raises(ValueError, match="packed_cache_mib"):
        experiment.run_experiment(profile="unused", output=output, mode="capacity",
                                  packed_cache_mib=capacity, device="cpu")
    assert not output.exists()


def test_fixed_cases_only_load_requested_tokens_and_keep_no_case_cache():
    calls = []

    class Examples:
        def __getitem__(self, index):
            calls.append(index)
            return SimpleNamespace(ordinary_input_ids=(1, 2), ordinary_labels=(-100, 2),
                                   provenance={"sample_hash": str(index)})

    cases = experiment._fixed_loss_cases(Examples(), [4, 2])
    assert calls == []
    assert cases[0][1]["sample_hash"] == "4"
    assert cases[0][1]["sample_hash"] == "4"
    assert calls == [4, 4]
    assert "input_ids" not in vars(cases)


def test_training_report_keeps_generation_digest_but_event_input_unchanged():
    from qwen_exo_booster.native_mid_lora_self_think import _hash
    sample = {"sample_index": 3, "think_generation": {"token_ids": [1, 2, 9], "terminated": True}}
    summary = experiment._training_sample_summary(sample)
    assert sample["think_generation"]["token_ids"] == [1, 2, 9]
    assert "token_ids" not in summary["think_generation"]
    assert summary["think_generation"]["token_ids_sha256"] == _hash([1, 2, 9])
    assert summary["think_generation"]["generated_tokens"] == 3


def test_disabled_heldout_evaluation_needs_no_tokenizer():
    assert experiment._evaluate(None, None, [], None, max_answer_tokens=128,
        routing_probe_tokens=512, revision="unused", emit=lambda *_: None) == []
