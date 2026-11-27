"""CPU-only input and execution-policy gates for the isolated capacity runner."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_exo_booster import native_long_context_training as training


def test_full_128k_case_is_not_cropped():
    length = 131072
    row = {"case_id": "full", "input_ids": [7] * length,
           "labels": [-100] * (length - 3) + [7] * 3}
    info = training.validate_case(row, model_cap=262144, vocab_size=100)
    assert info["sequence_tokens"] == length
    assert info["supervised_tokens"] == 3
    assert info["label_first"] == length - 3
    assert len(row["input_ids"]) == length
    with pytest.raises(ValueError):
        training.validate_case(row, model_cap=32768, vocab_size=100)


@pytest.mark.parametrize("labels", [[7, 7], [-100, -100], [-100, 8], [-100, True]])
def test_untrainable_or_changed_labels_rejected(labels):
    with pytest.raises(ValueError):
        training.validate_case({"case_id": "bad", "input_ids": [7, 7], "labels": labels},
                               model_cap=10, vocab_size=100)


def test_index_is_lazy_and_detects_source_changes(tmp_path):
    path = tmp_path / "cases.jsonl"
    row = {"case_id": "one", "input_ids": [1, 2, 3], "labels": [-100, -100, 3]}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    records = training.index_cases(path, model_cap=100, vocab_size=100)
    assert len(records) == 1
    assert "input_ids" not in records[0]
    assert training.read_case(path, records[0]) == row
    path.write_text(json.dumps({**row, "case_id": "two"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        training.read_case(path, records[0])


def test_execution_policy_restores_identity_even_on_error():
    @dataclass(frozen=True)
    class Config:
        gradient_checkpointing: bool = False
        checkpoint_group_size: int = 1
        offload_checkpoints: bool = False
        rank: int = 32

    original = Config()
    suffix = SimpleNamespace(config=original)
    with pytest.raises(RuntimeError):
        with training.execution_config(suffix, checkpoint_group_size=4, offload_checkpoints=True):
            assert suffix.config.checkpoint_group_size == 4
            assert suffix.config.offload_checkpoints
            assert suffix.config.gradient_checkpointing
            assert suffix.config.rank == original.rank
            raise RuntimeError("test failure")
    assert suffix.config is original


def test_authorization_precedes_model_or_file_access():
    with pytest.raises(ValueError):
        training.run(SimpleNamespace(authorize_gpu=False, authorize_test_update=True))


@pytest.mark.parametrize("destination", ["root", "child", "relative"])
def test_capacity_probe_rejects_source_tree_output_before_model_access(tmp_path, monkeypatch, destination):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.chdir(repo)
    output = {"root": repo, "child": repo / "data" / tmp_path.name,
              "relative": Path("data") / tmp_path.name}[destination]
    # A missing external profile prevents reaching GPU work even without the guard.
    with pytest.raises(ValueError, match="Private capacity probe output.*outside the source tree"):
        training.main([
            "--profile", str(tmp_path / "missing-profile"),
            "--adapter", str(tmp_path / "missing.safetensors"),
            "--output", str(output), "--oracle-only",
            "--authorize-gpu", "--authorize-test-update",
        ])


def test_help_does_not_import_gpu_stack(monkeypatch, capsys):
    import builtins

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "torch" and not name.startswith("torch.")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(SystemExit) as stopped:
        training.main(["--help"])
    assert stopped.value.code == 0
    assert "--authorize-test-update" in capsys.readouterr().out


def test_oracle_complete_vector_norms_and_distinct_repeat_reference():
    import torch

    native = {"shared": torch.tensor([3., 4.])}
    bounded = {"shared": torch.tensor([3., 0.])}
    repeated = {"shared": torch.tensor([0., 4.])}
    first = training._gradient_comparison(native, bounded, 2., 2.25)
    assert first["baseline_gradient_l2"] == 5.
    assert first["candidate_gradient_l2"] == 3.
    assert first["gradient_l2_difference"] == 4.
    assert first["gradient_relative_l2"] == pytest.approx(.8)
    assert first["gradient_cosine"] == pytest.approx(.6)
    assert first["loss_abs_difference"] == .25
    assert first["gradient_abs_max_tensor"] == "shared"
    assert first["gradient_differing_tensor_count"] == 1
    vs_native = training._gradient_comparison(native, repeated, 2., 2.5)
    vs_bounded = training._gradient_comparison(bounded, repeated, 2.25, 2.5)
    assert vs_native["gradient_l2_difference"] == 3.
    assert vs_native["gradient_cosine"] == pytest.approx(.8)
    assert vs_bounded["gradient_l2_difference"] == 5.
    assert vs_bounded["gradient_cosine"] == 0.
    assert vs_bounded["loss_abs_difference"] == .25


def test_oracle_missing_active_leaves_are_zero_extended_not_dropped():
    import torch

    baseline = {"shared": torch.tensor([3.]), "expert_old": torch.tensor([4.])}
    candidate = {"shared": torch.tensor([3.]), "expert_new": torch.tensor([12.])}
    compared = training._gradient_comparison(baseline, candidate, 1., 1.)
    assert compared["baseline_gradient_l2"] == 5.
    assert compared["candidate_gradient_l2"] == pytest.approx(153. ** .5)
    assert compared["gradient_l2_difference"] == pytest.approx(160. ** .5)
    assert compared["gradient_abs_max_difference"] == 12.
    assert compared["gradient_abs_max_tensor"] == "expert_new"
    assert compared["gradient_differing_tensor_count"] == 2
    assert compared["active_names_symmetric_difference"] == ["expert_new", "expert_old"]
    assert not compared["active_names_equal"]
    assert not compared["gradient_values_exact"]


def test_oracle_zero_norm_activity_and_exact_repeat_remain_distinct():
    import torch

    baseline = {"shared": torch.zeros(2)}
    repeated = training._gradient_comparison(baseline, baseline, 1., 1.)
    assert repeated["gradient_values_exact"]
    assert repeated["gradient_cosine"] is None
    assert repeated["gradient_relative_l2"] is None
    assert repeated["gradient_abs_max_tensor"] is None
    changed_activity = training._gradient_comparison(
        baseline, {**baseline, "expert": torch.zeros(1)}, 1., 1.)
    assert changed_activity["gradient_l2_difference"] == 0.
    assert not changed_activity["gradient_values_exact"]
    json.dumps(changed_activity, allow_nan=False)


def test_oracle_comparison_rejects_changed_tensor_contract():
    import torch

    with pytest.raises(ValueError):
        training._gradient_comparison({"p": torch.zeros(2)}, {"p": torch.zeros(3)}, 0., 0.)
    with pytest.raises(ValueError):
        training._gradient_comparison({"p": torch.zeros(2)}, {"p": torch.zeros(2).double()}, 0., 0.)
