"""CPU-only exact epoch metadata and actual Adam-age evidence."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from qwen_exo_booster.native_mid_lora_experiment import _dataset_epoch_metadata
from qwen_exo_booster.native_pipeline_training import (
    _apply_dataset_epoch, _capacity_optimizer_steps, run_pipeline,
)


def parser():
    path = Path(__file__).resolve().parents[3] / "scripts/qwen_exo/run_native_pipeline.py"
    spec = importlib.util.spec_from_file_location("native_pipeline_epoch_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_parser()


def argv():
    return ["--profile", "/synthetic/model", "--initial-adapter", "/synthetic/initial.safetensors",
            "--training-state", "/synthetic/initial.training.pt", "--adapter-sha256", "a" * 64,
            "--state-sha256", "b" * 64, "--weight-manifest", "/synthetic/weights.json",
            "--weight-manifest-sha256", "c" * 64, "--output", "/synthetic/run", "--mode", "train",
            "--authorize-gpu", "--authorize-training", "--data", "/synthetic/data",
            "--precomputed-think", "/synthetic/cache", "--precomputed-think-sha256", "d" * 64,
            "--resume-directory", "/synthetic/parent", "--sample-order", "/synthetic/order",
            "--sample-order-sha256", "e" * 64]


def test_cli_rejects_transfer_and_restart_together():
    with pytest.raises(SystemExit):
        parser().parse_args(argv() + ["--transfer-dataset", "--restart-dataset-epoch"])


@pytest.mark.parametrize("fault", ["transfer", "capacity", "no_parent", "no_order", "no_order_sha"])
def test_restart_invalid_boundaries_reject_before_any_gpu_initialization(fault):
    args = parser().parse_args(argv() + ["--restart-dataset-epoch"])
    if fault == "transfer":
        args.transfer_dataset = True
    elif fault == "capacity":
        args.mode = "capacity"
    elif fault == "no_parent":
        args.resume_directory = None
    elif fault == "no_order":
        args.sample_order = None
    else:
        args.sample_order_sha256 = None
    with pytest.raises(ValueError, match="epoch_restart_requires_same_order_distributed_training"):
        run_pipeline(args)


def test_restart_metadata_preserves_optimizer_rng_gradients_and_ages(tmp_path):
    parameter = torch.nn.Parameter(torch.tensor([0.5, -0.25]))
    optimizer = torch.optim.AdamW([parameter], lr=0.001)
    parameter.grad = torch.tensor([0.25, -0.5])
    optimizer.step()
    gradient = parameter.grad.clone()
    weights = parameter.detach().clone()
    saved_adam = copy.deepcopy(optimizer.state_dict())
    rng = torch.random.get_rng_state().clone()
    config = {"first_layer": 16, "last_layer": 47}
    progress = {"optimizer_step": 7460, "optimizer_session_step": 4327, "next_sample_index": 89,
        "accepted_example_indices": list(range(89)), "parameter_step_offsets": {"p": 4326},
        "parameter_birth_steps": {"p": 4326}, "parameter_inactive_steps": {"p": 0},
        "dataset_epoch": {"index": 2, "prepared_sha256": "a" * 64, "lineage": []}}
    state = {"training": {"prepared_sha256": "a" * 64, "sample_order_sha256": "b" * 64,
        "config": config, "learning_rate": 0.001}, "progress": progress, "adapter_sha256": "c" * 64,
        "optimizer": optimizer, "rng": rng}
    parent_path = tmp_path / "COMPLETE.json"
    parent_path.write_text('{"synthetic":"metadata"}')
    epoch = _dataset_epoch_metadata(state, restart=True, state_path=parent_path, prepared_sha256="a" * 64)
    before = copy.deepcopy(progress)
    metadata = _apply_dataset_epoch(state, {"prepared_sha256": "a" * 64, "sample_order_sha256": "b" * 64}, epoch, restart=True)
    assert metadata == {"old_sha256": "a" * 64, "new_sha256": "a" * 64, "new_cursor": 0,
        "optimizer_step": 7460, "optimizer_session_step": 4327}
    assert progress["next_sample_index"] == 0 and progress["accepted_example_indices"] == []
    assert epoch["index"] == 3 and epoch["origin"]["next_sample_index"] == 89
    assert state["training"]["restart_dataset_epoch"] is True and state["training"]["dataset_transfer"] is False
    assert state["training"]["config"] is config and state["optimizer"] is optimizer and state["rng"] is rng
    for key in ("optimizer_step", "optimizer_session_step", "parameter_step_offsets",
                "parameter_birth_steps", "parameter_inactive_steps"):
        assert progress[key] == before[key]
    assert torch.equal(parameter, weights) and torch.equal(parameter.grad, gradient)
    assert torch.equal(torch.random.get_rng_state(), rng)
    after = optimizer.state_dict()
    assert after["param_groups"] == saved_adam["param_groups"]
    for key, value in after["state"][0].items():
        assert torch.equal(value, saved_adam["state"][0][key])


def test_capacity_sidecar_reads_real_active_and_inactive_adam_steps_without_advancing_state():
    old = torch.nn.Parameter(torch.tensor([0.5]))
    fresh = torch.nn.Parameter(torch.tensor([0.0]))
    inactive = torch.nn.Parameter(torch.tensor([0.0]))
    optimizer = torch.optim.AdamW([old, fresh, inactive], lr=0.001)
    old.grad = torch.ones_like(old)
    optimizer.step()
    old.grad = torch.ones_like(old)
    fresh.grad = torch.ones_like(fresh)
    optimizer.step()
    state = {"progress": {"optimizer_step": 7435, "optimizer_session_step": 4302}}
    before = copy.deepcopy(state)
    result = _capacity_optimizer_steps(optimizer, {"old.B": old, "new.B": fresh, "unrouted.B": inactive}, state)
    assert result == {"schema": "native-pipeline-capacity-adam-steps-v1",
        "parent_optimizer_step": 7435, "parent_optimizer_session_step": 4302,
        "parameter_steps": {"old.B": 2, "new.B": 1, "unrouted.B": 0}}
    assert state == before
    assert inactive not in optimizer.state
    optimizer.state[old]["step"] = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="invalid_actual_optimizer_step"):
        _capacity_optimizer_steps(optimizer, {"old.B": old}, state)
