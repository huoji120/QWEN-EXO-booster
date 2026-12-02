"""CPU artifact/schema regression tests; these are not full-model parity evidence."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest
import torch


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[3]
gate = _module("spark_update_comparator", ROOT / "scripts/qwen_exo/compare_spark_training_updates.py")
checkpoint_tests = _module("spark_checkpoint_fixtures", Path(__file__).with_name("test_native_pipeline_checkpoint.py"))
real_pair = checkpoint_tests.real_pair
checkpoint = checkpoint_tests.checkpoint


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_raw_comparison_rejects_signed_zero(dtype, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialization"))
    with pytest.raises(gate.GateError, match="tensor_bytes"):
        gate.exact(torch.tensor([0.0], dtype=dtype), torch.tensor([-0.0], dtype=dtype))


def test_scalar_chunk_boundary_and_dtype(monkeypatch):
    monkeypatch.setattr(gate, "CHUNK_BYTES", 3)
    gate.exact(torch.tensor(2.0), torch.tensor(2.0))
    a = torch.arange(11, dtype=torch.float32)
    gate.exact(a, a.clone())
    b = a.clone()
    b[-1] += 1
    with pytest.raises(gate.GateError, match="tensor_bytes"):
        gate.exact(a, b)
    with pytest.raises(gate.GateError, match="tensor_metadata"):
        gate.exact(a, a.double())
    with pytest.raises(gate.GateError, match="float_bytes"):
        gate.exact(0.0, -0.0)
    with pytest.raises(gate.GateError, match="nonfinite"):
        gate.finite_tensor(torch.tensor([float("nan")]), "test")


def _json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    return str(path)


@pytest.fixture
def run_artifacts(real_pair, tmp_path, monkeypatch):
    """Use actual shard save/publish schema and real CPU Adam states.

    The CUDA RNG payload is a schema fixture only: no GPU runs in this test.
    """
    pair = real_pair
    tensors = pair["suffix"]._adapter_tensors()
    rng = checkpoint._capture_rng()
    rng["torch_cuda"] = [torch.arange(16, dtype=torch.uint8)]
    monkeypatch.setattr(checkpoint, "_capture_rng", lambda: deepcopy(rng))
    directory = tmp_path / "checkpoint"
    exported = []
    for rank in range(4):
        owned = {name: tensor for index, (name, tensor) in enumerate(tensors.items()) if index % 4 == rank}
        optimizer, state = checkpoint.load_checkpoint_shard(pair["adapter"], pair["state_path"],
            owned, rank, 4, pair["expected"])
        state["training"]["execution_memory_policy"] = {"query_chunk_size": 128, "cropping": False}
        gradients = {}
        for name, parameter in owned.items():
            parameter.grad = torch.full_like(parameter, 0.25)
            gradients[name] = parameter.grad.clone()
        optimizer.step()
        checkpoint.advance_after_step(state, [], 102, 4)
        state["progress"]["accepted_example_indices"].append(7)
        checkpoint.save_checkpoint_shard(directory, optimizer, owned, state)
        exported.append({"schema": "native-pipeline-capacity-numerics-v1", "capacity_only": False,
                         "source": state["source"], "parameters": {name: value.detach().clone() for name, value in owned.items()},
                         "gradients": gradients, "loss": 1.0, "gradient_norm": 0.5,
                         "input": {"sample_index": 3, "example_index": 7, "sample_hash": "a" * 64,
                                   "tokens": 256, "supervised_tokens": 32, "input_sha256": "b" * 64,
                                   "labels_sha256": "c" * 64, "capacity_only": False,
                                   "synthetic_capacity_input": False,
                                   "forward_output": {"dtype": "torch.bfloat16", "shape": [1, 64, 8],
                                                      "sha256": str(rank) * 64}}})
    checkpoint.publish_checkpoint(directory, 4)
    manifest_path = directory / "COMPLETE.json"
    manifest = gate.read_json(manifest_path)
    provenance = {"source_sha256": "d" * 64, "flags": {"mode": "train", "steps": 1, "candidate": False},
                  "parent": {**manifest["source"], "resume_complete_sha256": None}}
    provenance_path = _json(tmp_path / "provenance.json", provenance)
    all_paths = []
    for rank, numerical in enumerate(exported):
        numerics_path = tmp_path / f"numerics-{rank}.pt"
        torch.save(numerical, numerics_path)
        values = [
            ("assets_verified", {"manifest_sha256": "e" * 64}),
            ("ready", {"mode": "train", "optimizer_step": 101, "cursor": 3,
                       "parent": provenance["parent"], "owned_parameters": len(numerical["parameters"])}),
            ("step_verified", {**numerical["input"], "loss": 1.0, "gradient_norm_before_clip": 0.5,
                               "full_backward": True, "optimizer_update_performed": True,
                               "global_active_parameters": len(tensors), "active_parameters": len(numerical["gradients"]),
                               "inactive_parameters": 0, "seconds": 10.0, "forward_seconds": 3.0,
                               "backward_seconds": 5.0, "memory": {"peak_allocated_bytes": 100}}),
            ("checkpoint_committed", {"optimizer_step": 102, "complete_sha256": gate.sha_file(manifest_path),
                                      "shards": manifest["shards"]}),
            ("completed", {"mode": "train", "seconds": 20.0}),
        ]
        event_path = tmp_path / f"events-{rank}.jsonl"
        event_path.write_text("".join(json.dumps({"event": name, "rank": rank, "time": index, **value}) + "\n"
                                      for index, (name, value) in enumerate(values)), encoding="utf-8")
        all_paths.append({"numerics": str(numerics_path), "checkpoint": str(directory / f"rank-{rank:05d}.pt"),
                          "manifest": str(manifest_path), "events": str(event_path), "provenance": provenance_path})
    return all_paths, len(tensors)


def test_actual_saved_schema_four_owner_gate(run_artifacts, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialization"))
    paths, count = run_artifacts
    reports = [gate.compare_owner(path, path, rank, expected_parameters=count) for rank, path in enumerate(paths)]
    result = gate.aggregate(reports)
    assert result["passed"] and result["step_speedup_max_rank"] == 1.0
    assert result["performance"]["a"]["timing_sum_rank_seconds"]["seconds"] == 40.0
    assert result["performance"]["a"]["memory_sum_owners"]["peak_allocated_bytes"] == 400
    assert not torch.cuda.is_initialized()
    with pytest.raises(gate.GateError, match="four_unique_owners"):
        gate.aggregate(reports[:3] + reports[:1])
    changed = deepcopy(reports)
    changed[3]["common"]["input"]["labels_sha256"] = "f" * 64
    with pytest.raises(gate.GateError, match="labels_sha256"):
        gate.aggregate(changed)


@pytest.mark.parametrize("mutation", ["gradient", "labels", "forward", "norm", "capacity", "cuda_rng", "adam", "age"])
def test_owner_rejects_evidence_mutations(run_artifacts, tmp_path, mutation):
    paths, count = run_artifacts
    original = paths[0]
    changed = dict(original)
    if mutation in ("cuda_rng", "adam", "age"):
        payload = torch.load(original["checkpoint"], map_location="cpu", weights_only=True)
        if mutation == "cuda_rng":
            payload["rng"]["torch_cuda"] = []
        elif mutation == "adam":
            next(iter(payload["optimizer"]["state"].values()))["exp_avg"].reshape(-1)[0] += 1
        else:
            name = payload["parameter_names"][0]
            payload["progress"]["parameter_step_offsets"][name] += 1
        target = tmp_path / "changed-shard.pt"
        torch.save(payload, target)
        changed["checkpoint"] = str(target)
        # Deliberately keep the published manifest: a modified durable shard
        # must fail its receipt before its untrusted tensors are consumed.
    else:
        payload = torch.load(original["numerics"], map_location="cpu", weights_only=True)
        if mutation == "gradient":
            next(iter(payload["gradients"].values())).reshape(-1)[-1] += 1
        elif mutation == "labels":
            payload["input"]["labels_sha256"] = "f" * 64
        elif mutation == "forward":
            payload["input"]["forward_output"]["sha256"] = "f" * 64
        elif mutation == "norm":
            payload["gradient_norm"] = float("nan")
        else:
            payload["capacity_only"] = True
        target = tmp_path / "changed-numerics.pt"
        torch.save(payload, target)
        changed["numerics"] = str(target)
    with pytest.raises(gate.GateError):
        gate.compare_owner(original, changed, 0, expected_parameters=count)


def test_explicit_flag_allowlist():
    with pytest.raises(gate.GateError, match="value"):
        gate.compare_flags({"candidate": False}, {"candidate": True}, set(), "flags")
    assert "candidate" in gate.compare_flags({"candidate": False}, {"candidate": True}, {"candidate"}, "flags")


def test_cli_records_failure_without_loader_content(tmp_path, monkeypatch, capsys):
    def fail(_):
        raise ValueError("PRIVATE SAMPLE CONTENT")
    monkeypatch.setattr(gate, "read_json", fail)
    output = tmp_path / "failure.json"
    assert gate.main(["aggregate", "--reports", "a", "b", "c", "d", "--output", str(output)]) == 1
    assert "PRIVATE" not in output.read_text() + capsys.readouterr().out
    assert json.loads(output.read_text())["error"] == "ValueError"


@pytest.mark.parametrize("field", ["exp_avg", "exp_avg_sq", "step", "torch_cuda", "parameter_step_offsets"])
def test_nested_optimizer_rng_and_ages_are_exact(field):
    left = {"exp_avg": torch.tensor([0.0]), "exp_avg_sq": torch.tensor([1.0]),
            "step": torch.tensor(7.0), "torch_cuda": [torch.arange(8, dtype=torch.uint8)],
            "parameter_step_offsets": {"parameter": 2}}
    right = deepcopy(left)
    if field == "torch_cuda":
        right[field][0][-1] += 1
    elif field == "parameter_step_offsets":
        right[field]["parameter"] += 1
    else:
        right[field].add_(1)
    with pytest.raises(gate.GateError, match=field):
        gate.exact(left, right)


@pytest.fixture
def launch_artifacts(tmp_path):
    files = {}
    original = tmp_path / "parent.pt"
    torch.save({"progress": {"optimizer_step": 100, "optimizer_session_step": 20,
                            "next_sample_index": 9}}, original)
    for option, filename in (("--initial-adapter", "parent.adapter"), ("--data", "data.jsonl"),
                             ("--precomputed-think", "think.jsonl")):
        path = tmp_path / filename
        path.write_bytes(b"private fixture bytes")
        files[option] = path
    files["--training-state"] = original
    digests = {option: gate.sha_file(path) for option, path in files.items()}
    parent = {"adapter_sha256": digests["--initial-adapter"], "state_sha256": digests["--training-state"],
              "resume_complete_sha256": None}
    argv = ["--mode", "train", "--steps", "1", "--export-numerics",
            "--adapter-sha256", parent["adapter_sha256"], "--state-sha256", parent["state_sha256"],
            "--precomputed-think-sha256", digests["--precomputed-think"]]
    for option, path in files.items():
        argv += [option, "/training/" + path.name]
    launch_path = tmp_path / "launch.json"
    _json(launch_path, {"hosts": ["a", "b", "c", "d"], "child_pids": [1, 2, 3, 4],
                        "container_names": ["a", "b", "c", "d"], "trainer_arguments": argv})
    provenance = {"parent": parent, "launch_evidence": {
        "launch_path": str(launch_path), "launch_sha256": gate.sha_file(launch_path),
        "mounts": {"/training": str(tmp_path)},
        "files": {option: {"path": str(path), "before_sha256": digests[option], "after_sha256": digests[option]}
                  for option, path in files.items()}}}
    shard = {"progress": {"optimizer_session_step": 21},
             "training": {"prepared_sha256": digests["--data"], "precomputed_think_sha256": digests["--precomputed-think"]}}
    ready = {"optimizer_step": 100, "cursor": 9}
    return provenance, ready, shard


def test_original_launch_evidence_without_ready_parent(launch_artifacts, monkeypatch):
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialization"))
    provenance, ready, shard = launch_artifacts
    receipt = gate.verify_launch(provenance, ready, shard, None)
    assert receipt["launch_sha256"] == provenance["launch_evidence"]["launch_sha256"]
    assert receipt["flags"]["steps"] == "1"
    assert receipt["files"]["--training-state"] == provenance["parent"]["state_sha256"]


@pytest.mark.parametrize("mutation", ["launch_sha", "before_after", "file_changed", "mapping", "cursor", "step"])
def test_pinned_launch_evidence_rejects_drift(launch_artifacts, mutation):
    provenance, ready, shard = launch_artifacts
    evidence = provenance["launch_evidence"]
    if mutation == "launch_sha":
        evidence["launch_sha256"] = "f" * 64
    elif mutation == "before_after":
        evidence["files"]["--data"]["after_sha256"] = "f" * 64
    elif mutation == "file_changed":
        Path(evidence["files"]["--data"]["path"]).write_bytes(b"changed")
    elif mutation == "mapping":
        evidence["files"]["--data"]["path"] = evidence["files"]["--training-state"]["path"]
    elif mutation == "cursor":
        ready["cursor"] += 1
    else:
        ready["optimizer_step"] += 1
    with pytest.raises(gate.GateError):
        gate.verify_launch(provenance, ready, shard, None)


@pytest.mark.parametrize("extra", [["--steps", "1"], ["--transfer-dataset"], ["--mode=train"]])
def test_launch_argv_rejects_ambiguous_or_transfer(extra):
    with pytest.raises(gate.GateError):
        gate.launch_options(["--mode", "train", "--steps", "1", "--export-numerics", *extra])


def test_container_mapping_rejects_traversal(tmp_path):
    with pytest.raises(gate.GateError, match="noncanonical"):
        gate.mapped_path("/training/../outside", {"/training": str(tmp_path)})


def test_launch_resume_binds_actual_complete(run_artifacts, launch_artifacts, real_pair, tmp_path):
    paths, _ = run_artifacts
    provenance, ready, shard = launch_artifacts
    evidence = provenance["launch_evidence"]
    manifest = gate.read_json(paths[0]["manifest"])
    resume = tmp_path / "resume"
    resume.mkdir()
    complete = resume / "COMPLETE.json"
    complete.write_bytes(Path(paths[0]["manifest"]).read_bytes())
    launch = gate.read_json(evidence["launch_path"])
    options = gate.launch_options(launch["trainer_arguments"])
    for option, key, path in (("--initial-adapter", "adapter_sha256", real_pair["adapter"]),
                              ("--training-state", "state_sha256", real_pair["state_path"])):
        digest = gate.sha_file(path)
        provenance["parent"][key] = digest
        options[option] = "/training/" + Path(path).name
        options["--adapter-sha256" if key == "adapter_sha256" else "--state-sha256"] = digest
        evidence["files"][option] = {"path": str(path), "before_sha256": digest, "after_sha256": digest}
    digest = gate.sha_file(complete)
    provenance["parent"]["resume_complete_sha256"] = digest
    evidence["files"]["--resume-directory"] = {"path": str(complete), "before_sha256": digest, "after_sha256": digest}
    options["--resume-directory"] = "/training/resume"
    launch["trainer_arguments"] = [part for option, value in options.items()
                                    for part in ([option] if value is True else [option, value])]
    _json(Path(evidence["launch_path"]), launch)
    evidence["launch_sha256"] = gate.sha_file(evidence["launch_path"])
    ready.update(optimizer_step=manifest["progress"]["optimizer_step"],
                 cursor=manifest["progress"]["next_sample_index"])
    shard.update(rank=0, global_parameter_names=manifest["global_parameter_names"],
                 parameter_names=manifest["rank_parameter_names"][0])
    shard["progress"]["optimizer_session_step"] = manifest["progress"]["optimizer_session_step"] + 1
    receipt = gate.verify_launch(provenance, ready, shard, gate.checkpoint_module())
    assert receipt["files"]["--resume-directory"] == digest
    provenance["parent"]["resume_complete_sha256"] = "f" * 64
    with pytest.raises(gate.GateError, match="resume_digest"):
        gate.verify_launch(provenance, ready, shard, gate.checkpoint_module())
