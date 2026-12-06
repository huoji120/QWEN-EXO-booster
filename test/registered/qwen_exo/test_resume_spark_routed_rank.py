"""Content-blind controller contract tests; fixtures are synthetic metadata only."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def resume(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("routed_rank_resume", directory / "resume_spark_routed_rank.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def save(tmp_path, resume):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return resume.expanded.pin(path)
    return write


@pytest.fixture
def migration_fixture(tmp_path, save, resume):
    names = [f"layer{rank}.lora_A" for rank in range(4)]
    config = {"first_layer": 16, "last_layer": 47, "rank": 32, "alpha": 16,
              "attention_rank": 16, "attention_alpha": 16, "routed_rank": 4, "routed_alpha": 8}
    progress = {"optimizer_step": 8100, "optimizer_session_step": 4900, "next_sample_index": 640,
                "accepted_example_indices": [639], "parameter_step_offsets": dict.fromkeys(names, 100),
                "parameter_birth_steps": dict.fromkeys(names, 100), "parameter_inactive_steps": dict.fromkeys(names, 7)}
    original = {"schema": "native-pipeline-lora-complete-v1", "world_size": 4,
                "global_parameter_names": names, "rank_parameter_names": [[name] for name in names],
                "training": {"config": config, "context_query_chunk_size": 128},
                "adapter_metadata": {"config": config}, "progress": progress,
                "source": {"adapter_sha256": "a" * 64, "state_sha256": "b" * 64}}
    shards = [{"rank": rank, "file": f"rank-{rank:05d}.pt", "sha256": "c" * 64} for rank in range(4)]
    original["shards"] = shards
    capture = {"checkpoint": {"directory": str(tmp_path / "original"), "complete_sha256": "d" * 64,
                              "optimizer_step": 8100, "cursor": 640}}
    expanded = copy.deepcopy(original)
    expanded["training"]["config"].update(routed_rank=16, routed_alpha=32)
    expanded["adapter_metadata"]["config"] = copy.deepcopy(expanded["training"]["config"])
    for rank in range(4):
        for block in range(1, 4):
            name = f"layer{rank}.rank_blocks.{block}.lora_B"
            expanded["global_parameter_names"].append(name)
            expanded["rank_parameter_names"][rank].append(name)
            expanded["progress"]["parameter_step_offsets"][name] = 4900
            expanded["progress"]["parameter_birth_steps"][name] = 4900
            expanded["progress"]["parameter_inactive_steps"][name] = 0
    expanded["shards"] = []
    for rank in range(4):
        pin = save(f"candidate/rank-{rank:05d}.pt", {"synthetic_owner": rank})
        expanded["shards"].append({"rank": rank, "file": f"rank-{rank:05d}.pt", "sha256": pin["sha256"]})
    adapter = save("adapter.json", {"synthetic": "adapter"})
    state = save("state.json", {"synthetic": "state"})
    expanded["source"] = {"adapter_sha256": adapter["sha256"], "state_sha256": state["sha256"]}
    complete = save("candidate/COMPLETE.json", expanded)
    migration = {"schema": resume.MIGRATION_SCHEMA, "routed_rank": 16, "old_routed_rank": 4,
                 "routed_alpha": 32, "block_width": 4, "first_layer": 16, "last_layer": 47,
                 "parent": dict(capture["checkpoint"], shards=shards), "parent_source": original["source"],
                 "training_started": False, "gpu_validated": False,
                 "verification": dict.fromkeys(resume.VERIFICATION, True),
                 "optimizer_step": 8100, "next_sample_index": 640, "optimizer_session_step": 4900,
                 "distributed_checkpoint": {"directory": str(tmp_path / "candidate"), "complete_sha256": complete["sha256"]},
                 "retained_parameters": 4, "new_parameters": 12, "total_parameters": 16,
                 "adapter": adapter, "training_state": state}
    return SimpleNamespace(capture=capture, original=original, expanded=expanded, migration=migration,
                           active={"root": str(tmp_path)}, pin=save("migration.json", migration))


def test_manifest_cardinality_not_fixed_98800(resume, migration_fixture):
    f = migration_fixture
    receipt, checkpoint, manifest = resume.validate_migration(f.pin, f.capture, f.original, f.active)
    assert checkpoint["cursor"] == 640 and checkpoint["optimizer_step"] == 8100
    assert receipt["total_parameters"] == len(manifest["global_parameter_names"]) == 16


@pytest.mark.parametrize("corruption", ["cursor", "old-age", "birth", "layers", "lr", "cardinality", "shard"])
def test_migration_rejects_changed_training_or_state(resume, migration_fixture, save, corruption):
    f = migration_fixture
    if corruption == "cursor":
        f.expanded["progress"]["next_sample_index"] += 1
    elif corruption == "old-age":
        f.expanded["progress"]["parameter_inactive_steps"]["layer0.lora_A"] += 1
    elif corruption == "birth":
        f.expanded["progress"]["parameter_birth_steps"]["layer0.lora_A"] += 1
    elif corruption == "layers":
        f.expanded["training"]["config"]["last_layer"] = 31
    elif corruption == "lr":
        f.expanded["training"]["learning_rate"] = 0.1
    elif corruption == "cardinality":
        f.migration["total_parameters"] = 98800
    else:
        save("candidate/rank-00003.pt", {"changed": True})
    f.migration["distributed_checkpoint"]["complete_sha256"] = save("candidate/COMPLETE.json", f.expanded)["sha256"]
    with pytest.raises(ValueError):
        resume.validate_migration(save("migration.json", f.migration), f.capture, f.original, f.active)


@pytest.fixture
def capacity_fixture(tmp_path, save, resume):
    root = str(tmp_path)
    selection = {key: str(tmp_path / (key + ".json")) for key in ("data", "precomputed_think", "sample_order")}
    active = {"root": root, "selection": selection, "target_count": 3,
              "options": {"hosts": ["a", "b", "c", "d"], "query_chunk_size": 128}}
    capture = {"checkpoint": {"cursor": 1}}
    checkpoint = {"directory": str(tmp_path / "parent")}
    migration = {key: {"path": str(tmp_path / (key + ".pt")), "sha256": ("a" if key == "adapter" else "b") * 64}
                 for key in ("adapter", "training_state")}
    source = str(tmp_path / "source")
    argv = ["--mode", "capacity", "--steps", "1", "--training-allocator-reclaim-mib", "8192",
            "--capacity-tokens", "128", "--supervised-tokens", "127", "--resume-directory", "/training/parent",
            "--initial-adapter", "/training/adapter.pt", "--training-state", "/training/training_state.pt",
            "--adapter-sha256", "a" * 64, "--state-sha256", "b" * 64]
    argv += ["--training-qsa-cache-mib", "192", "--training-qsa-reuse-kv"]
    for key in selection:
        argv += ["--" + key.replace("_", "-"), "/training/" + key + ".json"]
    launch = {"hosts": active["options"]["hosts"], "source_directory": source, "child_pids": [1, 2, 3, 4],
              "container_names": ["r0", "r1", "r2", "r3"], "run_id": "capacity-test", "trainer_arguments": argv}
    metrics = [{"rank": rank, "full_backward": True, "optimizer_update_performed": True,
                "gradient_norm_before_clip": 0.5, "loss": 1.2, "memory": {"peak_allocated": 1024}}
               for rank in range(4)]
    result = {"passed": True, "mode": "capacity", "world_size": 4, "full_sequence_backward": True,
              "checkpoint_published": False, "capacity_update_discarded": True, "source_files_unchanged": True,
              "training_allocator_reclaim_mib": 8192, "cases": [{"input": {"capacity_only": True,
              "synthetic_capacity_input": True, "tokens": 128, "supervised_tokens": 127}, "ranks": metrics}]}
    owner_rows = []
    for rank in range(4):
        result_pin = save(f"r{rank}/result.json", result)
        events = tmp_path / f"r{rank}/events.jsonl"
        events.write_text("\n".join(json.dumps(row) for row in (
            {"event": "step_verified", **metrics[rank]}, {"event": "completed", "rank": rank, "mode": "capacity"})), encoding="utf-8")
        owner_rows.append({"rank": rank, "result": result_pin, "events": resume.expanded.pin(events)})
    controller = {"passed": True, "run_id": "capacity-test", "exit_codes": {str(rank): 0 for rank in range(4)},
                  "ranks": [copy.deepcopy(result) for _ in range(4)]}
    trial = {"kind": "representative_large", "capacity_kind": "synthetic", "capacity_update_discarded": True,
             "input_tokens": 128, "length_census": save("lengths.json", {"schema": "spark-routed-rank-length-census-v1",
                "selection": selection, "start_cursor": 1, "lengths": [64, 128], "max_length": 128}),
             "launch": save("launch.json", launch), "controller_result": save("controller-result.json", controller),
             "ranks": owner_rows}
    return SimpleNamespace(active=active, capture=capture, checkpoint=checkpoint, migration=migration,
                           source=source, trial=trial, launch=launch, controller=controller)


def test_full_head_capacity_is_discarded_not_checkpoint(resume, capacity_fixture):
    f = capacity_fixture
    resume.validate_capacity(f.trial, f.active, f.capture, f.migration, f.checkpoint, f.source)


@pytest.mark.parametrize("corruption", ["export", "short-head", "smaller", "checkpoint", "events", "backward", "nonfinite"])
def test_capacity_fail_closed(resume, capacity_fixture, save, corruption):
    f = capacity_fixture
    if corruption == "export":
        f.launch["trainer_arguments"].append("--export-numerics")
    elif corruption == "short-head":
        index = f.launch["trainer_arguments"].index("--supervised-tokens")
        f.launch["trainer_arguments"][index + 1] = "64"
    elif corruption == "smaller":
        f.trial["input_tokens"] = 64
    elif corruption == "checkpoint":
        f.trial["checkpoint"] = f.checkpoint
    elif corruption == "events":
        Path(f.trial["ranks"][0]["events"]["path"]).write_text("{}", encoding="utf-8")
    else:
        metric = f.controller["ranks"][0]["cases"][0]["ranks"][0]
        metric["full_backward" if corruption == "backward" else "gradient_norm_before_clip"] = False if corruption == "backward" else float("nan")
        f.trial["ranks"][0]["result"] = save("r0/result.json", f.controller["ranks"][0])
    f.trial["launch"] = save("launch.json", f.launch)
    f.trial["controller_result"] = save("controller-result.json", f.controller)
    with pytest.raises(ValueError):
        resume.validate_capacity(f.trial, f.active, f.capture, f.migration, f.checkpoint, f.source)


@pytest.fixture
def capacity_failure_fixture(tmp_path, save, resume, migration_fixture, capacity_fixture):
    f, c = migration_fixture, capacity_fixture
    for rank, shard in enumerate(f.original["shards"]):
        shard["sha256"] = save(f"original/rank-{rank:05d}.pt", {"original_owner": rank})["sha256"]
    f.capture["checkpoint"]["complete_sha256"] = save("original/COMPLETE.json", f.original)["sha256"]
    f.migration["parent"] = dict(f.capture["checkpoint"], shards=f.original["shards"])
    cursor = f.capture["checkpoint"]["cursor"]
    c.active["target_count"] = cursor + 2
    active_pin = save("active/plan.json", c.active)
    f.capture.update(active_output=str(tmp_path / "active"), active_plan_sha256=active_pin["sha256"])
    capture_pin = save("capture.json", f.capture)
    census = {"schema": "spark-routed-rank-length-census-v1", "selection": c.active["selection"],
              "start_cursor": cursor, "lengths": [64, 128], "max_length": 128}
    source_file = save("source/source.json", {"synthetic_source": True})
    source_pin = save("source-manifest.json", {"files": {"source.json": source_file["sha256"]}})
    argv = c.launch["trainer_arguments"]
    for option, value in (("--resume-directory", "/training/candidate"),
                          ("--initial-adapter", "/training/adapter.json"),
                          ("--training-state", "/training/state.json"),
                          ("--adapter-sha256", f.migration["adapter"]["sha256"]),
                          ("--state-sha256", f.migration["training_state"]["sha256"])):
        argv[argv.index(option) + 1] = value
    controller_pin = save("failed-controller.json", {"run_id": c.launch["run_id"], "passed": False})
    oom = [{"rank": rank, "integrity_failure": False, "cuda_oom": rank == 2} for rank in range(4)]
    failure = {"schema": resume.CAPACITY_FAILURE_SCHEMA, "capture": capture_pin,
               "source_manifest": source_pin, "source_directory": c.source, "attempted_rank": 16,
               "failure_kind": "cuda_oom", "full_context": True, "batch_size": 1, "world_size": 4,
               "owned_ranks": [0, 1, 2, 3], "migration": save("migration.json", f.migration),
               "launch": save("failed-launch.json", c.launch), "controller_result": controller_pin,
               "oom_evidence": save("oom.json", oom), "evidence": [controller_pin],
               "input_tokens": 128, "length_census": save("failure-lengths.json", census)}
    return SimpleNamespace(failure=failure, capture_pin=capture_pin, source_pin=source_pin,
                           launch=c.launch, migration=f.migration, census=census, oom=oom)


@pytest.mark.parametrize("kind", ["cuda_oom", "host_oom"])
def test_bound_maximum_capacity_failure_is_accepted(resume, save, capacity_failure_fixture, kind):
    f = capacity_failure_fixture
    f.failure["failure_kind"] = kind
    if kind == "host_oom":
        for row in f.oom:
            row["cuda_oom"] = False
        f.oom[2].update(owned=True, oom_killed=True)
        f.failure["oom_evidence"] = save("oom.json", f.oom)
    resume.validate_capacity_failure(save("failure.json", f.failure), f.capture_pin, f.source_pin)


@pytest.mark.parametrize("option,value", [
    ("--mode", "train"), ("--capacity-tokens", "64"), ("--supervised-tokens", "64"),
    ("--initial-adapter", "/training/other-adapter.json"), ("--adapter-sha256", "e" * 64),
    ("--training-state", "/training/other-state.json"), ("--state-sha256", "e" * 64),
    ("--resume-directory", "/training/original"), ("--data", "/training/other-data.json"),
])
def test_capacity_failure_rejects_unbound_launch(resume, save, capacity_failure_fixture, option, value):
    f = capacity_failure_fixture
    argv = f.launch["trainer_arguments"]
    argv[argv.index(option) + 1] = value
    f.failure["launch"] = save("failed-launch.json", f.launch)
    with pytest.raises(ValueError):
        resume.validate_capacity_failure(save("failure.json", f.failure), f.capture_pin, f.source_pin)


@pytest.mark.parametrize("corruption", ["missing", "selection", "cursor", "incomplete", "empty", "maximum", "tokens"])
def test_capacity_failure_requires_complete_bound_census(resume, save, capacity_failure_fixture, corruption):
    f = capacity_failure_fixture
    if corruption == "selection":
        f.census["selection"] = {}
    elif corruption == "cursor":
        f.census["start_cursor"] += 1
    elif corruption in ("incomplete", "empty"):
        f.census["lengths"] = [128] if corruption == "incomplete" else []
    elif corruption == "maximum":
        f.census["max_length"] = 64
    elif corruption == "tokens":
        f.failure["input_tokens"] = 64
    f.failure["length_census"] = save("failure-lengths.json", f.census)
    if corruption == "missing":
        del f.failure["length_census"]
    with pytest.raises(ValueError):
        resume.validate_capacity_failure(save("failure.json", f.failure), f.capture_pin, f.source_pin)


@pytest.mark.parametrize("corruption", ["parent", "rank", "state", "checkpoint", "source"])
def test_capacity_failure_rejects_changed_migration_or_source(resume, save, capacity_failure_fixture, corruption):
    f = capacity_failure_fixture
    if corruption == "parent":
        f.migration["parent"]["directory"] += "-other"
    elif corruption == "rank":
        f.migration.update(routed_rank=8, routed_alpha=16)
    elif corruption == "state":
        f.migration["training_state"] = save("other-state.json", {"unrelated": True})
    elif corruption == "checkpoint":
        f.migration["distributed_checkpoint"]["complete_sha256"] = "e" * 64
    else:
        save("source/source.json", {"changed_source": True})
    f.failure["migration"] = save("migration.json", f.migration)
    with pytest.raises(ValueError):
        resume.validate_capacity_failure(save("failure.json", f.failure), f.capture_pin, f.source_pin)


@pytest.mark.parametrize("field", ["optimizer_step", "cursor"])
def test_capacity_failure_rejects_capture_progress_mismatch(resume, save, capacity_failure_fixture, field):
    f = capacity_failure_fixture
    capture = resume.expanded.resolve_pin(f.capture_pin)
    capture["checkpoint"][field] += 1
    capture_pin = save("changed-capture.json", capture)
    f.failure["capture"] = capture_pin
    with pytest.raises(ValueError, match="checkpoint progress differs"):
        resume.validate_capacity_failure(save("failure.json", f.failure), capture_pin, f.source_pin)


def test_no_rank8_without_confirmed_rank16_memory_failure(resume, save):
    gate = save("gate.json", {"schema": resume.GATES_SCHEMA, "selected_rank": 8,
                              "capture": {}, "migration": {}, "source_manifest": {}})
    with pytest.raises(ValueError, match="rank16 memory failure"):
        resume.validate_gates(gate, {}, {}, {}, {}, {}, {"routed_rank": 8}, {}, {})


@pytest.mark.parametrize("rank", [8, 16])
def test_owner_gradient_proof_requires_every_extra_block(resume, monkeypatch, save, rank):
    torch = pytest.importorskip("torch")
    import compare_spark_training_updates as compare
    names = ["layer.lora_A"]
    extra = [f"layer.rank_blocks.{block}.lora_B" for block in range(1, rank // 4)]
    launch = save("native-launch.json", {"synthetic_fixture": True})
    def run(side):
        own = names if side == "baseline" else names + extra
        return {"manifest": {"training": {"config": {"routed_rank": 4 if side == "baseline" else rank}}},
                "shard": {"parameter_names": own}, "numerics": {"input": {"forward_output": {"sha256": "a" * 64}},
                    "loss": 0.2, "gradients": {name: torch.ones(2, 4) for name in extra}},
                "launch": {"verified": True}, "receipts": {},
                "provenance": {"parent": {}, "source_sha256": "b" * 64,
                    "launch_evidence": {"launch_path": launch["path"]}}}
    runs = {side: run(side) for side in ("baseline", "candidate")}
    paths = [{"side": side, "manifest": save(side + "/manifest.json", {"global_parameter_names": names})["path"]}
             for side in ("baseline", "candidate")]
    monkeypatch.setattr(compare, "checkpoint_module", lambda: None)
    monkeypatch.setattr(compare, "load_run", lambda paths, *args: runs[paths["side"]])
    proof = resume.owner_proof(*paths, 0)
    assert set(proof["new_b_blocks"]) == {str(block) for block in range(1, rank // 4)}
    runs["candidate"]["numerics"]["gradients"][extra[-1]].zero_()
    with pytest.raises(ValueError, match="Each added block"):
        resume.owner_proof(*paths, 0)


def test_owner_proof_rejects_changed_forward_hash(resume, monkeypatch, save):
    pytest.importorskip("torch")
    import compare_spark_training_updates as compare
    a = {"numerics": {"input": {"forward_output": "before"}, "loss": 0.2}}
    b = {"numerics": {"input": {"forward_output": "after"}, "loss": 0.2}}
    paths = [{"side": side, "manifest": save(side + ".json", {"global_parameter_names": ["p"]})["path"]}
             for side in ("a", "b")]
    monkeypatch.setattr(compare, "checkpoint_module", lambda: None)
    monkeypatch.setattr(compare, "load_run", lambda paths, *args: a if paths["side"] == "a" else b)
    with pytest.raises(ValueError):
        resume.owner_proof(*paths, 0)


@pytest.mark.parametrize("unexpected", [False, True])
def test_oom_reconciles_and_stops_without_downgrade(resume, monkeypatch, tmp_path, save, unexpected):
    output = tmp_path / "resume"
    original = {"directory": str(tmp_path / "original"), "complete_sha256": "a" * 64,
                "optimizer_step": 8100, "cursor": 640}
    checkpoint = dict(original, directory=str(tmp_path / "expanded"), complete_sha256="b" * 64)
    latest = dict(checkpoint, optimizer_step=8101, cursor=641)
    capture = save("capture.json", {"checkpoint": original})
    plan = {"output": str(output), "root": str(tmp_path), "capture": capture, "checkpoint": checkpoint,
            "start_cursor": 640, "base_step": original["optimizer_step"] - original["cursor"],
            "target_step": 8200, "target_count": 740,
            "routed_rank": 16, "migration": {}, "gates": {}, "options": {"query_chunk_size": 128}}
    plan_pin = save("resume/plan.json", plan)
    calls = []
    def atomic(path, value):
        Path(path).write_text(json.dumps(value), encoding="utf-8")
    module = SimpleNamespace(identity=lambda pid: {"pid": pid}, atomic=atomic, require_stopped=lambda state: None)
    manifest = {"training": {"context_query_chunk_size": 128}, "adapter_metadata": {"config": {"last_layer": 47}}}
    monkeypatch.setattr(resume, "validate_plan", lambda *args, **kwargs: (module, {}, manifest))
    monkeypatch.setattr(resume.supervisor, "cpu_prefix", lambda *args: None)
    monkeypatch.setattr(resume.supervisor, "check_markers", lambda *args: None)
    def execute(module_, current, *args):
        calls.append("execute")
        if unexpected:
            Path(current["output"]).mkdir()
            atomic(Path(current["output"]) / "phase.json", {"status": "failed", "oom_evidence": True})
            raise RuntimeError("owned monitor closure failed")
        return {"oom_evidence": True}, None
    monkeypatch.setattr(resume.supervisor, "execute_phase", execute)
    monkeypatch.setattr(resume.supervisor, "reconcile", lambda *args: (calls.append("reconcile") or latest, True, {}))
    monkeypatch.setattr(resume.supervisor, "next_policy", lambda *args: pytest.fail("must not reduce topology"))
    monkeypatch.setattr(resume.supervisor, "migrate", lambda *args: pytest.fail("must not drop trained blocks"))
    with pytest.raises(RuntimeError if unexpected else ValueError,
                       match="owned monitor" if unexpected else "Cannot downgrade"):
        resume.authorize(SimpleNamespace(output=output, plan_sha256=plan_pin["sha256"]))
    assert calls == ["execute", "reconcile"]
    assert resume.load(output / "stopped-checkpoint.json") == latest
    failure = resume.load(output / "failure.json")
    assert failure["checkpoint"] == latest and failure["automatic_rank_downgrade"] is False
    assert failure["reconciled"] is True and failure["reconciliation_error"] is None
    assert not (output / "final.json").exists()


def test_baseline_recovery_requires_explicit_rank4_and_unchanged_runtime(resume, monkeypatch, tmp_path, save):
    runtime = "python/qwen_exo_booster/native_context_model.py"
    old_file = save("old/" + runtime, {"synthetic_runtime": "rank4"})
    new_file = save("new/" + runtime, {"synthetic_runtime": "rank4"})
    script = tmp_path / "new" / resume.SELF
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_bytes(Path(resume.__file__).read_bytes())
    old = save("old-manifest.json", {"files": {runtime: old_file["sha256"]}})
    new = save("new-manifest.json", {"files": {runtime: new_file["sha256"], resume.SELF: resume.sha(script)}})
    candidate = save("candidate-manifest.json", {"files": {runtime: old_file["sha256"]}})
    binding = save("binding.json", {"adapter": {}, "training_state": {}})
    capture = {"old_source_manifest": old, "source_directory": str(tmp_path / "old"),
               "checkpoint": {"cursor": 640, "complete_sha256": "a" * 64}}
    captured = save("capture.json", capture)
    failures = {"schema": "spark-routed-rank-baseline-recovery-v1", "operator_authorized": True,
                "recovered_rank": 4, "capture": captured, "source_manifest": candidate,
                "source_directory": str(tmp_path / "old"), "rank16_failure": {}, "rank8_failure": {}}
    plan = {"failures": save("failures.json", failures), "capture": captured, "binding_pair": binding,
            "checkpoint": capture["checkpoint"], "source_directory": str(tmp_path / "new")}
    plan["fallback_reason"] = "controller_failure"
    checked = []
    monkeypatch.setattr(resume, "validate_capacity_failure", lambda pin, capture, source, rank: checked.append(rank))
    monkeypatch.setattr(resume, "validate_rank8_rejection", lambda *args: checked.append(8) or "controller_failure")
    active = {"binding_pair": binding, "root": str(tmp_path)}
    _, checkpoint, _ = resume.validate_baseline(plan, capture, active, {}, new)
    assert checked == [16, 8] and checkpoint == capture["checkpoint"]
    failures["operator_authorized"] = False
    plan["failures"] = save("failures.json", failures)
    with pytest.raises(ValueError, match="Explicit unchanged-rank4"):
        resume.validate_baseline(plan, capture, active, {}, new)
    failures["operator_authorized"] = True
    plan["failures"] = save("failures.json", failures)
    changed = save("new/" + runtime, {"synthetic_runtime": "rank16"})
    new = save("new-manifest.json", {"files": {runtime: changed["sha256"], resume.SELF: resume.sha(script)}})
    with pytest.raises(ValueError, match="runtime bytes"):
        resume.validate_baseline(plan, capture, active, {}, new)
    new = save("new-manifest.json", {"files": {runtime: old_file["sha256"], resume.SELF: resume.sha(script)}})
    save("new/" + runtime, {"synthetic_runtime": "rank4"})
    save("direct-fix-resume-claims/" + "a" * 64 + ".json", {"already_claimed": True})
    with pytest.raises(ValueError, match="Original parent already claimed"):
        resume.validate_baseline(plan, capture, active, {}, new)


def test_rank_source_admission_does_not_reuse_allocator_allowlist(resume, tmp_path, save):
    files = {}
    for name in ("python/qwen_exo_booster/native_context_model.py",
                 "scripts/qwen_exo/prepare_expanded_pipeline_layers.py"):
        files[name] = save("old/" + name, {"fixture": name})["sha256"]
        save("new/" + name, {"fixture": name})
    old = save("old-manifest.json", {"files": files})
    after = dict(files)
    for name in (resume.MIGRATION, "python/qwen_exo_booster/native_routed_lora_geometry.py"):
        after[name] = save("new/" + name, {"fixture": name})["sha256"]
    script = tmp_path / "new" / resume.SELF
    script.write_bytes(Path(resume.__file__).read_bytes())
    after[resume.SELF] = resume.sha(script)
    capture = {"old_source_manifest": old, "source_directory": str(tmp_path / "old")}
    resume.validate_source(capture, save("new-manifest.json", {"files": after}), str(tmp_path / "new"))
    allocator = "python/qwen_exo_booster/native_training_allocator.py"
    after[allocator] = save("new/" + allocator, {"unapproved": True})["sha256"]
    with pytest.raises(ValueError, match="non-rank source"):
        resume.validate_source(capture, save("new-manifest.json", {"files": after}), str(tmp_path / "new"))


def test_prepare_cli_preserves_cursor_and_revokes_topology_recovery(resume, monkeypatch, tmp_path, save, capsys):
    checkpoint = {"directory": str(tmp_path / "migrated"), "complete_sha256": "a" * 64,
                  "optimizer_step": 8100, "cursor": 640}
    capture = {"checkpoint": dict(checkpoint, directory=str(tmp_path / "original"))}
    active = {"options": {"query_chunk_size": 128}, "binding_pair": {}, "authorize_oom_recovery": True,
              "target_step": 8200, "target_count": 740, "selection": {"data_sha256": "d" * 64}}
    monkeypatch.setattr(resume.predecessor, "capture_inputs", lambda pin: (capture, {}, active, {}, {}, {}))
    monkeypatch.setattr(resume, "validate_migration", lambda *args: ({"routed_rank": 16}, checkpoint, {}))
    monkeypatch.setattr(resume, "validate_plan", lambda *args: None)
    argv = ["prepare", "--output", str(tmp_path / "prepared"), "--source-directory", str(tmp_path / "source"),
            "--retain-latest-two"]
    for name in ("capture", "migration", "gates", "source-manifest"):
        pin = save(name + ".json", {})
        argv += ["--" + name, pin["path"], "--" + name + "-sha256", pin["sha256"]]
    assert resume.main(argv) == 0
    reported = json.loads(capsys.readouterr().out)
    assert reported["training_started"] is False and reported["requested_rank_achieved"] is True
    plan = resume.load(tmp_path / "prepared/plan.json")
    assert plan["checkpoint"] == checkpoint and plan["start_cursor"] == 640 and plan["epoch_action"] is None
    assert plan["selection"] == active["selection"] and "authorize_oom_recovery" not in plan
    assert plan["performance_flags"] == resume.FLAGS
    assert plan["retention"] == {"mode": "latest_only", "latest": 2}
    assert plan["retention_latest_two_authorized"] is True
    assert plan["ordered_helper_sha256"] == resume.sha(resume.expanded.ordered.__file__)
    assert plan["monitor_sha256"] == resume.sha(resume.expanded.evidence.__file__)
    assert plan["supervisor_sha256"] == resume.sha(resume.supervisor.__file__)


@pytest.mark.parametrize("corruption", [None, "global-input", "candidate-source", "baseline-source",
                                       "generator", "gate-source", "candidate-directory", "baseline-directory"])
def test_gate_retains_physical_source_and_owner_input_bindings(
        resume, monkeypatch, migration_fixture, save, corruption):
    f = migration_fixture
    source = save("source-pin.json", {"fixture": "candidate source"})
    f.capture["old_source_manifest"] = save("old-source-pin.json", {"fixture": "baseline source"})
    f.capture["source_directory"] = "baseline-source"
    captured = save("capture-pin.json", f.capture)
    old_binding = {"adapter": {"sha256": f.original["source"]["adapter_sha256"]},
                   "training_state": {"sha256": f.original["source"]["state_sha256"]}}
    f.active["binding_pair"] = save("original-binding.json", old_binding)
    checkpoint = dict(f.migration["distributed_checkpoint"], optimizer_step=8100, cursor=640)
    committed = {"directory": "separate-trial", "complete_sha256": "e" * 64}
    trial_manifest = copy.deepcopy(f.expanded)
    trial_manifest["progress"]["next_sample_index"] = 641
    rows = []
    for rank in range(4):
        inp = {"sample_index": 640, "example_index": 639, "sample_hash": "a" * 64,
               "tokens": 71, "supervised_tokens": 11, "input_sha256": "b" * 64,
               "labels_sha256": "c" * 64, "capacity_only": False, "synthetic_capacity_input": False,
               "forward_output": {"dtype": "torch.bfloat16", "shape": [1, 17 + rank, 8],
                                  "sha256": str(rank + 1) * 64}}
        if corruption == "global-input" and rank == 1:
            inp["input_sha256"] = "f" * 64
        runs = {}
        for side, parent, source_pin, binding in (
                ("baseline", f.capture["checkpoint"], f.capture["old_source_manifest"], old_binding),
                ("candidate", checkpoint, source, f.migration)):
            receipts = dict.fromkeys(("manifest", "checkpoint", "numerics", "events", "provenance"), "d" * 64)
            if side == "candidate":
                receipts.update(manifest=committed["complete_sha256"], checkpoint=trial_manifest["shards"][rank]["sha256"])
            runs[side] = {"source_sha256": source_pin["sha256"], "receipts": receipts,
                          "owned_parameters": len(f.expanded["rank_parameter_names"][rank]),
                          "native_launch": {"source_directory": side + "-source"},
                          "parent": {"adapter_sha256": binding["adapter"]["sha256"],
                                     "state_sha256": binding["training_state"]["sha256"],
                                     "resume_complete_sha256": parent["complete_sha256"]}}
            if corruption == side + "-source":
                runs[side]["source_sha256"] = "0" * 64
            if corruption == side + "-directory":
                runs[side]["native_launch"]["source_directory"] = "operations-release"
        proof = {"schema": "spark-routed-rank-owner-proof-v1", "passed": True,
                 "generator_sha256": resume.sha(resume.__file__), "rank": rank, "input": inp, "runs": runs,
                 "new_b_blocks": {str(block): {"active": 2, "nonzero": 1, "squared_norm": 0.25}
                                  for block in (1, 2, 3)}}
        if corruption == "generator":
            proof["generator_sha256"] = "0" * 64
        rows.append({"rank": rank, "receipt": save(f"proof-{rank}.json", proof)})
    gate = {"schema": resume.GATES_SCHEMA, "selected_rank": 16, "capture": captured,
            "migration": f.pin, "source_manifest": source, "source_directory": "candidate-source",
            "trials": [{"kind": "actual_next", "checkpoint": committed, "ranks": rows},
                       {"kind": "representative_large"}]}
    if corruption == "gate-source":
        gate["source_manifest"] = save("release-pin.json", {"fixture": "not physical source"})
    gate_pin = save("gate.json", gate)
    monkeypatch.setattr(resume, "checkpoint_files", lambda *args: trial_manifest)
    monkeypatch.setattr(resume.expanded, "validate_commit", lambda *args: None)
    def launch(pin, active, directory, *args):
        resume.require(pin["source_directory"] == directory, "Physical launch source/topology differs")
    monkeypatch.setattr(resume, "launch_arguments", launch)
    monkeypatch.setattr(resume, "validate_capacity", lambda *args: None)
    def validate():
        return resume.validate_gates(gate_pin, captured, f.pin, source, f.capture, f.active,
                                     f.migration, checkpoint, f.expanded)
    errors = {"global-input": "Owner input fingerprints differ", "candidate-source": "parent/source differs",
              "baseline-source": "parent/source differs", "generator": "Raw numerical owner proof missing",
              "gate-source": "source_manifest binding differs", "candidate-directory": "Physical launch source",
              "baseline-directory": "Physical launch source"}
    if corruption:
        with pytest.raises(ValueError, match=errors[corruption]):
            validate()
    else:
        assert validate() == gate


@pytest.fixture
def proof_source_fixture(tmp_path, save, resume):
    runtime = "python/qwen_exo_booster/native_context_model.py"
    names = (runtime, resume.SELF, "scripts/qwen_exo/run_spark_ordered_corpus.py",
             "scripts/qwen_exo/run_spark_expanded_continuation.py",
             "scripts/qwen_exo/supervise_spark_expanded_training.py")
    before, after = {}, {}
    for name in names:
        before[name] = save("physical/" + name, {"fixture": name})["sha256"]
        after[name] = save("release/" + name, {"fixture": name, **({"latest_two": True} if name != runtime else {})})["sha256"]
    monitor = "scripts/qwen_exo/monitor_spark_replay.py"
    after[monitor] = save("release/" + monitor, {"new_operations": True})["sha256"]
    physical = save("physical-manifest.json", {"files": before})
    release = save("release-manifest.json", {"files": after})
    return SimpleNamespace(runtime=runtime, before=before, after=after, release=release,
                           gate={"source_manifest": physical, "source_directory": str(tmp_path / "physical")},
                           directory=str(tmp_path / "release"))


def test_operations_only_release_keeps_original_physical_pin(resume, proof_source_fixture):
    f = proof_source_fixture
    assert resume.validate_proof_source(f.gate, f.release, f.directory) == f.gate["source_manifest"]
    assert f.release != f.gate["source_manifest"]


@pytest.mark.parametrize("corruption", ["model-change", "model-addition", "trainer-addition", "removed-model",
                                       "removed-helper", "physical-bytes", "release-bytes", "physical-pin", "release-pin"])
def test_operations_release_rejects_model_changes_and_wrong_inventory_pins(
        resume, proof_source_fixture, save, corruption):
    f = proof_source_fixture
    error = "outside operations"
    if corruption == "model-change":
        f.after[f.runtime] = save("release/" + f.runtime, {"changed_model": True})["sha256"]
    elif corruption == "model-addition":
        name = "python/qwen_exo_booster/new_kernel.py"
        f.after[name] = save("release/" + name, {"unapproved_model": True})["sha256"]
    elif corruption == "trainer-addition":
        name = "scripts/qwen_exo/run_mid_lora_experiment.py"
        f.after[name] = save("release/" + name, {"changed_training_entrypoint": True})["sha256"]
    elif corruption.startswith("removed-"):
        f.after.pop(f.runtime if corruption == "removed-model" else resume.SELF)
        error = "Physical proof source file removed"
    elif corruption.endswith("-bytes"):
        side = corruption.split("-")[0]
        save(side + "/" + f.runtime, {"unrecorded_change": True})
        error = "Frozen source changed"
    elif corruption == "physical-pin":
        f.gate["source_manifest"] = dict(f.gate["source_manifest"], sha256="0" * 64)
        error = ".*"
    f.release = save("release-manifest.json", {"files": f.after})
    if corruption == "release-pin":
        f.release["sha256"] = "0" * 64
        error = ".*"
    with pytest.raises(ValueError, match=error):
        resume.validate_proof_source(f.gate, f.release, f.directory)


def test_operations_release_cannot_relabel_same_physical_directory(resume, proof_source_fixture, save):
    f = proof_source_fixture
    copied_pin = save("relabeled-manifest.json", {"files": f.before})
    with pytest.raises(ValueError, match="separate from immutable physical proof"):
        resume.validate_proof_source(f.gate, copied_pin, f.gate["source_directory"])


@pytest.fixture
def plan_fixture(resume, monkeypatch, tmp_path, save):
    checkpoint = {"directory": str(tmp_path / "migrated"), "complete_sha256": "a" * 64,
                  "optimizer_step": 150, "cursor": 10}
    active = {"base_step": 140, "target_step": 200, "target_count": 60, "selection": {},
              "dataset_receipt": {}, "retention": {"latest": 10, "every": 100},
              "performance_flags": dict(resume.FLAGS), "options": {}, "root": str(tmp_path)}
    capture = {"checkpoint": checkpoint, "source_directory": str(tmp_path / "old")}
    physical_pin = save("proof-source.json", {"fixture": "physical-source"})
    gate = {"source_manifest": physical_pin, "source_directory": str(tmp_path / "physical")}
    release = save("release-source.json", {"files": {
        "scripts/qwen_exo/run_spark_ordered_corpus.py": resume.sha(resume.expanded.ordered.__file__),
        "scripts/qwen_exo/supervise_spark_expanded_training.py": resume.sha(resume.supervisor.__file__),
        "scripts/qwen_exo/monitor_spark_replay.py": resume.sha(resume.expanded.evidence.__file__)}})
    output = str(tmp_path / "new-run")
    migration = {"routed_rank": 16}
    plan = dict(active, schema=resume.SCHEMA, runner_sha256=resume.sha(resume.__file__),
                capture={}, source_manifest=release["path"], source_manifest_sha256=release["sha256"],
                source_directory=str(tmp_path / "release"), gates=save("gates.json", gate),
                migration={}, binding_pair={}, routed_rank=16, checkpoint=checkpoint, start_cursor=10,
                epoch_action=None, output=output, parent=output, supervisor_output=output,
                options={"output": output}, retention={"mode": "latest_only", "latest": 2},
                retention_latest_two_authorized=True,
                ordered_helper_sha256=resume.sha(resume.expanded.ordered.__file__),
                supervisor_sha256=resume.sha(resume.supervisor.__file__),
                monitor_sha256=resume.sha(resume.expanded.evidence.__file__))
    monkeypatch.setattr(resume.predecessor, "capture_inputs",
                        lambda pin: (capture, {"output": str(tmp_path / "history")}, active, {}, {}, {}))
    monkeypatch.setattr(resume, "validate_source", lambda *args: None)
    monkeypatch.setattr(resume, "validate_proof_source", lambda *args: physical_pin)
    monkeypatch.setattr(resume, "validate_migration", lambda *args: (migration, checkpoint, {}))
    def gates(pin, captured, migrated, source, *args):
        assert source == physical_pin and source != release
        return gate
    monkeypatch.setattr(resume, "validate_gates", gates)
    monkeypatch.setattr(resume.supervisor, "validate_release", lambda *args: None)
    monkeypatch.setattr(resume.supervisor, "check_markers", lambda *args: None)
    return SimpleNamespace(plan=plan, active=active)


def test_plan_admits_latest_two_with_distinct_physical_source(resume, plan_fixture):
    resume.validate_plan(plan_fixture.plan)
    assert plan_fixture.active["retention"] == {"latest": 10, "every": 100}


@pytest.mark.parametrize("policy", [{"latest": 2}, {"mode": "latest_only", "latest": 1},
                                     {"mode": "latest_only", "latest": 2, "every": 100},
                                     {"latest": 10, "every": 100}])
def test_plan_rejects_unauthorized_retention(resume, plan_fixture, policy):
    plan_fixture.plan["retention"] = policy
    with pytest.raises(ValueError, match="Authorized checkpoint retention changed"):
        resume.validate_plan(plan_fixture.plan)


@pytest.mark.parametrize("field", ["ordered_helper_sha256", "monitor_sha256", "supervisor_sha256"])
def test_plan_rejects_stale_release_helper_pins(resume, plan_fixture, field):
    plan_fixture.plan[field] = "0" * 64
    with pytest.raises(ValueError, match="Release helper/monitor changed"):
        resume.validate_plan(plan_fixture.plan)


def test_latest_two_cannot_relax_corrupt_latest_original_checkpoint(resume, plan_fixture, monkeypatch):
    module = SimpleNamespace(alive=lambda owner: False, require_stopped=lambda state: None)
    monkeypatch.setattr(resume.supervisor, "recovery_helper", lambda plan: module)
    def reconcile(*args):
        raise ValueError("latest full-state checkpoint corrupted")
    monkeypatch.setattr(resume.supervisor, "reconcile", reconcile)
    with pytest.raises(ValueError, match="latest full-state checkpoint corrupted"):
        resume.validate_plan(plan_fixture.plan, remote=True)


def test_prepare_requires_explicit_latest_two_authorization(resume):
    with pytest.raises(ValueError, match="Explicit latest-two"):
        resume.prepare(SimpleNamespace(mode="prepare", retain_latest_two=False))


def test_rank8_memory_failure_binds_physical_not_release_source(resume, monkeypatch, save):
    physical = save("physical.json", {"fixture": "immutable845"})
    gate = save("rank8-gate.json", {"schema": resume.GATES_SCHEMA, "selected_rank": 8,
                                  "capture": {}, "migration": {}, "source_manifest": physical,
                                  "rank16_memory_failure": {"fixture": "owned rank16 OOM"}})
    def capacity_failure(pin, captured, source):
        assert source == physical and pin == {"fixture": "owned rank16 OOM"}
        raise ValueError("physical rank16 capacity failure examined")
    monkeypatch.setattr(resume, "validate_capacity_failure", capacity_failure)
    with pytest.raises(ValueError, match="physical rank16 capacity failure examined"):
        resume.validate_gates(gate, {}, {}, physical, {}, {}, {"routed_rank": 8}, {}, {})


def test_capacity_failure_rejects_operations_release_source_pin(resume, save):
    physical = save("physical.json", {"fixture": "immutable845"})
    release = save("release.json", {"fixture": "new operations"})
    failure = save("failure.json", {"schema": resume.CAPACITY_FAILURE_SCHEMA, "attempted_rank": 16,
                                    "failure_kind": "cuda_oom", "full_context": True, "batch_size": 1,
                                    "world_size": 4, "capture": {}, "source_manifest": physical})
    with pytest.raises(ValueError, match="Capacity source binding differs"):
        resume.validate_capacity_failure(failure, {}, release)


@pytest.mark.parametrize("relative", ["scripts/qwen_exo/monitor_spark_replay.py",
                                      "scripts/qwen_exo/supervise_spark_expanded_training.py"])
def test_plan_helper_hash_cannot_override_frozen_release(resume, plan_fixture, save, relative):
    plan = plan_fixture.plan
    snapshot = resume.load(plan["source_manifest"])
    snapshot["files"][relative] = "0" * 64
    pin = save("release-source.json", snapshot)
    plan["source_manifest_sha256"] = pin["sha256"]
    with pytest.raises(ValueError, match="Release helper/monitor changed"):
        resume.validate_plan(plan)


@pytest.mark.parametrize("authorized", [True, False])
def test_rank4_retention_requires_explicit_choice(resume, plan_fixture, monkeypatch, authorized):
    plan = plan_fixture.plan
    plan["routed_rank"] = 4
    plan["retention_latest_two_authorized"] = authorized
    plan["retention"] = dict(resume.LATEST_TWO_RETENTION if authorized else plan_fixture.active["retention"])
    monkeypatch.setattr(resume, "validate_baseline", lambda *args: ({}, plan["checkpoint"], {}))
    resume.validate_plan(plan)
    plan["retention"] = dict(plan_fixture.active["retention"] if authorized else resume.LATEST_TWO_RETENTION)
    with pytest.raises(ValueError, match="Authorized checkpoint retention changed"):
        resume.validate_plan(plan)


@pytest.fixture
def rejection_fixture(resume, monkeypatch, tmp_path, save):
    source = save("physical.json", {"fixture": "physical-source"})
    launch = {"run_id": "isolated-rank8", "hosts": ["h0", "h1", "h2", "h3"],
              "container_names": ["c0", "c1", "c2", "c3"], "child_pids": [10, 11, 12, 13]}
    launch_pin = save("native-launch.json", launch)
    shutdown = {"schema": "spark-routed-rank-owned-shutdown-v1", "run_id": launch["run_id"],
                "launch": launch_pin, "stopped": True, "owners": [
                    {"rank": rank, "host": launch["hosts"][rank], "container_name": launch["container_names"][rank],
                     "child_pid": launch["child_pids"][rank], "container_stopped": True, "child_stopped": True}
                    for rank in range(4)], "evidence": [save("shutdown-observation.json", {"stopped": True})]}
    rejection = {"schema": "spark-routed-rank-acceptance-failure-v1", "attempted_rank": 8,
                 "failure_kind": "controller_failure", "capture": {}, "source_manifest": source,
                 "source_directory": str(tmp_path / "physical"), "migration": {}, "launch": launch_pin,
                 "capacity_tokens": 4096, "owned_shutdown": save("shutdown.json", shutdown),
                 "controller_result": save("controller.json", {"run_id": launch["run_id"],
                                                             "passed": False, "exit_codes": {"0": 1}})}
    monkeypatch.setattr(resume.predecessor, "source_files", lambda *args: {})
    monkeypatch.setattr(resume, "validate_migration", lambda *args: ({"routed_rank": 8}, {}, {}))
    monkeypatch.setattr(resume, "launch_arguments", lambda *args: (launch, {}))
    return SimpleNamespace(source=source, launch=launch, shutdown=shutdown, rejection=rejection)


def test_rank8_native_operational_failure_is_not_relabelled_oom(resume, rejection_fixture, save):
    f = rejection_fixture
    assert resume.validate_rank8_rejection(save("rejected.json", f.rejection), {}, f.source, {}, {}, {}) == "controller_failure"


@pytest.mark.parametrize("corruption", ["bare-reason", "passed", "wrong-source", "live-child", "wrong-container"])
def test_rank8_fallback_requires_native_failure_and_closed_owners(resume, rejection_fixture, save, corruption):
    f = rejection_fixture
    if corruption == "bare-reason":
        f.rejection["schema"] = "reason-only"
    elif corruption == "passed":
        f.rejection["controller_result"] = save("controller.json", {"run_id": f.launch["run_id"], "passed": True})
    elif corruption == "wrong-source":
        f.rejection["source_manifest"] = {}
    else:
        f.shutdown["owners"][0]["child_stopped" if corruption == "live-child" else "container_name"] = False
        f.rejection["owned_shutdown"] = save("shutdown.json", f.shutdown)
    with pytest.raises(ValueError):
        resume.validate_rank8_rejection(save("rejected.json", f.rejection), {}, f.source, {}, {}, {})


@pytest.mark.parametrize("corruption", [None, "early", "live-owner", "different-owner", "no-evidence"])
def test_rank8_timeout_requires_bounded_owner_and_confirmed_shutdown(resume, rejection_fixture, save, corruption):
    f = rejection_fixture
    owner = {"pid": 99, "start_ticks": 1234, "host": "coordinator", "boot_id": "boot"}
    job = {"schema": "spark-routed-rank-bounded-job-v1", "run_id": f.launch["run_id"],
           "owner": owner, "started_at": 1, "deadline": 10, "observed_at": 11, "timed_out": True}
    if corruption == "early":
        job["observed_at"] = 9
    f.rejection.update(failure_kind="timeout", bounded_job=save("bounded-job.json", job))
    f.shutdown.update(bounded_job=f.rejection["bounded_job"], owner=owner, owner_stopped=True, deadline=10, observed_at=12)
    if corruption == "live-owner":
        f.shutdown["owner_stopped"] = False
    elif corruption == "different-owner":
        f.shutdown["owner"] = dict(owner, start_ticks=9999)
    elif corruption == "no-evidence":
        f.shutdown["evidence"] = []
    f.rejection["owned_shutdown"] = save("shutdown.json", f.shutdown)
    pin = save("rejected.json", f.rejection)
    if corruption:
        with pytest.raises(ValueError):
            resume.validate_rank8_rejection(pin, {}, f.source, {}, {}, {})
    else:
        assert resume.validate_rank8_rejection(pin, {}, f.source, {}, {}, {}) == "timeout"


@pytest.mark.parametrize("corruption", [None, "passes", "wrong-error", "wrong-type", "wrong-generator",
                                       "wrong-source", "wrong-launch", "missing-raw", "gpu-prefix"])
def test_rank8_failed_owner_proof_requires_reproducible_raw_evidence(
        resume, rejection_fixture, monkeypatch, save, corruption):
    f = rejection_fixture
    baseline_source = save("baseline-source.json", {"fixture": "c990"})
    baseline_binding = {"adapter": {"sha256": "a" * 64}, "training_state": {"sha256": "b" * 64}}
    candidate_binding = {"routed_rank": 8, "adapter": {"sha256": "c" * 64},
                         "training_state": {"sha256": "d" * 64}}
    original = {"complete_sha256": "e" * 64}
    migrated = {"complete_sha256": "f" * 64}
    capture = {"checkpoint": original, "old_source_manifest": baseline_source, "source_directory": "baseline"}
    prefix = ["docker", "run", "--runtime=runc", "--network=none", "--read-only", "-e",
              "CUDA_VISIBLE_DEVICES=", "fixture-image", "python3"]
    if corruption == "gpu-prefix":
        prefix.insert(2, "--gpus=all")
    active = {"binding_pair": save("binding.json", baseline_binding),
              "cpu_prefix": save("cpu-prefix.json", prefix), "migration_timeout": 60}
    monkeypatch.setattr(resume.predecessor, "source_files", lambda *args: {resume.SELF: "1" * 64})
    monkeypatch.setattr(resume, "validate_migration", lambda *args: (candidate_binding, migrated, {}))
    raw = {}
    for side, source, binding, parent in (("baseline", baseline_source, baseline_binding, original),
                                         ("candidate", f.source, candidate_binding, migrated)):
        launch_pin = f.rejection["launch"] if side == "candidate" else save("baseline-launch.json", {})
        provenance = {"source_sha256": source["sha256"],
                      "parent": {"adapter_sha256": binding["adapter"]["sha256"],
                                 "state_sha256": binding["training_state"]["sha256"],
                                 "resume_complete_sha256": parent["complete_sha256"]},
                      "launch_evidence": {"launch_path": launch_pin["path"], "launch_sha256": launch_pin["sha256"]}}
        if side == "candidate" and corruption == "wrong-source":
            provenance["source_sha256"] = "0" * 64
        if side == "candidate" and corruption == "wrong-launch":
            provenance["launch_evidence"]["launch_sha256"] = "0" * 64
        raw[side] = {name: save(side + "-" + name + ".json", provenance if name == "provenance" else {})
                     for name in ("manifest", "checkpoint", "numerics", "events", "provenance")}
    if corruption == "missing-raw":
        raw["candidate"].pop("numerics")
    proof = {"schema": "spark-routed-rank-failed-owner-proof-v1", "rank": 0, "passed": False,
             "error": "initial.loss:mismatch", "error_type": "GateError",
             "generator_sha256": resume.sha(resume.__file__), "raw_receipts": raw}
    f.rejection.update(failure_kind="owner_proof_failure", capacity_tokens=None,
                       failed_owner_proof=save("failed-owner.json", proof))
    def replay(command, **kwargs):
        assert command[:len(prefix)] == prefix
        assert command[-3] == f.rejection["source_directory"] and command[-2] == "0"
        assert kwargs["timeout"] == 60 and kwargs["stderr"] == resume.subprocess.DEVNULL
        result = {"passed": corruption == "passes", "error": "different failure" if corruption == "wrong-error" else proof["error"],
                  "error_type": "ValueError" if corruption == "wrong-type" else "GateError",
                  "generator_sha256": "0" * 64 if corruption == "wrong-generator" else "1" * 64}
        return SimpleNamespace(returncode=0, stdout=json.dumps(result))
    monkeypatch.setattr(resume.subprocess, "run", replay)
    monkeypatch.setattr(resume, "owner_proof", lambda *args: pytest.fail("Host must not import Torch or run proof"))
    pin = save("rejection.json", f.rejection)
    if corruption:
        with pytest.raises(ValueError):
            resume.validate_rank8_rejection(pin, {}, f.source, capture, active, {})
    else:
        assert resume.validate_rank8_rejection(pin, {}, f.source, capture, active, {}) == "owner_proof_failure"


@pytest.mark.parametrize("latest_two", [False, True])
def test_prepare_baseline_retention_and_reason_are_explicit(
        resume, monkeypatch, tmp_path, save, capsys, latest_two):
    checkpoint = {"directory": str(tmp_path / "original"), "complete_sha256": "a" * 64,
                  "optimizer_step": 150, "cursor": 10}
    active = {"options": {}, "binding_pair": {}, "target_step": 200,
              "retention": {"latest": 10, "every": 100}}
    monkeypatch.setattr(resume.predecessor, "capture_inputs",
                        lambda pin: ({"checkpoint": checkpoint}, {}, active, {}, {}, {}))
    monkeypatch.setattr(resume, "validate_plan", lambda *args: None)
    rejection = save("rank8-failure.json", {"failure_kind": "controller_failure"})
    argv = ["prepare-baseline", "--output", str(tmp_path / "prepared"), "--source-directory", str(tmp_path / "source")]
    for name in ("capture", "source-manifest", "failures"):
        pin = save(name + ".json", {"rank8_failure": rejection} if name == "failures" else {})
        argv += ["--" + name, pin["path"], "--" + name + "-sha256", pin["sha256"]]
    if latest_two:
        argv.append("--retain-latest-two")
    assert resume.main(argv) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["routed_rank"] == 4 and report["requested_rank_achieved"] is False
    assert report["fallback_reason"] == "controller_failure"
    plan = resume.load(tmp_path / "prepared/plan.json")
    assert plan["checkpoint"] == checkpoint and plan["binding_pair"] == active["binding_pair"]
    assert plan["retention_latest_two_authorized"] is latest_two
    assert plan["retention"] == (resume.LATEST_TWO_RETENTION if latest_two else active["retention"])
    assert plan["fallback_reason"] == "controller_failure"


def test_owner_proof_cli_persists_truthful_failure_and_raw_pins(resume, monkeypatch, tmp_path, save, capsys):
    class GateError(ValueError):
        pass
    def fail(*args):
        raise GateError("initial.loss:value")
    monkeypatch.setattr(resume, "owner_proof", fail)
    destination = tmp_path / "failed-proof.json"
    argv = ["owner-proof", "--rank", "2", "--output", str(destination)]
    expected = {}
    for side, label in (("a", "baseline"), ("b", "candidate")):
        expected[label] = {}
        for name in ("numerics", "checkpoint", "manifest", "events", "provenance"):
            pin = save(side + "-" + name + ".json", {"fixture": name})
            expected[label][name] = pin
            argv += ["--" + side + "-" + name, pin["path"]]
    assert resume.main(argv) == 1
    status = json.loads(capsys.readouterr().out)
    assert status["passed"] is False and status["receipt"] == resume.expanded.pin(destination)
    proof = resume.load(destination)
    assert proof == {"schema": "spark-routed-rank-failed-owner-proof-v1", "passed": False,
                     "generator_sha256": resume.sha(resume.__file__), "rank": 2, "error_type": "GateError",
                     "error": "initial.loss:value", "raw_receipts": expected}
