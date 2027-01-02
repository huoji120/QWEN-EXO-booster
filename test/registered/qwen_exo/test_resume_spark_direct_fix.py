"""Content-blind lifecycle tests; physical artifacts below are synthetic metadata."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def resume(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("paused_direct_resume", directory / "resume_spark_direct_fix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fixture(resume, monkeypatch, tmp_path):
    def save(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
        return resume.expanded.pin(path)

    def source(directory, candidate):
        names = {"python/qwen_exo_booster/native_pipeline_training.py": "new" if candidate else "old",
                 "scripts/qwen_exo/run_native_pipeline.py": "cli-new" if candidate else "cli-old"}
        if candidate:
            names["python/qwen_exo_booster/native_training_allocator.py"] = "allocator"
        files = {}
        for name, value in names.items():
            files[name] = save(directory + "/" + name, value)["sha256"]
        # These copies stand for the immutable operations release, not execution.
        for name, path in ((resume.SELF, resume.__file__),
                           ("scripts/qwen_exo/supervise_spark_expanded_training.py", resume.supervisor.__file__)):
            destination = tmp_path / directory / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(Path(path).read_bytes())
            files[name] = resume.sha(destination)
        return save(directory + "-manifest.json", {"files": files})

    old_manifest = source("old-source", False)
    new_manifest = source("new-source", True)
    adapter = save("adapter.json", {"synthetic": "adapter"})
    optimizer = save("optimizer.json", {"synthetic": "optimizer"})
    binding = save("binding.json", {"adapter": adapter, "training_state": optimizer})
    selection = {"target_count": 2637}
    for key in ("data", "precomputed_think", "sample_order"):
        pin = save(key + ".json", {"synthetic_metadata": key})
        selection[key], selection[key + "_sha256"] = pin["path"], pin["sha256"]
    shards = []
    for rank in range(4):
        pin = save("checkpoint/owner-" + str(rank) + ".json", {"rank": rank})
        shards.append({"file": Path(pin["path"]).name, "sha256": pin["sha256"]})
    manifest = {"world_size": 4, "progress": {"optimizer_step": 7842, "next_sample_index": 382},
                "shards": shards, "source": {"adapter_sha256": adapter["sha256"], "state_sha256": optimizer["sha256"]},
                "training": {"context_query_chunk_size": 128, "prepared_sha256": selection["data_sha256"],
                             "precomputed_think_sha256": selection["precomputed_think_sha256"],
                             "sample_order_sha256": selection["sample_order_sha256"]},
                "adapter_metadata": {"config": {"last_layer": 47}}}
    complete = save("checkpoint/COMPLETE.json", manifest)
    checkpoint = {"directory": str(tmp_path / "checkpoint"), "complete_sha256": complete["sha256"],
                  "optimizer_step": 7842, "cursor": 382}
    parent = {"output": str(tmp_path / "old-output"), "base_step": 7460, "target_step": 10097}
    parent_pin = save("old-output/plan.json", parent)
    active = dict(parent, output=str(tmp_path / "old-output/active"), supervisor_output=parent["output"],
                  name="fix", root=str(tmp_path), target_count=2637, binding_pair=binding,
                  dataset_receipt=save("dataset-receipt.json", {"selection": selection}), selection=selection,
                  source_directory=str(tmp_path / "old-source"), options={"hosts": ["r0", "r1", "r2", "r3"],
                  "query_chunk_size": 128, "learning_rate": 1.5e-5}, retention={"latest": 10, "every": 100})
    active_pin = save("old-output/active/plan.json", active)
    phase_pin = save("old-output/active/phase.json", {"status": "failed", "plan_sha256": active_pin["sha256"]})
    for directory in ("old-output", "old-output/active"):
        (tmp_path / directory / "STOP").touch()
    capture = {"schema": resume.CAPTURE_SCHEMA, "parent_output": parent["output"], "active_output": active["output"],
               "parent_plan_sha256": parent_pin["sha256"], "active_plan_sha256": active_pin["sha256"],
               "terminal_phase": phase_pin, "checkpoint": checkpoint, "target_step": 10097,
               "source_directory": active["source_directory"], "old_source_manifest": old_manifest}
    capture_pin = save("capture.json", capture)
    common = {"expected_parameters": 98800, "parent": dict(manifest["source"], resume_complete_sha256=complete["sha256"]),
              "input": {"sample_index": 382, "capacity_only": False, "synthetic_capacity_input": False},
              "allowed_flags": ["training_allocator_reclaim_mib"]}
    arms = {}
    for side, directory, snapshot in (("a", "old-source", old_manifest), ("b", "new-source", new_manifest)):
        launch = save(side + "/launch.json", {"synthetic_launch": side, "source_directory": str(tmp_path / directory),
            "trainer_arguments": ["--training-allocator-reclaim-mib", "8192" if side == "b" else "0"]})
        input_pins = {"--initial-adapter": adapter, "--resume-directory": complete}
        input_pins.update({"--" + key.replace("_", "-"): {"path": selection[key],
                          "sha256": selection[key + "_sha256"]}
                           for key in ("data", "precomputed_think", "sample_order")})
        provenance = save(side + "/provenance.json", {"launch_evidence": {"launch_path": launch["path"],
            "launch_sha256": launch["sha256"], "files": {option: {"path": pin["path"],
            "before_sha256": pin["sha256"], "after_sha256": pin["sha256"]}
            for option, pin in input_pins.items()}}})
        common[side] = {"source_sha256": snapshot["sha256"], "launch": {"launch_sha256": launch["sha256"]}}
        owners = []
        for rank in range(4):
            files = {key: save(side + "/rank-" + str(rank) + "/" + key + ".json", {"rank": rank, "kind": key})["path"]
                     for key in ("manifest", "checkpoint", "numerics", "events")}
            files["provenance"] = provenance["path"]
            owners.append({"rank": rank, "files": files})
        arms[side] = {"source_directory": str(tmp_path / directory), "source_manifest": snapshot,
                      "performance_flags": {} if side == "a" else {"training_allocator_reclaim_mib": 8192}, "owners": owners}
    reports = [{"rank": rank, "schema": "spark-exact-training-owner-v1", "passed": True, "world_size": 4,
                "owned_parameters": 24700, "common": common,
                "runs": {side: {"receipts": {key: resume.sha(path) for key, path in arms[side]["owners"][rank]["files"].items()}}
                         for side in ("a", "b")}} for rank in range(4)]
    report = save("comparison.json", {"schema": "spark-exact-training-four-rank-v1", "passed": True,
                                      "common": common, "owners": reports})
    admission = {"schema": resume.ADMISSION_SCHEMA, "capture": capture_pin, "operator_authorized": True,
                 "selected": "candidate", "baseline": arms["a"], "candidate": arms["b"], "comparison": report,
                 "performance_observations": [save("performance.json", {"synthetic": "allocator-observation"})]}
    admission_pin = save("admission.json", admission)
    monkeypatch.setattr(resume.ordered, "validate_receipt", lambda receipt, root: receipt["selection"])
    monkeypatch.setattr(resume.supervisor, "validate_release", lambda *args: None)
    return SimpleNamespace(save=save, capture=capture, capture_pin=capture_pin, active=active, checkpoint=checkpoint,
                           admission=admission, admission_pin=admission_pin, source=new_manifest, root=tmp_path)


def prepare_argv(f):
    return ["prepare", "--output", str(f.root / "resume"), "--capture", f.capture_pin["path"],
            "--capture-sha256", f.capture_pin["sha256"], "--source-directory", str(f.root / "new-source"),
            "--source-manifest", f.source["path"], "--source-manifest-sha256", f.source["sha256"],
            "--admission", f.admission_pin["path"], "--admission-sha256", f.admission_pin["sha256"],
            "--authorize-oom-recovery"]


def refresh_physical_receipts(resume, f):
    report = resume.expanded.resolve_pin(f.admission["comparison"])
    for side, name in (("a", "baseline"), ("b", "candidate")):
        arm = f.admission[name]
        launch = resume.expanded.pin(f.root / side / "launch.json")
        provenance = resume.load(f.root / side / "provenance.json")
        provenance["launch_evidence"]["launch_sha256"] = launch["sha256"]
        f.save(side + "/provenance.json", provenance)
        report["common"][side]["source_sha256"] = arm["source_manifest"]["sha256"]
        report["common"][side]["launch"]["launch_sha256"] = launch["sha256"]
        for owner in report["owners"]:
            owner["common"] = report["common"]
            owner["runs"][side]["receipts"] = {
                key: resume.sha(path) for key, path in arm["owners"][owner["rank"]]["files"].items()}
    f.admission["comparison"] = f.save("comparison.json", report)
    f.admission_pin = f.save("admission.json", f.admission)


def configure_prefetch(resume, f):
    """Same runtime bytes, captured allocator setting, one boolean difference."""
    old = resume.expanded.resolve_pin(f.capture["old_source_manifest"])
    for name in old["files"]:
        (f.root / "new-source" / name).write_bytes((f.root / "old-source" / name).read_bytes())
    f.source = f.save("new-source-manifest.json", old)
    f.active["performance_flags"] = {"training_allocator_reclaim_mib": 8192}
    active_pin = f.save("old-output/active/plan.json", f.active)
    f.capture["active_plan_sha256"] = active_pin["sha256"]
    f.capture["terminal_phase"] = f.save("old-output/active/phase.json", {
        "status": "failed", "plan_sha256": active_pin["sha256"]})
    f.capture_pin = f.save("capture.json", f.capture)
    f.admission["capture"] = f.capture_pin
    for side, name in (("a", "baseline"), ("b", "candidate")):
        arm = f.admission[name]
        arm["source_directory"] = str(f.root / "new-source")
        arm["source_manifest"] = f.source
        arm["performance_flags"] = dict(f.active["performance_flags"])
        argv = ["--training-allocator-reclaim-mib", "8192"]
        if side == "b":
            arm["performance_flags"]["training_expert_stream"] = True
            argv.append("--training-expert-stream")
        f.save(side + "/launch.json", {"synthetic_launch": side, "trainer_arguments": argv,
                                    "source_directory": arm["source_directory"]})
    report = resume.expanded.resolve_pin(f.admission["comparison"])
    report["common"]["allowed_flags"] = ["training_expert_stream"]
    f.admission["comparison"] = f.save("comparison.json", report)
    refresh_physical_receipts(resume, f)


def configure_failure(resume, f, *, reason="numerical", completed=True):
    configure_prefetch(resume, f)
    baseline = f.admission["baseline"]
    result = {"schema": "spark-prefetch-baseline-result-v1", "capture": f.capture_pin,
              "source_manifest": baseline["source_manifest"], "performance_flags": baseline["performance_flags"],
              "launch": resume.expanded.pin(f.root / "a/launch.json"), "completed": completed,
              "owners": [{"rank": owner["rank"], "receipts": {key: resume.sha(path)
                          for key, path in owner["files"].items()}} for owner in baseline["owners"]]}
    failure = {"schema": "spark-prefetch-rejected-trial-v1", "status": "failed" if reason == "execution" else "rejected",
               "reason": reason, "capture": f.capture_pin, "baseline_source_manifest": baseline["source_manifest"],
               "baseline_performance_flags": baseline["performance_flags"], "baseline_launch": result["launch"],
               "baseline_result": f.save("baseline-result.json", result),
               "evidence": [f.save("rejection.json", {"passed": False, "reason": reason})]}
    f.admission = {"schema": resume.BASELINE_RECOVERY_SCHEMA, "capture": f.capture_pin,
                   "selected": "baseline", "operator_authorized": True, "baseline": baseline,
                   "failure": f.save("failure-receipt.json", failure)}
    f.admission_pin = f.save("admission.json", f.admission)


def test_prepare_cli_freezes_same_cursor_without_launch(resume, fixture, capsys):
    f = fixture
    assert resume.main(prepare_argv(f)) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["prepared"] and not output["training_started"]
    assert output["cursor"] == 382 and output["target_step"] == 10097
    plan = resume.load(f.root / "resume/plan.json")
    assert plan["epoch_action"] is None and plan["options"]["learning_rate"] == 1.5e-5
    assert plan["options"]["query_chunk_size"] == 128
    assert plan["performance_flags"] == {"training_allocator_reclaim_mib": 8192}
    assert (f.root / "old-output/STOP").exists() and (f.root / "old-output/active/STOP").exists()


@pytest.mark.parametrize("corruption", ["cursor", "stop", "shard", "terminal", "source"])
def test_capture_and_source_fail_closed(resume, fixture, corruption):
    f = fixture
    if corruption == "cursor":
        f.capture["checkpoint"]["cursor"] += 1
        f.capture_pin = f.save("capture.json", f.capture)
    elif corruption == "stop":
        (f.root / "old-output/STOP").unlink()
    elif corruption == "shard":
        f.save("checkpoint/owner-3.json", {"rank": "changed"})
    elif corruption == "terminal":
        f.capture["terminal_phase"] = f.save("old-output/active/phase.json", {"status": "running", "plan_sha256": f.capture["active_plan_sha256"]})
        f.capture_pin = f.save("capture.json", f.capture)
    else:
        f.save("old-source/python/qwen_exo_booster/native_pipeline_training.py", "changed")
    with pytest.raises(ValueError):
        resume.main(prepare_argv(f))
    assert not (f.root / "resume").exists()


@pytest.mark.parametrize("corruption", ["physical", "missing-owner", "flag", "unapproved-source", "no-pass"])
def test_admission_requires_physical_exact_receipts(resume, fixture, corruption):
    f = fixture
    if corruption == "physical":
        f.save("b/rank-2/numerics.json", {"changed": True})
    elif corruption == "missing-owner":
        f.admission["candidate"]["owners"].pop()
    elif corruption == "flag":
        f.admission["candidate"]["performance_flags"]["learning_rate"] = 0.1
    elif corruption == "unapproved-source":
        snapshot = resume.expanded.resolve_pin(f.source)
        snapshot["files"]["python/unapproved.py"] = f.save("new-source/python/unapproved.py", "bad")["sha256"]
        f.source = f.save("new-source-manifest.json", snapshot)
        f.admission["candidate"]["source_manifest"] = f.source
    else:
        report = resume.expanded.resolve_pin(f.admission["comparison"])
        report["passed"] = False
        f.admission["comparison"] = f.save("comparison.json", report)
    f.admission_pin = f.save("admission.json", f.admission)
    with pytest.raises(ValueError):
        resume.main(prepare_argv(f))


def setup_authorize(resume, f, monkeypatch):
    resume.main(prepare_argv(f))
    plan_pin = resume.expanded.pin(f.root / "resume/plan.json")
    module = SimpleNamespace(identity=lambda pid: {"pid": pid}, alive=lambda identity: False,
                             require_stopped=lambda state: [], atomic=lambda path, value: f.save(str(path), value))
    module.remote_json = lambda host, code, *paths: {str(path): resume.sha(path) for path in paths}
    monkeypatch.setattr(resume.supervisor, "recovery_helper", lambda plan: module)
    monkeypatch.setattr(resume.supervisor, "cpu_prefix", lambda plan: [])
    monkeypatch.setattr(resume.supervisor, "reconcile", lambda *args: (f.checkpoint, True, {}))
    monkeypatch.setattr(resume.signal, "signal", lambda *args: None)
    return ["authorize", "--output", str(f.root / "resume"), "--plan-sha256", plan_pin["sha256"]]


def test_authorize_cli_reuses_controller_and_claims_once(resume, fixture, monkeypatch, capsys):
    f = fixture
    argv = setup_authorize(resume, f, monkeypatch)
    calls = []
    def execute(module, plan, receipt, owner):
        calls.append(plan)
        return {}, {"checkpoint": {"optimizer_step": 10097, "cursor": 2637}}
    monkeypatch.setattr(resume.supervisor, "execute_phase", execute)
    assert resume.main(argv) == 0
    rows = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert rows[-2]["authorized"] and rows[-1]["state"] == "verified_completed"
    assert calls[0]["start_cursor"] == 382 and calls[0]["epoch_action"] is None
    with pytest.raises(FileExistsError):
        resume.main(argv)
    assert len(calls) == 1
    assert (f.root / "old-output/STOP").is_file()


def test_stop_is_reconciled_but_never_oom_retried(resume, fixture, monkeypatch):
    f = fixture
    argv = setup_authorize(resume, f, monkeypatch)
    def execute(*args):
        (f.root / "resume/STOP").touch()
        return {"oom_evidence": [{"cuda_oom": True}]}, None
    monkeypatch.setattr(resume.supervisor, "execute_phase", execute)
    monkeypatch.setattr(resume.supervisor, "migrate", lambda *args: pytest.fail("STOP cannot migrate"))
    with pytest.raises(ValueError, match="stop marker"):
        resume.main(argv)
    assert resume.load(f.root / "resume/stopped-checkpoint.json") == f.checkpoint


@pytest.mark.parametrize("prefetch", [False, True])
def test_oom_migration_keeps_allocator_flag_and_same_data(resume, fixture, monkeypatch, prefetch):
    f = fixture
    if prefetch:
        configure_prefetch(resume, f)
    argv = setup_authorize(resume, f, monkeypatch)
    calls = []
    def execute(module, plan, receipt, owner):
        calls.append(plan)
        if len(calls) == 1:
            return {"oom_evidence": [{"cuda_oom": True}]}, None
        return {}, {"checkpoint": {"optimizer_step": 10097, "cursor": 2637}}
    monkeypatch.setattr(resume.supervisor, "execute_phase", execute)
    monkeypatch.setattr(resume.supervisor, "migrate", lambda *args: (f.checkpoint, {}, {}))
    resume.main(argv)
    assert [plan["options"]["query_chunk_size"] for plan in calls] == [128, 64]
    assert all(plan["epoch_action"] is None and plan["start_cursor"] == 382 for plan in calls)
    expected = ["--training-allocator-reclaim-mib", "8192"]
    if prefetch:
        expected.append("--training-expert-stream")
    assert all(resume.supervisor.performance_flags(plan) == expected for plan in calls)


@pytest.mark.parametrize("flags", [{"batch": 2}, {"training_allocator_reclaim_mib": -1},
                                   {"long_recompute_above": -1}, {"long_recompute_above": True},
                                   {"long_recompute_above": 262144},
                                   {"training_allocator_reclaim_mib": True}, [],
                                   *({"training_expert_stream": value} for value in (0, 1, "true", "false", None, [], {}))])
def test_performance_flags_strict_allowlist(resume, flags):
    with pytest.raises(ValueError):
        resume.supervisor.performance_flags({"performance_flags": flags})


def test_newest_checkpoint_mismatch_blocks_launch(resume, fixture, monkeypatch):
    f = fixture
    argv = setup_authorize(resume, f, monkeypatch)
    newer = dict(f.checkpoint, optimizer_step=7843, cursor=383)
    monkeypatch.setattr(resume.supervisor, "reconcile", lambda *args: (newer, True, {}))
    monkeypatch.setattr(resume.supervisor, "execute_phase", lambda *args: pytest.fail("stale capture launched"))
    with pytest.raises(ValueError, match="Newest committed"):
        resume.main(argv)
    assert not (f.root / "direct-fix-resume-claims").exists()


def test_distinct_output_cannot_claim_same_complete(resume, fixture, monkeypatch):
    f = fixture
    argv = setup_authorize(resume, f, monkeypatch)
    calls = []
    def execute(*args):
        calls.append(args[1])
        return {}, {"checkpoint": {"optimizer_step": 10097, "cursor": 2637}}
    monkeypatch.setattr(resume.supervisor, "execute_phase", execute)
    resume.main(argv)
    alternative = prepare_argv(f)
    alternative[alternative.index("--output") + 1] = str(f.root / "alternative")
    resume.main(alternative)
    with pytest.raises(FileExistsError):
        resume.main(["authorize", "--output", str(f.root / "alternative"), "--plan-sha256",
                     resume.sha(f.root / "alternative/plan.json")])
    assert len(calls) == 1


def test_identical_candidate_bytes_allow_disabled_control(resume, fixture):
    f = fixture
    f.admission["baseline"]["source_directory"] = f.admission["candidate"]["source_directory"]
    f.admission["baseline"]["source_manifest"] = f.admission["candidate"]["source_manifest"]
    launch = resume.load(f.root / "a/launch.json")
    launch["source_directory"] = f.admission["baseline"]["source_directory"]
    f.save("a/launch.json", launch)
    refresh_physical_receipts(resume, f)
    assert resume.main(prepare_argv(f)) == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_expert_stream_strict_boolean_forwarding(resume, enabled):
    assert resume.supervisor.performance_flags({"performance_flags": {
        "training_allocator_reclaim_mib": 8192, "training_expert_stream": enabled}}) == (
            ["--training-allocator-reclaim-mib", "8192"] + (["--training-expert-stream"] if enabled else []))


@pytest.mark.parametrize("selected", ["baseline", "candidate"])
def test_prefetch_admission_preserves_selected_flags(resume, fixture, selected):
    f = fixture
    configure_prefetch(resume, f)
    f.admission["selected"] = selected
    f.admission_pin = f.save("admission.json", f.admission)
    assert resume.main(prepare_argv(f)) == 0
    assert resume.load(f.root / "resume/plan.json")["performance_flags"] == f.admission[selected]["performance_flags"]


@pytest.mark.parametrize("argv", [
    ["--training-allocator-reclaim-mib", "8192"],
    ["--training-allocator-reclaim-mib", "8192", "--training-expert-stream", "--training-expert-stream"],
    ["--training-allocator-reclaim-mib", "0", "--training-expert-stream"],
    ["--training-allocator-reclaim-mib", "8192", "--training-allocator-reclaim-mib", "8192", "--training-expert-stream"],
    ["--training-allocator-reclaim-mib=8192", "--training-expert-stream"],
    ["--training-allocator-reclaim-mib", "8192", "--training-expert-stream=true"],
])
def test_prefetch_physical_flag_mismatch_rejected(resume, fixture, argv):
    f = fixture
    configure_prefetch(resume, f)
    f.save("b/launch.json", {"trainer_arguments": argv, "source_directory": f.admission["candidate"]["source_directory"]})
    refresh_physical_receipts(resume, f)
    with pytest.raises(ValueError, match="performance flag|threshold differs|expert stream differs"):
        resume.main(prepare_argv(f))


def test_prefetch_baseline_cannot_reset_captured_reclaim(resume, fixture):
    f = fixture
    configure_prefetch(resume, f)
    f.admission["baseline"]["performance_flags"] = {}
    f.admission_pin = f.save("admission.json", f.admission)
    with pytest.raises(ValueError, match="Captured baseline flags"):
        resume.main(prepare_argv(f))


def test_prefetch_comparator_cannot_approve_unused_flag(resume, fixture):
    f = fixture
    configure_prefetch(resume, f)
    report = resume.expanded.resolve_pin(f.admission["comparison"])
    report["common"]["allowed_flags"].append("learning_rate")
    f.admission["comparison"] = f.save("comparison.json", report)
    refresh_physical_receipts(resume, f)
    with pytest.raises(ValueError, match="Unapproved arithmetic experiment"):
        resume.main(prepare_argv(f))


@pytest.mark.parametrize("reason,completed", [("numerical", True), ("performance", True), ("execution", False)])
def test_rejected_trial_restores_unchanged_baseline(resume, fixture, reason, completed):
    f = fixture
    configure_failure(resume, f, reason=reason, completed=completed)
    assert resume.main(prepare_argv(f)) == 0
    plan = resume.load(f.root / "resume/plan.json")
    assert plan["performance_flags"] == {"training_allocator_reclaim_mib": 8192}
    assert plan["start_cursor"] == 382 and plan["epoch_action"] is None
    assert (f.root / "old-output/STOP").is_file()


@pytest.mark.parametrize("corruption", ["candidate", "candidate-arm", "flags", "runtime", "capture", "result", "launch", "artifact", "evidence"])
def test_rejected_trial_failure_path_fail_closed(resume, fixture, corruption):
    f = fixture
    configure_failure(resume, f)
    failure = resume.expanded.resolve_pin(f.admission["failure"])
    if corruption == "candidate":
        f.admission["selected"] = "candidate"
    elif corruption == "candidate-arm":
        f.admission["candidate"] = f.admission["baseline"]
    elif corruption == "flags":
        f.admission["baseline"]["performance_flags"]["training_expert_stream"] = True
    elif corruption == "runtime":
        snapshot = resume.expanded.resolve_pin(f.source)
        name = "python/qwen_exo_booster/native_pipeline_training.py"
        snapshot["files"][name] = f.save("new-source/" + name, "runtime change")["sha256"]
        f.source = f.save("new-source-manifest.json", snapshot)
        f.admission["baseline"]["source_manifest"] = f.source
    elif corruption == "capture":
        failure["capture"] = f.save("other-capture.json", {})
    elif corruption == "result":
        result = resume.expanded.resolve_pin(failure["baseline_result"])
        result["performance_flags"] = {}
        failure["baseline_result"] = f.save("baseline-result.json", result)
    elif corruption == "launch":
        failure["baseline_launch"] = f.save("other-launch.json", {})
    elif corruption == "artifact":
        f.save("a/rank-0/numerics.json", {"changed": True})
    else:
        failure["evidence"] = []
    f.admission["failure"] = f.save("failure-receipt.json", failure)
    f.admission_pin = f.save("admission.json", f.admission)
    with pytest.raises(ValueError):
        resume.main(prepare_argv(f))
    assert not (f.root / "resume").exists()


def test_rejected_trial_allows_only_operations_release_differences(resume, fixture):
    f = fixture
    configure_failure(resume, f)
    release = dict(resume.expanded.resolve_pin(f.source)["files"])
    release["scripts/qwen_exo/supervise_spark_expanded_training.py"] = "a" * 64
    assert resume.validate_admission(f.admission_pin, f.capture_pin, f.capture, f.active, release) == {
        "training_allocator_reclaim_mib": 8192}
    release["python/qwen_exo_booster/native_pipeline_training.py"] = "b" * 64
    with pytest.raises(ValueError, match="Recovery release runtime changed"):
        resume.validate_admission(f.admission_pin, f.capture_pin, f.capture, f.active, release)


def test_prefetch_physical_source_mismatch_rejected(resume, fixture):
    f = fixture
    configure_prefetch(resume, f)
    launch = resume.load(f.root / "b/launch.json")
    launch["source_directory"] = str(f.root / "other-source")
    f.save("b/launch.json", launch)
    refresh_physical_receipts(resume, f)
    with pytest.raises(ValueError, match="Physical source directory differs"):
        resume.main(prepare_argv(f))


def test_rejected_trial_without_physical_launch_cannot_resume(resume, fixture):
    f = fixture
    configure_failure(resume, f, reason="execution", completed=False)
    failure = resume.expanded.resolve_pin(f.admission["failure"])
    failure["baseline_launch"] = None
    f.admission["failure"] = f.save("failure-receipt.json", failure)
    f.admission_pin = f.save("admission.json", f.admission)
    with pytest.raises(ValueError, match="Physical baseline launch missing"):
        resume.main(prepare_argv(f))


def test_numerical_rejection_requires_completed_baseline(resume, fixture):
    f = fixture
    configure_failure(resume, f, reason="numerical", completed=False)
    with pytest.raises(ValueError, match="Physical baseline result differs"):
        resume.main(prepare_argv(f))
