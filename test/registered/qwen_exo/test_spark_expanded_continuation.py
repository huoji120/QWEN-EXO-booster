"""Finite three-phase state-machine tests; synthetic metadata and fake host I/O only."""
import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Spark controllers use POSIX ownership")


@pytest.fixture
def driver(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("expanded_controller_test", directory / "run_spark_expanded_continuation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def basic_plan(root):
    return {"root": str(root), "output": str(root / "controller"), "source_directory": str(root / "source"),
            "operations_directory": str(root / "operations"),
            "parent_plan_sha256": "b" * 64, "run_ids": ["remaining", "replay", "fix"],
            "options": {"hosts": ["h0", "h1", "h2", "h3"]},
            "original_selection": {"target_count": 89, "data_sha256": "a" * 64,
                "precomputed_think_sha256": "c" * 64, "sample_order_sha256": "d" * 64},
            "corpus_selection": {"target_count": 2637, "data_sha256": "e" * 64,
                "precomputed_think_sha256": "f" * 64, "sample_order_sha256": "0" * 64},
            "retention": {"latest": 10, "every": 100}}


def manifest(step=7459, cursor=88):
    names = [f"layer{16 + i * 4}.B" for i in range(4)]
    return {"schema": "native-pipeline-lora-complete-v1", "world_size": 4,
            "source": {"adapter_sha256": "1" * 64, "state_sha256": "2" * 64},
            "training": {"prepared_sha256": "a" * 64, "precomputed_think_sha256": "c" * 64,
                "sample_order_sha256": "d" * 64, "precomputed_think_source_sha256": "a" * 64,
                "precomputed_think_manifest_sha256": None, "config": {"first_layer": 16, "last_layer": 47},
                "learning_rate": 0.0001},
            "global_parameter_names": names, "rank_parameter_names": [[name] for name in names],
            "global_optimizer_groups": [], "adapter_metadata": {"last_layer": 47},
            "progress": {"optimizer_step": step, "optimizer_session_step": step - 3000,
                "next_sample_index": cursor, "accepted_example_indices": list(range(cursor)),
                "dataset_epoch": {"index": 0, "prepared_sha256": "a" * 64, "lineage": []}},
            "shards": [{"rank": i, "file": f"rank-{i:05d}.pt", "sha256": str(i + 3) * 64, "bytes": 100}
                       for i in range(4)]}


def parent_fixture(driver, root, step=7459, cursor=88):
    path = save(root / "migration" / f"step-{step:06d}" / "COMPLETE.json", manifest(step, cursor))
    return {"directory": str(path.parent), "complete_sha256": driver.sha(path), "optimizer_step": step, "cursor": cursor}


def committed(driver, root, phase, checkpoint, step):
    parent = driver.load(Path(checkpoint["directory"]) / "COMPLETE.json")
    value = copy.deepcopy(parent)
    action = phase["epoch_action"]
    if action:
        selection = phase["selection"]
        origin = {"training_state": checkpoint["directory"] + "/COMPLETE.json",
            "training_state_sha256": checkpoint["complete_sha256"], "adapter_sha256": "9" * 64,
            "prepared_sha256": parent["training"]["prepared_sha256"],
            **{k: parent["progress"][k] for k in ("optimizer_step", "optimizer_session_step", "next_sample_index")}}
        previous = parent["progress"]["dataset_epoch"]
        epoch = {"index": previous["index"] + 1 if action == "restart" else 0,
            "prepared_sha256": selection["data_sha256"], "start_sample_index": 0,
            "origin": origin, "lineage": [*previous["lineage"], origin]}
        value["training"].update(prepared_sha256=selection["data_sha256"],
            precomputed_think_sha256=selection["precomputed_think_sha256"],
            sample_order_sha256=selection["sample_order_sha256"],
            precomputed_think_source_sha256=selection["data_sha256"],
            dataset_transfer=action == "transfer", restart_dataset_epoch=action == "restart",
            previous_data_sha256=parent["training"]["prepared_sha256"], start_sample_index=0,
            dataset_epoch=epoch, parent_training_state=origin["training_state"])
        value["progress"]["dataset_epoch"] = epoch
    value["progress"].update(optimizer_step=step, next_sample_index=step - phase["base_step"],
        optimizer_session_step=parent["progress"]["optimizer_session_step"] + step - checkpoint["optimizer_step"],
        accepted_example_indices=list(range(step - phase["base_step"])))
    path = save(root / "runs" / phase["run_id"] / f"step-{step:06d}" / "COMPLETE.json", value)
    return path, value


def test_actual_capture_defines_remaining_but_not_replay_or_corpus(driver, tmp_path):
    plan = basic_plan(tmp_path)
    checkpoint = parent_fixture(driver, tmp_path, 7437, 66)
    phases = driver.phases(plan, checkpoint)
    assert [(p["start_cursor"], p["target_count"], p["target_step"], p["epoch_action"]) for p in phases] == [
        (66, 89, 7460, None), (0, 89, 7549, "restart"), (0, 2637, 10186, "transfer")]
    assert phases[0]["selection"] is phases[1]["selection"]
    assert sum(p["target_count"] - p["start_cursor"] for p in phases) == 10186 - 7437


def test_restart_lineage_checks_same_data_age_and_order(driver, tmp_path):
    plan = basic_plan(tmp_path)
    checkpoint = parent_fixture(driver, tmp_path, 7460, 89)
    phase = driver.phases(plan, checkpoint)[1]
    path, value = committed(driver, tmp_path, phase, checkpoint, 7461)
    parent = driver.load(Path(checkpoint["directory"]) / "COMPLETE.json")
    assert driver.validate_commit(path, phase, checkpoint, parent) == value
    for fault in ("optimizer_session_step", "epoch", "order", "learning_rate", "transfer"):
        changed = copy.deepcopy(value)
        if fault == "optimizer_session_step":
            changed["progress"][fault] = 1
        elif fault == "epoch":
            changed["training"]["dataset_epoch"]["index"] = 0
        elif fault == "order":
            changed["training"]["sample_order_sha256"] = "0" * 64
        elif fault == "learning_rate":
            changed["training"][fault] *= 2
        else:
            changed["training"]["dataset_transfer"] = True
        save(path, changed)
        with pytest.raises(ValueError):
            driver.validate_commit(path, phase, checkpoint, parent)


def test_restart_events_are_not_transfer_events(driver, tmp_path):
    expected = {"old_sha256": "a" * 64, "new_sha256": "a" * 64, "new_cursor": 0,
                "optimizer_step": 7460, "optimizer_session_step": 4460}
    path = tmp_path / "events.jsonl"
    events = [{"event": "dataset_restarted", **expected},
              {"event": "ready", "cursor": 0, "optimizer_step": 7460, "mode": "train"}]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    assert driver.evidence.scan_events(path, 0, 89, 7460, expected_restart=expected)["dataset_restart"] == expected
    with pytest.raises(ValueError):
        driver.evidence.scan_events(path, 0, 89, 7460, expected_transfer=expected)
    path.write_text(json.dumps(events[1]) + "\n")
    with pytest.raises(ValueError):
        driver.evidence.scan_events(path, 0, 89, 7460, expected_restart=expected)


def test_parent_stop_is_preserved_but_new_stop_and_no_replay_cancel(driver, tmp_path):
    plan = basic_plan(tmp_path)
    output = Path(plan["output"])
    output.mkdir()
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "STOP").touch()
    driver.markers(plan)
    for name in ("STOP", "NO_REPLAY"):
        marker = output / name
        marker.touch()
        with pytest.raises(ValueError):
            driver.markers(plan)
        marker.unlink()
    assert (parent / "STOP").exists()


def test_retention_starts_at_capture_not_original_epoch_base(driver, tmp_path):
    checkpoint = parent_fixture(driver, tmp_path, 7437, 66)
    phase = driver.phases(basic_plan(tmp_path), checkpoint)[0]
    retention = driver.ordered.Retention(SimpleNamespace(), phase, checkpoint, driver.validate_commit)
    assert retention.last_step == retention.pruned_through == retention.base_step == 7437


def test_retention_tick_accepts_first_7436_without_any_pre_capture_run_files(driver, tmp_path):
    checkpoint = parent_fixture(driver, tmp_path, 7435, 64)
    phase = driver.phases(basic_plan(tmp_path), checkpoint)[0]
    path, value = committed(driver, tmp_path, phase, checkpoint, 7436)
    probed, copied = [], []
    def remote(host, code, shard_path):
        rank = int(host[-1])
        probed.append((rank, str(shard_path)))
        return {key: value['shards'][rank][key] for key in ('bytes', 'sha256')}
    module = SimpleNamespace(remote_json=remote, push_named=lambda host, target: copied.append((host, target)))
    retention = driver.ordered.Retention(module, phase, checkpoint, driver.validate_commit)
    retention.tick(7436)
    assert retention.last_step == 7436 and retention.base_step == 7435
    assert phase['base_step'] == 7371
    assert len(probed) == len(copied) == 4
    assert not (path.parent.parent / 'step-007372').exists()
    assert not (path.parent.parent / 'step-007435').exists()


def lifecycle_fixture(driver, tmp_path, monkeypatch, fail_phase=None, cancel_after=None):
    plan = basic_plan(tmp_path)
    output = Path(plan["output"])
    output.mkdir()
    checkpoint = parent_fixture(driver, tmp_path)
    cli = argparse.Namespace(output=output, plan_sha256="7" * 64, interval=1, probe_timeout=1)
    save(output / "authorization.json", {"authorized": True})
    save(output / "phase.json", {"status": "prepared", "phase": "replay", "root": str(tmp_path),
        "hosts": plan["options"]["hosts"], "plan_sha256": cli.plan_sha256, "attempts": [],
        "completed_phases": [], "owner": None, "controller": None})
    migration = {"adapter": {"path": str(tmp_path / "initial.safetensors"), "sha256": "1" * 64},
                 "training_state": {"path": str(tmp_path / "initial.training.pt"), "sha256": "2" * 64}}
    calls, latest = [], {}
    def trainer(*_):
        return ["python3", "launcher", "--", "--transfer-dataset", "--steps", "0"]
    module = SimpleNamespace(atomic=driver.evidence.atomic, trainer_command=trainer,
        identity=lambda pid: {"pid": pid}, alive=lambda _: False,
        container_path=lambda root, path: "/training/" + str(Path(path).relative_to(root)),
        terminate=lambda owner: calls.append(("terminate", owner)),
        require_stopped=lambda state: [{"status": "absent"} for _ in range(4)])
    def supervise(args, root, directory, state, attempt):
        phase = next(p for p in driver.phases(plan, checkpoint) if p["name"] == attempt["name"])
        argv = module.trainer_command(args, root, attempt, state["parent_checkpoint"])
        action = phase["epoch_action"]
        assert ("--transfer-dataset" in argv) == (action == "transfer")
        assert ("--restart-dataset-epoch" in argv) == (action == "restart")
        assert argv[argv.index("--steps") + 1] == str(phase["target_count"] - phase["start_cursor"])
        calls.append(("launch", attempt["name"]))
        step = attempt["resume_step"] + 1 if fail_phase == attempt["name"] else phase["target_step"]
        path, _ = committed(driver, root, phase, attempt["parent_checkpoint"], step)
        latest[attempt["run_id"]] = {"directory": str(path.parent), "complete_sha256": driver.sha(path),
                                    "optimizer_step": step, "cursor": step - phase["base_step"]}
        attempt["controller_exit_code"] = 1 if fail_phase == attempt["name"] else 0
        state["status"] = "reconciling"
        module.atomic(directory / "phase.json", state)
    module.supervise = supervise
    module.collect_latest = lambda args, root, attempt: (latest[attempt["run_id"]], {})
    monkeypatch.setattr(driver, "read_plan", lambda _: plan)
    monkeypatch.setattr(driver, "validate_plan", lambda *args: None)
    monkeypatch.setattr(driver, "validate_authorization", lambda *args: (checkpoint, migration))
    monkeypatch.setattr(driver.ordered, "helper", lambda _: module)
    monkeypatch.setattr(driver, "monitor_ready", lambda *args: True)
    monkeypatch.setattr(driver.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=42))
    # Retention mechanics are separately exercised with real manifest files;
    # this fake does not delete numerical payloads during lifecycle tests.
    monkeypatch.setattr(driver.ordered, "Retention", lambda *a, **k: SimpleNamespace(tick=lambda step: None))
    monkeypatch.setattr(driver.signal, "signal", lambda *args: None)
    def observer_tick(_):
        state = driver.load(output / "phase.json")
        if state["status"] == "awaiting_phase_proof":
            name = state["active_phase"]
            calls.append(("proof", name))
            if cancel_after == name:
                (output / "STOP").touch()
                return
            save(output / "monitor" / (name + "-final.json"), {"state": "verified_completed",
                "plan_sha256": cli.plan_sha256, "run_id": state["attempts"][-1]["run_id"],
                "checkpoint": state["parent_checkpoint"]})
    monkeypatch.setattr(driver.time, "sleep", observer_tick)
    return cli, plan, checkpoint, calls


def test_real_state_machine_finishes_remaining_then_restarts_then_transfers(driver, tmp_path, monkeypatch):
    cli, _, _, calls = lifecycle_fixture(driver, tmp_path, monkeypatch)
    assert driver.run(cli) == 0
    assert calls == [(kind, phase) for phase in ("remaining", "replay", "fix") for kind in ("launch", "proof")]
    state = driver.load(cli.output / "phase.json")
    assert state["status"] == "completed"
    assert (state["optimizer_step"], state["phase_cursor"]) == (10186, 2637)
    assert [item["name"] for item in state["completed_phases"]] == ["remaining", "replay", "fix"]
    with pytest.raises(ValueError, match="no automatic retry"):
        driver.run(cli)


def test_partial_failure_collects_newest_and_never_starts_next_phase(driver, tmp_path, monkeypatch):
    cli, _, _, calls = lifecycle_fixture(driver, tmp_path, monkeypatch, fail_phase="replay")
    with pytest.raises(ValueError, match="incomplete"):
        driver.run(cli)
    state = driver.load(cli.output / "phase.json")
    assert state["status"] == "failed" and state["optimizer_step"] == 7461 and state["phase_cursor"] == 1
    assert state["parent_checkpoint"]["optimizer_step"] == 7461
    assert ("launch", "fix") not in calls
    with pytest.raises(ValueError, match="no automatic retry"):
        driver.run(cli)


def test_stop_while_waiting_for_proof_blocks_replay_and_keeps_latest(driver, tmp_path, monkeypatch):
    cli, _, _, calls = lifecycle_fixture(driver, tmp_path, monkeypatch, cancel_after="remaining")
    with pytest.raises(ValueError, match="STOP"):
        driver.run(cli)
    state = driver.load(cli.output / "phase.json")
    assert state["status"] == "failed" and state["optimizer_step"] == 7460
    assert ("launch", "replay") not in calls
    assert (cli.output / "STOP").exists()


def test_independent_observer_requires_all_owner_completion(driver, tmp_path, monkeypatch):
    plan = basic_plan(tmp_path)
    output = Path(plan["output"])
    (output / "monitor").mkdir(parents=True)
    checkpoint = parent_fixture(driver, tmp_path)
    phase = driver.phases(plan, checkpoint)[0]
    path, value = committed(driver, tmp_path, phase, checkpoint, 7460)
    digest = driver.sha(path)
    latest = {"directory": str(path.parent), "complete_sha256": digest, "optimizer_step": 7460, "cursor": 89}
    cli = SimpleNamespace(output=output, plan_sha256="7" * 64, probe_timeout=1)
    state = {"status": "awaiting_phase_proof", "parent_checkpoint": latest,
             "attempts": [{"controller_exit_code": 0}], "shutdown_receipts": [{"status": "absent"}] * 4}
    fail_rank = [None]
    def probe(host, rank, *args):
        meta = {key: copy.deepcopy(value[key]) for key in ("source", "global_parameter_names",
            "global_optimizer_groups", "adapter_metadata", "training", "progress")}
        meta.update(schema="native-pipeline-lora-shard-v1", rank=rank, world_size=4,
                    parameter_names=value["rank_parameter_names"][rank])
        return {"rank": rank, "host": host, "failure": None,
            "payload": {"sha256": value["shards"][rank]["sha256"], "bytes": 100, "metadata": meta},
            "events": {"ready": {"cursor": 88}, "verified": [88], "committed": [{"step": 7460, "sha256": digest}],
                "completed": rank != fail_rank[0], "first_update": {"loss": 0.5, "sample_index": 88}}}
    monkeypatch.setattr(driver.evidence, "rank_probe", probe)
    cache = []
    driver.observe_phase(phase, checkpoint, state, cli, cache)
    assert (output / "monitor/remaining-first-update.json").exists()
    assert not (output / "monitor/remaining-final.json").exists()
    fail_rank[0] = 3
    with pytest.raises(ValueError, match="Owner phase not complete"):
        driver.observe_phase(phase, checkpoint, state, cli, cache)
    assert not (output / "monitor/remaining-final.json").exists()
    fail_rank[0] = None
    driver.observe_phase(phase, checkpoint, state, cli, cache)
    proof = driver.load(output / "monitor/remaining-final.json")
    assert len(proof["owners"]) == 4 and proof["checkpoint"] == latest


def test_waiting_without_authorization_never_launches_and_preserves_stop(driver, tmp_path, monkeypatch):
    cli, _, _, calls = lifecycle_fixture(driver, tmp_path, monkeypatch)
    (cli.output / 'authorization.json').unlink()
    def stop_wait(_):
        state = driver.load(cli.output / 'phase.json')
        assert state['status'] == 'waiting_authorization' and not state['attempts']
        (cli.output / 'STOP').touch()
    monkeypatch.setattr(driver.time, 'sleep', stop_wait)
    monkeypatch.setattr(driver.subprocess, 'Popen', lambda *a, **k: pytest.fail('Waiting started a process'))
    with pytest.raises(ValueError, match='STOP'):
        driver.run(cli)
    assert not any(kind == 'launch' for kind, _ in calls)
    assert driver.load(cli.output / 'phase.json')['status'] == 'failed'


def test_real_prepare_hashes_only_metadata_and_never_launches(driver, tmp_path, monkeypatch):
    import hashlib
    import shutil
    source = tmp_path / 'release'
    script_dir = Path(driver.__file__).parent
    files = {}
    for name in ('run_spark_expanded_continuation.py', 'monitor_spark_replay.py',
                 'run_spark_ordered_corpus.py', 'run_spark_continuation.py', 'launch_spark_pipeline.py'):
        relative = 'scripts/qwen_exo/' + name
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(script_dir / name, destination)
        files[relative] = driver.sha(destination)
    cleanup = tmp_path / 'source/scripts/qwen_exo/launch_spark_pipeline.py'
    cleanup.parent.mkdir(parents=True)
    shutil.copyfile(script_dir / cleanup.name, cleanup)
    cleanup.write_text(cleanup.read_text() + '\n# Legacy full-file identity differs; cleanup logic is identical.\n')
    frozen_controller = source / 'scripts/qwen_exo/run_spark_expanded_continuation.py'
    frozen_controller.write_text('# Historical frozen controller bytes: never executed by the new operations bundle.\n')
    files['scripts/qwen_exo/run_spark_expanded_continuation.py'] = driver.sha(frozen_controller)
    source_manifest = save(tmp_path / 'release-manifest.json', {'files': files})
    operations = tmp_path / 'operations'
    operation_files = {}
    for name in ('run_spark_expanded_continuation.py', 'monitor_spark_replay.py',
                 'run_spark_ordered_corpus.py', 'run_spark_continuation.py', 'resume_spark_truncated_replay.py'):
        relative = 'scripts/qwen_exo/' + name
        destination = operations / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(script_dir / name, destination)
        operation_files[relative] = driver.sha(destination)
    operations_manifest = save(tmp_path / 'operations-manifest.json', {'files': operation_files})
    monkeypatch.setattr(driver, '__file__', str(operations / 'scripts/qwen_exo/run_spark_expanded_continuation.py'))
    profile = tmp_path.parent / (tmp_path.name + '-external-profile')
    profile.mkdir()
    profile_binding = {}
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        path = profile / name
        path.write_bytes(b'synthetic profile bytes, never parsed')
        profile_binding[name] = driver.sha(path)
    launcher = tmp_path / 'run-pipeline.sh'
    launcher.write_text(f'#!/bin/bash\nroot={tmp_path}\nexec docker run -v "$root:/training" '
                        f'-v "$root/container-home:/root:ro" '
                        f'-v {profile}:/root/autodl-tmp/model:ro image "$@"\n')
    def selection(name, count):
        result = {'target_count': count, 'context_limit': 262144, 'actual_token_lengths': [32] * count,
                  'min_actual_tokens': 32, 'max_actual_tokens': 32}
        for key in ('data', 'precomputed_think'):
            path = tmp_path / (name + '-' + key)
            path.write_bytes(('NOT JSON: opaque data never decoded: ' + name + key).encode())
            result[key], result[key + '_sha256'] = str(path), driver.sha(path)
        path = save(tmp_path / (name + '-order.json'), {'schema': 'native-pipeline-sample-order-v1',
            'prepared_sha256': result['data_sha256'], 'indices': list(range(count)),
            'sample_hashes': [hashlib.sha256(str(i).encode()).hexdigest() for i in range(count)]})
        result['sample_order'], result['sample_order_sha256'] = str(path), driver.sha(path)
        return result
    original, corpus = selection('original', 89), selection('corpus', 2637)
    trajectories, cursor = [], 0
    for index in range(77):
        count = 35 if index < 19 else 34
        trajectories.append({'trajectory_index': index, 'source_file': f'{index:03d}/synthetic.jsonl',
            'source_line': 1, 'start_index': cursor, 'end_index': cursor + count,
            'assistant_targets': count, 'accepted_targets': count})
        cursor += count
    dataset = save(tmp_path / 'receipt.json', {'schema': 'native-ordered-supplied-corpus-v1',
        'supervision': 'think_and_answer', 'context_limit': 262144, 'profile_binding': profile_binding,
        'selection': corpus, 'trajectories': trajectories})
    parent = save(tmp_path / 'parent/plan.json', {'target_step': 7460, 'target_count': 89, 'base_step': 7371,
        'window': 262144, 'capacity_fallback': False, 'selection': original,
        'options': {'root': str(tmp_path), 'output': str(tmp_path / 'parent'), 'profile': '/root/autodl-tmp/model',
                    'hosts': ['h0', 'h1', 'h2', 'h3']}})
    cli = SimpleNamespace(root=tmp_path, parent=parent.parent, parent_plan_sha256=driver.sha(parent),
        output=tmp_path / 'prepared-controller', source_directory=source, source_manifest=source_manifest,
        source_manifest_sha256=driver.sha(source_manifest), dataset_receipt=dataset,
        dataset_receipt_sha256=driver.sha(dataset), host_profile=profile,
        operations_manifest=operations_manifest, operations_manifest_sha256=driver.sha(operations_manifest),
        cleanup_launcher_sha256=driver.sha(cleanup))
    monkeypatch.setattr(driver.subprocess, 'Popen', lambda *a, **k: pytest.fail('Preparation started a process'))
    assert driver.prepare(cli) == 0
    state = driver.load(cli.output / 'phase.json')
    assert state['status'] == 'prepared' and state['attempts'] == []
    assert not (cli.output / 'authorization.json').exists()
    frozen = driver.load(cli.output / 'plan.json')
    assert frozen['host_profile'] == str(profile)
    assert frozen['options']['profile'] == '/root/autodl-tmp/model'
    assert frozen['pipeline_launcher_sha256'] == driver.sha(launcher)
    assert frozen['source_manifest_sha256'] == driver.sha(source_manifest)
    assert frozen['operations_manifest_sha256'] == driver.sha(operations_manifest)
    assert frozen['operations_directory'] == str(operations)
    assert frozen['cleanup_launcher_sha256'] == driver.sha(cleanup)
    assert driver.sha(cleanup) != files['scripts/qwen_exo/launch_spark_pipeline.py']
    observed_hosts = []
    def remote(host, code, *paths):
        observed_hosts.append(host)
        assert str(profile / 'config.json') in paths and str(launcher) in paths
        return {path: driver.sha(path) for path in paths}
    driver.validate_plan(frozen, SimpleNamespace(remote_json=remote))
    assert observed_hosts == ['h0', 'h1', 'h2', 'h3']
    launcher.write_text(launcher.read_text() + '# mutation after admission\n')
    with pytest.raises(ValueError, match='launcher binding changed'):
        driver.validate_plan(frozen)
    launcher.write_text(launcher.read_text().replace('# mutation after admission\n', ''))
    Path(corpus['data']).write_bytes(b'changed opaque bytes')
    with pytest.raises(ValueError, match='bytes changed'):
        driver.validate_plan(frozen)


def authorization_fixture(driver, root):
    plan = basic_plan(root)
    parent = root / 'original-parent'
    parent.mkdir()
    (parent / 'STOP').touch()
    plan['parent'] = str(parent)
    save(Path(plan['output']) / 'plan.json', plan)
    checkpoint = parent_fixture(driver, root)
    original_path = Path(checkpoint['directory']) / 'COMPLETE.json'
    original = driver.load(original_path)
    original['training']['config']['last_layer'] = 31
    for rank, shard in enumerate(original['shards']):
        path = original_path.parent / shard['file']
        path.write_bytes(f'original owner {rank}'.encode())
        shard.update(sha256=driver.sha(path), bytes=path.stat().st_size)
    save(original_path, original)
    checkpoint['complete_sha256'] = driver.sha(original_path)
    phase = save(parent / 'captured-phase.json', {'status': 'stopped', 'plan_sha256': plan['parent_plan_sha256'],
        'parent_checkpoint': checkpoint, 'attempts': []})
    capture = save(root / 'capture.json', {'schema': 'spark-expanded-parent-capture-v1', 'stopped': True,
        'parent_plan_sha256': plan['parent_plan_sha256'], 'checkpoint': checkpoint, 'phase': driver.pin(phase)})
    migration_root = root / 'expanded'
    migration_root.mkdir()
    pair = {}
    for name, filename in (('adapter', 'initial.safetensors'), ('training_state', 'initial.training.pt')):
        path = migration_root / filename
        path.write_bytes(('synthetic opaque ' + name).encode())
        pair[name] = driver.pin(path)
    expanded = copy.deepcopy(original)
    expanded['training']['config']['last_layer'] = 47
    expanded['global_parameter_names'] = [f'parameter-{i}' for i in range(98800)]
    expanded['source'] = {'adapter_sha256': pair['adapter']['sha256'], 'state_sha256': pair['training_state']['sha256']}
    destination = migration_root / 'distributed/step-007459'
    destination.mkdir(parents=True)
    for rank, shard in enumerate(expanded['shards']):
        path = destination / shard['file']
        path.write_bytes(f'expanded owner {rank}'.encode())
        shard.update(sha256=driver.sha(path), bytes=path.stat().st_size)
    complete = save(destination / 'COMPLETE.json', expanded)
    migration = save(migration_root / 'migration-receipt.json', {
        'schema': 'native-pipeline-layer-expansion-v1', 'parent': {**checkpoint, 'shards': original['shards']},
        **pair, 'distributed_checkpoint': {'directory': str(destination), 'complete_sha256': driver.sha(complete)},
        'retained_parameters': 49400, 'new_parameters': 49400, 'total_parameters': 98800,
        'first_layer': 16, 'last_layer': 47, 'optimizer_step': 7459, 'next_sample_index': 88,
        'optimizer_session_step': original['progress']['optimizer_session_step'], 'training_started': False,
        'verification': dict.fromkeys(('verified', 'old_tensors_bitwise', 'old_adam_bitwise', 'old_ages_identical',
            'rank_rng_bitwise', 'progress_preserved', 'new_initialization_verified', 'pair_verified'), True)})
    plan['source_manifest_sha256'] = '6' * 64
    save(Path(plan['output']) / 'plan.json', plan)
    binding = {'migration_receipt_sha256': driver.sha(migration), 'source_manifest_sha256': '6' * 64,
               'parent_complete_sha256': driver.sha(complete)}
    ranks = []
    for rank in range(4):
        path = save(root / f'numerical-{rank}.json', {'schema': 'spark-expanded-numerical-rank-v1',
            'rank': rank, 'passed': True, **binding, 'checks': dict.fromkeys(driver.CHECKS, True),
            'routed_active_zero_counts': {f'layer.{layer}.{projection}': 0
                for layer in range(32 + rank * 4, 36 + rank * 4) for projection in ('gate', 'up', 'down')}})
        ranks.append({'rank': rank, 'receipt': driver.pin(path)})
    admission = save(root / 'admission.json', {'schema': 'spark-expanded-numerical-admission-v1',
        'passed': True, **binding, 'ranks': ranks})
    auth = {'plan_sha256': driver.sha(Path(plan['output']) / 'plan.json'), 'capture': driver.pin(capture),
            'migration_receipt': driver.pin(migration), 'admission': driver.pin(admission)}
    return plan, auth


@pytest.mark.parametrize('fault', [None, 'old_guard', 'missing_rank', 'failed_new_gradients', 'changed_pair',
                                  'active_zero_allowed', 'negative_active_zero'])
def test_authorization_requires_new_four_owner_gate_and_immutable_pair(driver, tmp_path, fault):
    plan, auth = authorization_fixture(driver, tmp_path)
    admission_path = Path(auth['admission']['path'])
    admission = driver.load(admission_path)
    if fault == 'old_guard':
        admission['parent_complete_sha256'] = '0' * 64
    elif fault == 'missing_rank':
        admission['ranks'].pop()
    elif fault == 'failed_new_gradients':
        path = Path(admission['ranks'][2]['receipt']['path'])
        proof = driver.load(path)
        proof['checks']['new_gradients_finite'] = False
        save(path, proof)
        admission['ranks'][2]['receipt'] = driver.pin(path)
    elif fault == 'changed_pair':
        migration = driver.resolve_pin(auth['migration_receipt'])
        Path(migration['adapter']['path']).write_bytes(b'changed source pair')
    elif fault in ('active_zero_allowed', 'negative_active_zero'):
        path = Path(admission['ranks'][3]['receipt']['path'])
        proof = driver.load(path)
        proof['routed_active_zero_counts']['layer.47.down'] = 3 if fault == 'active_zero_allowed' else -1
        save(path, proof)
        admission['ranks'][3]['receipt'] = driver.pin(path)
    save(admission_path, admission)
    auth['admission'] = driver.pin(admission_path)
    if fault in (None, 'active_zero_allowed'):
        checkpoint, migration = driver.validate_authorization(plan, auth)
        assert checkpoint['optimizer_step'] == 7459 and checkpoint['cursor'] == 88
        assert migration['total_parameters'] == 98800
    else:
        with pytest.raises(ValueError):
            driver.validate_authorization(plan, auth)


@pytest.mark.parametrize('fault', [None, 'wrong_host', 'shadow_file', 'wrong_root', 'missing_mount', 'duplicate_target'])
def test_literal_profile_mapping_matches_actual_launcher_syntax(driver, tmp_path, fault):
    host = Path('/home/sssa/zz/profiles/qwen38-flash-next-nvfp4-existing-ple')
    container = '/root/autodl-tmp/qwen38-flash-next-nvfp4-existing-ple'
    launcher = tmp_path / 'run-pipeline.sh'
    actual_root = '/wrong/root' if fault == 'wrong_root' else str(tmp_path)
    volumes = ['-v "$root:/training"', '-v "$root/source:/workspace:ro"', '-v "$root/container-home:/root:ro"']
    if fault != 'missing_mount':
        volumes.append(f'-v {host}:{container}:ro')
    if fault == 'duplicate_target':
        volumes.append(f'-v /other/profile:{container}:ro')
    if fault == 'shadow_file':
        volumes.append(f'-v /other/config.json:{container}/config.json:ro')
    launcher.write_text(f'#!/bin/bash\nroot={actual_root}\nexec docker run '
                        + (' ' + chr(92) + chr(10) + ' ').join(volumes) + ' image "$@"\n')
    supplied = Path('/wrong/host-profile') if fault == 'wrong_host' else host
    if fault is None:
        driver.validate_profile_mount(launcher, supplied, container, ['config.json', 'tokenizer.json'])
    else:
        with pytest.raises(ValueError):
            driver.validate_profile_mount(launcher, supplied, container, ['config.json', 'tokenizer.json'])


def test_cleanup_admission_compares_semantics_not_whole_launcher_file(driver, tmp_path):
    training = tmp_path / 'training-launcher.py'
    cleanup = tmp_path / 'legacy-launcher.py'
    shared = "SSH = ['ssh', '-o', 'BatchMode=yes']\ndef command(host, arguments):\n    return arguments\ndef stop_owned(host, name, run_id):\n    return command(host, [name, run_id])\n"
    training.write_text(shared + '\ndef new_source_routing():\n    return True\n')
    cleanup.write_text(shared)
    digest = driver.sha(cleanup)
    driver.validate_cleanup_launcher(training, cleanup, digest)
    cleanup.write_text(shared.replace('return command(host, [name, run_id])', 'return command(host, [name])'))
    with pytest.raises(ValueError, match='semantics differ'):
        driver.validate_cleanup_launcher(training, cleanup, driver.sha(cleanup))
    with pytest.raises(ValueError, match='launcher changed'):
        driver.validate_cleanup_launcher(training, cleanup, digest)
