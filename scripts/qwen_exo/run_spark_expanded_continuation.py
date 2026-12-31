"""One authorized 16..47 expansion: finish 89, replay the same 89, then FIX 2637.

Prepare is CPU/metadata-only and may precede the paused capture. Start separate
--wait-only and --monitor services (Restart=no); --authorize-run atomically binds
capture/migration/numerical admission and releases that waiter, without launching
another controller. No mode retries a failed or partially completed run.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

import monitor_spark_replay as evidence
import run_spark_ordered_corpus as ordered
from resume_spark_truncated_replay import HEX, event, load, owner_lock, require, sha

SCHEMA = "spark-expanded-continuation-v1"
CHECKS = ("old_state_exact", "zero_init_forward_exact", "new_gradients_finite",
          "new_nonrouted_b_nonzero", "new_routed_families_nonzero", "new_adam_step_one",
          "all_families_verified", "rng_preserved")
HASH_CODE = '''import hashlib,json,pathlib,sys
out={}
for name in sys.argv[1:]:
 p=pathlib.Path(name)
 with p.open('rb') as f:out[name]=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps(out))'''


def pinned(path, digest):
    return ordered.artifact(path, digest)


def pin(path):
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def resolve_pin(item):
    return pinned(item["path"], item["sha256"])


def exclusive_json(path, value):
    # Hard-link publication is atomic AND exclusive: observers never see a
    # partial authorization, and an existing claim is never overwritten.
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def markers(plan):
    # The captured predecessor's STOP is mandatory, not a cancellation of this
    # separately authorized run. Never clear it or the old corpus queue STOP.
    for directory in (Path(plan["output"]), Path(plan["root"])):
        require(not any((directory / name).exists() for name in ("STOP", "NO_REPLAY")),
                "Explicit STOP/NO_REPLAY prevents continuation")


def selection_files(selection, root):
    result = {}
    for key in ("data", "precomputed_think", "sample_order"):
        path = Path(selection[key])
        require(path.is_absolute() and path.resolve().is_relative_to(root), "Selection escapes mounted root")
        require(sha(path) == selection[key + "_sha256"], "Selection hash changed: " + key)
        result[str(path)] = selection[key + "_sha256"]
    return result


def validate_profile_mount(launcher, host_profile, container_profile, names):
    """Resolve the frozen launcher's literal binds without executing shell code."""
    tokens = shlex.split(launcher.read_text().replace(chr(92) + chr(10), ' '), comments=True)
    starts = [i for i in range(len(tokens) - 1) if tokens[i:i + 2] == ['docker', 'run']]
    require(len(starts) == 1, 'Launcher must contain one explicit docker run')
    prefix, arguments = tokens[:starts[0]], tokens[starts[0] + 2:]
    roots = [token[len('root='):] for token in prefix if token.startswith('root=')]
    mounts = []
    for index, token in enumerate(arguments):
        spec = None
        if token in ('-v', '--volume'):
            require(index + 1 < len(arguments), 'Missing Docker volume argument')
            spec = arguments[index + 1]
        elif token.startswith('--volume='):
            spec = token[len('--volume='):]
        if spec is not None:
            if '$root' in spec or '${root}' in spec:
                require(roots == [str(launcher.parent)], 'Launcher root assignment differs from mounted training root')
                spec = spec.replace('${root}', roots[0]).replace('$root/', roots[0] + '/').replace('$root:', roots[0] + ':')
            parts = spec.split(':')
            require(len(parts) in (2, 3) and '$' not in spec and '`' not in spec,
                    'Profile admission requires literal Docker volume bindings')
            mounts.append((Path(parts[0]), Path(parts[1])))
        require(token != '--mount' and not token.startswith('--mount='),
                'Unsupported Docker mount syntax requires explicit parser admission')
    require(host_profile.is_absolute() and Path(container_profile).is_absolute(), 'Absolute profile mapping required')
    for name in names:
        container_file = Path(container_profile) / name
        candidates = [(source, target) for source, target in mounts if container_file.is_relative_to(target)]
        require(candidates, 'Container profile file has no admitted host bind')
        depth = max(len(target.parts) for _, target in candidates)
        chosen = [(source, target) for source, target in candidates if len(target.parts) == depth]
        require(len(chosen) == 1, 'Ambiguous profile mount target')
        source, target = chosen[0]
        require(source.is_absolute() and source / container_file.relative_to(target) == host_profile / name,
                'Explicit host profile differs from actual launcher bind')


def validate_operations(plan):
    directory = Path(plan['operations_directory'])
    require(directory == Path(__file__).resolve().parents[2], 'Executing controller outside bound operations bundle')
    snapshot = pinned(plan['operations_manifest'], plan['operations_manifest_sha256'])
    for name, digest in snapshot['files'].items():
        path = directory / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(directory)
                and HEX.fullmatch(digest) and sha(path) == digest, 'Operations bundle changed')
    for module_path in (__file__, evidence.__file__, ordered.__file__, sys.modules[require.__module__].__file__):
        relative = 'scripts/qwen_exo/' + Path(module_path).name
        require(snapshot['files'].get(relative) == sha(module_path), 'Executing operations helper not pinned')
    require(ordered.HELPER in snapshot['files'], 'Operations continuation helper not pinned')


def validate_cleanup_launcher(training_launcher, cleanup_launcher, expected_sha):
    require(isinstance(expected_sha, str) and HEX.fullmatch(expected_sha)
            and sha(cleanup_launcher) == expected_sha, 'Legacy owned cleanup launcher changed')
    def semantics(path):
        tree = ast.parse(path.read_text())
        selected = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ('stop_owned', 'command'):
                selected[node.name] = ast.dump(node, include_attributes=False)
            elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'SSH' for target in node.targets):
                selected['SSH'] = ast.dump(node, include_attributes=False)
        require(set(selected) == {'stop_owned', 'command', 'SSH'}, 'Owned cleanup semantics incomplete')
        return selected
    require(semantics(training_launcher) == semantics(cleanup_launcher),
            'Legacy cleanup semantics differ from admitted training launcher')


def validate_plan(plan, remote=None):
    require(plan.get("schema") == SCHEMA and plan["runner_sha256"] == sha(__file__)
            and plan["monitor_sha256"] == sha(evidence.__file__)
            and plan["ordered_helper_sha256"] == sha(ordered.__file__), "Controller source changed")
    validate_operations(plan)
    parent = pinned(Path(plan["parent"]) / "plan.json", plan["parent_plan_sha256"])
    require(parent["target_step"] == 7460 and parent["target_count"] == 89
            and parent["base_step"] == 7371 and parent["window"] == 262144
            and parent.get("capacity_fallback") is False, "Wrong original 89-target plan")
    require(plan["options"] == dict(parent["options"], output=plan["output"])
            and plan["original_selection"] == parent["selection"], "Original options/order changed")
    root = Path(plan["root"])
    require(Path(parent["options"]["root"]).resolve() == root, "Original mounted root changed")
    hosts = plan["options"]["hosts"]
    require(len(hosts) == 4 and len(set(hosts)) == 4, "Four distinct owners required")
    receipt = pinned(plan["dataset_receipt"], plan["dataset_receipt_sha256"])
    require(ordered.validate_receipt(receipt, root) == plan["corpus_selection"]
            and receipt["selection"]["target_count"] == 2637 and len(receipt["trajectories"]) == 77,
            "Expected exact 77-trajectory/2637-target corpus")
    require(plan['original_selection']['data_sha256'] != plan['corpus_selection']['data_sha256'],
            'FIX transfer must be a distinct dataset, not a second same-data replay')
    profile = Path(plan['host_profile'])
    launcher_script = root / 'run-pipeline.sh'
    require(sha(launcher_script) == plan['pipeline_launcher_sha256'], 'Pipeline launcher binding changed')
    validate_profile_mount(launcher_script, profile, plan['options']['profile'], receipt['profile_binding'])
    profile_files = {str(profile / name): digest for name, digest in receipt['profile_binding'].items()}
    require(all(sha(path) == digest for path, digest in profile_files.items()), 'Corpus tokenizer/profile binding differs')
    source = Path(plan["source_directory"])
    require(source.is_absolute() and source.resolve().is_relative_to(root), "Source outside mounted root")
    snapshot = pinned(plan["source_manifest"], plan["source_manifest_sha256"])
    files = dict(profile_files)
    files[str(launcher_script)] = plan['pipeline_launcher_sha256']
    for name, digest in snapshot["files"].items():
        path = source / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(source)
                and HEX.fullmatch(digest) and sha(path) == digest, "Source manifest changed")
        files[str(path)] = digest
    launcher = 'scripts/qwen_exo/launch_spark_pipeline.py'
    require(launcher in snapshot['files'], 'Frozen training launcher not pinned')
    validate_cleanup_launcher(source / launcher, root / 'source' / launcher, plan['cleanup_launcher_sha256'])
    files[str(root / 'source' / launcher)] = plan['cleanup_launcher_sha256']
    files.update(selection_files(plan["original_selection"], root))
    files.update(selection_files(plan["corpus_selection"], root))
    if remote is not None:
        for host in hosts:
            require(remote.remote_json(host, HASH_CODE, *files) == files, "Remote release/data hashes differ")
    return parent


def prepare(cli):
    parent = pinned(cli.parent / "plan.json", cli.parent_plan_sha256)
    receipt = pinned(cli.dataset_receipt, cli.dataset_receipt_sha256)
    operations = Path(__file__).resolve().parents[2]
    for directory in (cli.parent, cli.source_directory, operations):
        require(not cli.output.is_relative_to(directory) and not directory.is_relative_to(cli.output),
                "Output must not overlap parent or immutable source")
    require(cli.output.is_relative_to(cli.root), "Output must be under mounted root")
    plan = {"schema": SCHEMA, "root": str(cli.root), "output": str(cli.output),
            "parent": str(cli.parent), "parent_plan_sha256": cli.parent_plan_sha256,
            "dataset_receipt": str(cli.dataset_receipt), "dataset_receipt_sha256": cli.dataset_receipt_sha256,
            "source_directory": str(cli.source_directory), "source_manifest": str(cli.source_manifest),
            "source_manifest_sha256": cli.source_manifest_sha256,
            "host_profile": str(cli.host_profile), "pipeline_launcher_sha256": sha(cli.root / 'run-pipeline.sh'),
            "operations_directory": str(operations), "operations_manifest": str(cli.operations_manifest),
            "operations_manifest_sha256": cli.operations_manifest_sha256,
            "cleanup_launcher_sha256": cli.cleanup_launcher_sha256,
            "runner_sha256": sha(__file__), "monitor_sha256": sha(evidence.__file__),
            "ordered_helper_sha256": sha(ordered.__file__),
            "options": dict(parent["options"], output=str(cli.output)),
            "original_selection": parent["selection"], "corpus_selection": receipt["selection"],
            "run_ids": ["expanded-" + name + "-" + uuid.uuid4().hex[:12]
                        for name in ("remaining", "replay", "fix")],
            "retention": {"latest": 10, "every": 100}}
    validate_plan(plan)
    markers(plan)
    cli.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    exclusive_json(cli.output / "plan.json", plan)
    digest = sha(cli.output / "plan.json")
    evidence.atomic(cli.output / "phase.json", {"status": "prepared", "phase": "replay",
        "root": str(cli.root), "hosts": plan["options"]["hosts"], "plan_sha256": digest,
        "owner": None, "controller": None, "attempts": [], "completed_phases": [], "updated_at": time.time()})
    print(json.dumps({"prepared": True, "plan_sha256": digest, "training_started": False,
                      "endpoints": [7460, 7549, 10186]}))
    return 0


def read_plan(cli):
    plan = pinned(cli.output / "plan.json", cli.plan_sha256)
    require(plan["output"] == str(cli.output), "Output identity differs")
    return plan


def validate_authorization(plan, auth, module=None):
    require(auth["plan_sha256"] == sha(Path(plan["output"]) / "plan.json"), "Authorization plan differs")
    capture = resolve_pin(auth["capture"])
    require(capture.get("schema") == "spark-expanded-parent-capture-v1"
            and capture["parent_plan_sha256"] == plan["parent_plan_sha256"]
            and capture.get("stopped") is True, "Stopped original parent capture required")
    state = resolve_pin(capture["phase"])
    checkpoint = capture["checkpoint"]
    require(state.get("status") in ("stopped", "failed", "completed")
            and state.get("plan_sha256") == plan["parent_plan_sha256"]
            and state.get("parent_checkpoint") == checkpoint, "Captured terminal phase differs")
    require((Path(plan["parent"]) / "STOP").is_file(), "Original parent STOP must remain present")
    original = pinned(Path(checkpoint["directory"]) / "COMPLETE.json", checkpoint["complete_sha256"])
    step, cursor = checkpoint["optimizer_step"], checkpoint["cursor"]
    require(type(step) is int and 7434 <= step <= 7460 and step == 7371 + cursor
            and original["progress"]["optimizer_step"] == step
            and original["progress"]["next_sample_index"] == cursor
            and original["training"]["prepared_sha256"] == plan["original_selection"]["data_sha256"]
            and original["training"]["sample_order_sha256"] == plan["original_selection"]["sample_order_sha256"],
            "Capture step/cursor/order mismatch")
    migration = resolve_pin(auth["migration_receipt"])
    require(migration.get("schema") == "native-pipeline-layer-expansion-v1"
            and migration["parent"]["complete_sha256"] == checkpoint["complete_sha256"]
            and Path(migration["parent"]["directory"]).resolve() == Path(checkpoint["directory"]).resolve()
            and migration["parent"]["shards"] == original["shards"]
            and migration.get("training_started") is False
            and (migration["first_layer"], migration["last_layer"]) == (16, 47)
            and (migration["retained_parameters"], migration["new_parameters"], migration["total_parameters"]) == (49400, 49400, 98800)
            and migration["optimizer_step"] == step and migration["next_sample_index"] == cursor
            and migration["optimizer_session_step"] == original["progress"]["optimizer_session_step"],
            "Migration lineage/config/progress differs")
    for key in ("verified", "old_tensors_bitwise", "old_adam_bitwise", "old_ages_identical",
                "rank_rng_bitwise", "progress_preserved", "new_initialization_verified", "pair_verified"):
        require(migration["verification"].get(key) is True, "Migration proof missing: " + key)
    expanded = dict(migration["distributed_checkpoint"], optimizer_step=step, cursor=cursor)
    manifest = pinned(Path(expanded["directory"]) / "COMPLETE.json", expanded["complete_sha256"])
    expanded_training = dict(original['training'], config=dict(original['training']['config'], last_layer=47))
    require(manifest["source"] == {"adapter_sha256": migration["adapter"]["sha256"],
                                   "state_sha256": migration["training_state"]["sha256"]}
            and manifest["training"] == expanded_training
            and len(manifest["global_parameter_names"]) == 98800
            and manifest["progress"]["optimizer_step"] == step
            and manifest["progress"]["next_sample_index"] == cursor, "Expanded binding state differs")
    admission = resolve_pin(auth["admission"])
    binding = {"migration_receipt_sha256": auth["migration_receipt"]["sha256"],
               "source_manifest_sha256": plan["source_manifest_sha256"],
               "parent_complete_sha256": expanded["complete_sha256"]}
    require(admission.get("schema") == "spark-expanded-numerical-admission-v1"
            and admission.get("passed") is True and all(admission.get(k) == v for k, v in binding.items())
            and len(admission["ranks"]) == 4, "Expanded numerical admission missing")
    for rank, item in enumerate(admission["ranks"]):
        proof = resolve_pin(item["receipt"])
        require(item["rank"] == rank and proof.get("schema") == "spark-expanded-numerical-rank-v1"
                and proof.get("rank") == rank and proof.get("passed") is True
                and all(proof.get(k) == v for k, v in binding.items())
                and all(proof["checks"].get(k) is True for k in CHECKS), "Rank numerical gate incomplete")
        counts = proof.get('routed_active_zero_counts', {})
        expected_counts = {f'layer.{layer}.{projection}' for layer in range(32 + rank * 4, 36 + rank * 4)
                           for projection in ('gate', 'up', 'down')}
        require(isinstance(counts, dict) and set(counts) == expected_counts
                and all(type(value) is int and value >= 0 for value in counts.values()),
                'Routed active-zero gradient census missing')
    files = {}
    for key in ("adapter", "training_state"):
        item = migration[key]
        require(Path(item["path"]).resolve().is_relative_to(Path(plan["root"])), "Migration pair outside mounted root")
        files[item["path"]] = item["sha256"]
    for cp, meta in ((checkpoint, original), (expanded, manifest)):
        require(Path(cp['directory']).resolve().is_relative_to(Path(plan['root']))
                and len(meta['shards']) == 4, 'Checkpoint outside root or missing owners')
        for rank, shard in enumerate(meta['shards']):
            require(shard['rank'] == rank and shard['file'] == f'rank-{rank:05d}.pt', 'Unsafe owner shard path')
            files[str(Path(cp["directory"]) / shard["file"])] = shard["sha256"]
    require(all(sha(path) == digest for path, digest in files.items()), "Collected migration/parent shards changed")
    if module is not None:
        parent = pinned(Path(plan["parent"]) / "plan.json", plan["parent_plan_sha256"])
        require(ordered.idle_parent(module, plan, parent, state), "Original owner/container still alive")
        live = load(Path(plan["parent"]) / "phase.json")
        require(live.get("parent_checkpoint") == checkpoint and live.get("status") in ("stopped", "failed", "completed"),
                "Original parent advanced beyond captured checkpoint")
        require(len(live.get('attempts', [])) == 1, 'Original parent attempt identity changed')
        latest, _ = module.collect_latest(argparse.Namespace(**parent['options']),
                                          Path(plan['root']), dict(live['attempts'][0]))
        require(latest == checkpoint, 'A newer original commit exists; refusing captured rollback')
        # Rank zero owns the collected set for reassembly; other hosts need only
        # their own shard plus the original pair and shared COMPLETE metadata.
        pair_files = {migration[key]['path']: migration[key]['sha256'] for key in ('adapter', 'training_state')}
        pair_files[str(Path(expanded['directory']) / 'COMPLETE.json')] = expanded['complete_sha256']
        for rank, host in enumerate(plan["options"]["hosts"]):
            shard = manifest['shards'][rank]
            remote_files = dict(pair_files)
            remote_files[str(Path(expanded['directory']) / shard['file'])] = shard['sha256']
            require(module.remote_json(host, HASH_CODE, *remote_files) == remote_files,
                    "Remote expanded migration identity differs")
    return expanded, migration


def authorize(cli):
    plan = read_plan(cli)
    validate_plan(plan)
    markers(plan)
    auth = {"plan_sha256": cli.plan_sha256}
    for key in ("capture", "migration_receipt", "admission"):
        path, digest = getattr(cli, key), getattr(cli, key + "_sha256")
        require(path is not None and digest is not None, "Missing authorization artifact: " + key)
        pinned(path, digest)
        auth[key] = {"path": str(path.resolve()), "sha256": digest}
    validate_authorization(plan, auth)
    exclusive_json(cli.output / "authorization.json", auth)
    print(json.dumps({"authorized": True, "authorization_sha256": sha(cli.output / "authorization.json"),
                      "controller": "separate --wait-only service", "training_started": False}))
    return 0


def phases(plan, checkpoint):
    definitions = (("remaining", 7371, checkpoint["cursor"], 7460, plan["original_selection"], None),
                   ("replay", 7460, 0, 7549, plan["original_selection"], "restart"),
                   ("fix", 7549, 0, 10186, plan["corpus_selection"], "transfer"))
    return [dict(plan, name=name, run_id=plan["run_ids"][index], base_step=base, start_cursor=cursor,
                 target_step=end, target_count=selection["target_count"], selection=selection,
                 window=262144, epoch_action=action)
            for index, (name, base, cursor, end, selection, action) in enumerate(definitions)]


def command(module, plan, args, root, attempt, checkpoint):
    argv = module.trainer_command(args, root, attempt, checkpoint)
    require(argv.count("--transfer-dataset") == 1, "Unexpected baseline trainer flags")
    argv.remove("--transfer-dataset")
    if plan["epoch_action"]:
        argv.append("--restart-dataset-epoch" if plan["epoch_action"] == "restart" else "--transfer-dataset")
    argv[argv.index("--steps") + 1] = str(plan["target_count"] - plan["start_cursor"])
    argv[1] = str(Path(plan["source_directory"]) / "scripts/qwen_exo/launch_spark_pipeline.py")
    separator = argv.index("--")
    argv[separator:separator] = ["--source-directory", plan["source_directory"]]
    # No inherited 7404 witness, no optional arithmetic/precision experiments.
    require(not any(flag in argv for flag in ("--training-first-update-witness", "--training-qsa-topk",
            "--training-qsa-trim-future", "--training-expert-stream", "--training-selective-checkpoint-policy")),
            "Obsolete guard or unapproved optimization inherited")
    flags = list(ordered.FLAGS)
    budget = plan.get("performance_flags", {}).get("training_qsa_cache_mib")
    if budget is not None:
        require(type(budget) is int and 0 <= budget <= 512, "Invalid QSA cache budget")
        flags[flags.index("--training-qsa-cache-mib") + 1] = str(budget)
    return argv + flags


def validate_commit(path, plan, checkpoint, parent):
    manifest = load(path)
    adapted = dict(plan, checkpoint=checkpoint)
    action = plan["epoch_action"]
    if action is None:
        evidence.checkpoint(path, adapted, parent)
        return manifest
    before, after = parent["training"], manifest["training"]
    require({k: v for k, v in before.items() if k not in ordered.TRANSFER_KEYS} ==
            {k: v for k, v in after.items() if k not in ordered.TRANSFER_KEYS}, "Non-dataset training changed")
    selection = plan["selection"]
    expected = {"prepared_sha256": selection["data_sha256"],
                "precomputed_think_sha256": selection["precomputed_think_sha256"],
                "sample_order_sha256": selection["sample_order_sha256"],
                "dataset_transfer": action == "transfer", "restart_dataset_epoch": action == "restart",
                "previous_data_sha256": before["prepared_sha256"], "start_sample_index": 0}
    for key, value in expected.items():
        require(after.get(key) == value, "Epoch binding differs: " + key)
    for key in ("precomputed_think_source_sha256", "precomputed_think_manifest_sha256"):
        expected_value = before.get(key) if action == "restart" else (selection["data_sha256"] if key.endswith("source_sha256") else None)
        require(after.get(key) == expected_value, "Epoch cache provenance changed")
    previous = parent["progress"].get("dataset_epoch", {"index": 0, "lineage": []})
    epoch = after["dataset_epoch"]
    origin = epoch["origin"]
    require(epoch["index"] == (previous["index"] + 1 if action == "restart" else 0)
            and epoch["prepared_sha256"] == selection["data_sha256"] and epoch["start_sample_index"] == 0
            and epoch["lineage"] == [*previous["lineage"], origin]
            and origin["training_state_sha256"] == checkpoint["complete_sha256"]
            and origin["prepared_sha256"] == before["prepared_sha256"]
            and all(origin[key] == parent["progress"][key] for key in
                    ("optimizer_step", "optimizer_session_step", "next_sample_index"))
            and after["parent_training_state"] == origin["training_state"]
            and manifest["progress"]["dataset_epoch"] == epoch, "Epoch origin/Adam lineage changed")
    evidence.checkpoint(path, adapted, dict(parent, training=after))
    return manifest


def phase_probe(plan, checkpoint, parent):
    probe = dict(plan)
    if plan["epoch_action"]:
        probe["expected_" + plan["epoch_action"]] = {
            "old_sha256": parent["training"]["prepared_sha256"],
            "new_sha256": plan["selection"]["data_sha256"], "new_cursor": 0,
            "optimizer_step": checkpoint["optimizer_step"],
            "optimizer_session_step": parent["progress"]["optimizer_session_step"]}
    return probe


def reconcile(module, args, plan, state, attempt):
    latest, summary = module.collect_latest(args, Path(plan["root"]), attempt)
    if latest:
        require(latest["optimizer_step"] == plan["base_step"] + latest["cursor"], "Latest cursor mismatch")
        state.update(parent_checkpoint=latest, optimizer_step=latest["optimizer_step"], phase_cursor=latest["cursor"])
    state["progress_summary"] = summary
    attempt.update(reconciled=True, checkpoint=latest, finished_at=time.time())
    module.atomic(Path(plan["output"]) / "phase.json", state)
    return latest


def monitor_ready(plan, plan_sha):
    directory = Path(plan["output"]) / "monitor"
    require(not (directory / "failure.json").exists(), "Independent monitor failed")
    status = load(directory / "status.json") if (directory / "status.json").exists() else {}
    return (status.get("plan_sha256") == plan_sha and evidence.alive(status.get("observer"))
            and time.time() - status.get("observed_at", 0) < 3600)


def run(cli):
    plan = read_plan(cli)
    validate_plan(plan)
    module = ordered.helper(dict(plan, source_directory=plan['operations_directory']))
    root, output = Path(plan["root"]), cli.output
    with owner_lock(output):
        state = load(output / "phase.json")
        require(state["status"] in ("prepared", "waiting_authorization") and not state["attempts"]
                and not module.alive(state.get("owner")), "Already attempted; no automatic retry")
        state.update(status="waiting_authorization", owner=module.identity(os.getpid()))
        require(state["owner"] is not None, "Durable owner identity required")
        module.atomic(output / "phase.json", state)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: (output / "STOP").touch(exist_ok=True))
        attempt, current, args = None, None, None
        try:
            while not (output / "authorization.json").exists() or not monitor_ready(plan, cli.plan_sha256):
                markers(plan)
                state["updated_at"] = time.time()
                module.atomic(output / "phase.json", state)
                time.sleep(cli.interval)
            auth = load(output / "authorization.json")
            auth_sha = sha(output / "authorization.json")
            validate_plan(plan, module)
            checkpoint, migration = validate_authorization(plan, auth, module)
            markers(plan)
            claims = root / "expanded-continuation-claims"
            claims.mkdir(mode=0o700, exist_ok=True)
            exclusive_json(claims / (plan["parent_plan_sha256"] + ".json"),
                {"output": str(output), "plan_sha256": cli.plan_sha256, "authorization_sha256": auth_sha})
            args = argparse.Namespace(**plan["options"])
            args.initial_adapter = module.container_path(root, migration["adapter"]["path"])
            args.training_state = module.container_path(root, migration["training_state"]["path"])
            args.adapter_sha256, args.state_sha256 = migration["adapter"]["sha256"], migration["training_state"]["sha256"]
            state.update(authorization_sha256=auth_sha, parent_checkpoint=checkpoint,
                         optimizer_step=checkpoint["optimizer_step"], phase_cursor=checkpoint["cursor"])
            watcher = subprocess.Popen([sys.executable, str(Path(plan["operations_directory"]) / ordered.HELPER),
                "--watchdog", str(output), "--owner-json", json.dumps(state["owner"])],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            state["watchdog"] = module.identity(watcher.pid)
            require(state["watchdog"] is not None, "Watchdog missing before launch")
            module.atomic(output / "phase.json", state)
            for current in phases(plan, checkpoint):
                markers(plan)
                require(sha(output / "authorization.json") == auth_sha, "Authorization changed")
                require(monitor_ready(plan, cli.plan_sha256), "Independent monitor unavailable")
                validate_plan(plan, module)
                if current["start_cursor"] == current["target_count"]:
                    state["completed_phases"].append({"name": current["name"], "skipped_empty": True, "checkpoint": checkpoint})
                    module.atomic(output / "phase.json", state)
                    continue
                require(not (root / "runs" / current["run_id"]).exists(), "Run identifier already used")
                attempt = {"run_id": current["run_id"], "name": current["name"], "phase": "replay",
                    "start_cursor": current["start_cursor"], "base_step": current["base_step"],
                    "resume_cursor": current["start_cursor"], "resume_step": checkpoint["optimizer_step"],
                    "window": 262144, "hosts": args.hosts, "selection": current["selection"],
                    "parent_checkpoint": checkpoint, "started_at": time.time()}
                state["attempts"].append(attempt)
                state.pop('observed_progress', None)
                state.update(active_phase=current["name"], phase_cursor=current["start_cursor"],
                             progress_summary={}, status="launching")
                module.atomic(output / "phase.json", state)
                retention = ordered.Retention(module, current, checkpoint, validate=validate_commit)
                original_command, original_atomic = module.trainer_command, module.atomic
                # Save the unwrapped command separately: never recursively wrap it.
                command_module = argparse.Namespace(trainer_command=original_command)
                module.trainer_command = lambda a, r, t, p: command(command_module, current, a, r, t, p)
                def controlled_atomic(path, value):
                    if Path(path) == output / 'phase.json' and value.get('observed_progress'):
                        observed = value['observed_progress']
                        observed['phase_cursor'] = observed['optimizer_step'] - current['base_step']
                    original_atomic(path, value)
                    if Path(path) == output / "phase.json" and value.get("status") == "running":
                        markers(plan)
                        require(monitor_ready(plan, cli.plan_sha256), "Independent monitor lost")
                        step = value.get("progress_summary", {}).get("committed_step", 0)
                        if step:
                            retention.tick(step)
                module.atomic = controlled_atomic
                try:
                    module.supervise(args, root, output, state, attempt)
                finally:
                    module.trainer_command, module.atomic = original_command, original_atomic
                state["shutdown_receipts"] = module.require_stopped(state)
                latest = reconcile(module, args, current, state, attempt)
                require(attempt.get("controller_exit_code") == 0 and latest
                        and latest["optimizer_step"] == current["target_step"]
                        and latest["cursor"] == current["target_count"], "Finite phase incomplete; no retry")
                retention.tick(current["target_step"])
                state.update(status="awaiting_phase_proof", updated_at=time.time())
                module.atomic(output / "phase.json", state)
                proof_path = output / "monitor" / (current["name"] + "-final.json")
                while not proof_path.exists():
                    markers(plan)
                    require(monitor_ready(plan, cli.plan_sha256), "Independent phase verifier lost")
                    time.sleep(cli.interval)
                proof = load(proof_path)
                require(proof.get("state") == "verified_completed" and proof.get("plan_sha256") == cli.plan_sha256
                        and proof.get("run_id") == current["run_id"] and proof.get("checkpoint") == latest,
                        "Independent phase closure differs")
                checkpoint = latest
                state["completed_phases"].append({"name": current["name"], "checkpoint": checkpoint, "proof": pin(proof_path)})
                module.atomic(output / "phase.json", state)
                attempt = None
            state.update(status="completed", completed_at=time.time(), updated_at=time.time())
            module.atomic(output / "phase.json", state)
            return 0
        except BaseException as error:
            state.update(status="reconciling_failure", error_type=type(error).__name__,
                         termination_requested=state.get("controller"))
            module.atomic(output / "phase.json", state)
            module.terminate(state.get("controller"))
            try:
                if attempt is not None:
                    deadline = time.monotonic() + 180
                    while module.alive(state.get("controller")) and time.monotonic() < deadline:
                        try:
                            os.waitpid(state["controller"]["pid"], os.WNOHANG)
                        except ChildProcessError:
                            pass
                        time.sleep(1)
                    require(not module.alive(state.get("controller")), "Controller closure unresolved")
                    state["shutdown_receipts"] = module.require_stopped(state)
                    reconcile(module, args, current, state, attempt)
                state.update(status="failed", failed_at=time.time())
            except BaseException as cleanup_error:
                state.update(status="reconciliation_required", reconciliation_error_type=type(cleanup_error).__name__)
                raise
            finally:
                module.atomic(output / "phase.json", state)
            raise


def observe_phase(plan, checkpoint, state, cli, cache):
    root = Path(plan["root"])
    directory = cli.output / "monitor"
    parent = pinned(Path(checkpoint["directory"]) / "COMPLETE.json", checkpoint["complete_sha256"])
    run_dir = root / "runs" / plan["run_id"]
    final = state["status"] == "awaiting_phase_proof"
    latest_only = plan.get("retention", {}).get("mode") == "latest_only"
    schedule = evidence.schedule(plan, checkpoint["optimizer_step"])
    indices = {step: index for index, step in enumerate(schedule)}
    if latest_only:
        records, _ = evidence.retention_records(run_dir, dict(plan, checkpoint=checkpoint),
            checkpoint["optimizer_step"], lambda path: validate_commit(path, plan, checkpoint, parent), final=final)
        require(records[:len(cache)] == cache, "Previously observed commit ledger changed")
        cache[:] = records
    else:
        for step in schedule[len(cache):]:
            path = run_dir / f"step-{step:06d}" / "COMPLETE.json"
            if not path.exists():
                break
            validate_commit(path, plan, checkpoint, parent)
            cache.append({"step": step, "sha256": sha(path)})
    first_path = directory / (plan["name"] + "-first-update.json")
    proof_step = checkpoint["optimizer_step"] + 1 if cache and not first_path.exists() else (plan["target_step"] if final else None)
    probe_plan = phase_probe(plan, checkpoint, parent)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: evidence.rank_probe(item[1], item[0], probe_plan,
            root, cli.probe_timeout, proof_step), enumerate(plan["options"]["hosts"])))
    for result in results:
        require(result["failure"] is None, "Rank failure evidence exists")
        for commit in result["events"]["committed"]:
            require(commit["step"] in indices, "Unexpected durable step")
            index = indices[commit["step"]]
            if index >= len(cache):
                if latest_only:
                    require(evidence.retention_commit(run_dir, dict(plan, checkpoint=checkpoint),
                            commit["step"]) == commit, "Owner commit changed")
                else:
                    path = run_dir / f'step-{commit["step"]:06d}' / "COMPLETE.json"
                    validate_commit(path, plan, checkpoint, parent)
                    require(sha(path) == commit["sha256"], "Owner commit changed")
            else:
                require(index >= 0 and cache[index] == commit, "Owner commit digest mismatch")
    if proof_step is not None:
        path = run_dir / f"step-{proof_step:06d}" / "COMPLETE.json"
        manifest = validate_commit(path, plan, checkpoint, parent)
        owners = [evidence.verify_owner(result, manifest, rank) for rank, result in enumerate(results)]
        require(all(r["events"]["ready"] is not None for r in results), "Missing owner ready evidence")
        proof = {"plan_sha256": cli.plan_sha256, "run_id": plan["run_id"], "owners": owners,
                 "complete_sha256": sha(path), "update": results[0]["events"]["first_update"],
                 "optimizer_session_step": manifest["progress"]["optimizer_session_step"]}
        if not first_path.exists():
            require(proof["update"] is not None, "Missing actual first update")
            evidence.atomic(first_path, dict(proof, schema="spark-expanded-first-update-v1"))
            return
    if final:
        require([c["step"] for c in cache] == schedule, "Missing phase commits")
        if not latest_only:
            for commit in cache:
                require(sha(run_dir / f'step-{commit["step"]:06d}' / "COMPLETE.json") == commit["sha256"], "Commit ledger mutated")
        for result in results:
            events = result["events"]
            require(events["completed"] and events["verified"] == list(range(plan["start_cursor"], plan["target_count"]))
                    and events["committed"] == cache, "Owner phase not complete")
        latest = state["parent_checkpoint"]
        require(latest["optimizer_step"] == plan["target_step"] and latest["cursor"] == plan["target_count"]
                and latest["complete_sha256"] == cache[-1]["sha256"]
                and state["attempts"][-1].get("controller_exit_code") == 0
                and len(state.get("shutdown_receipts", [])) == 4, "Controller closure differs from owner proof")
        evidence.atomic(directory / (plan["name"] + "-final.json"), dict(proof,
            state="verified_completed", checkpoint=latest, commits=cache, all_new_updates_verified=True))


def monitor(cli):
    plan = read_plan(cli)
    validate_plan(plan)
    directory = cli.output / "monitor"
    directory.mkdir(mode=0o700, exist_ok=True)
    with owner_lock(directory):
        require(not any((directory / name).exists() for name in ("final.json", "failure.json")), "Terminal monitor cannot restart")
        status = {"schema": "spark-expanded-observer-v1", "plan_sha256": cli.plan_sha256,
                  "observer": evidence.identity(os.getpid())}
        caches = {}
        auth_sha = None
        try:
            while True:
                require(sha(cli.output / "plan.json") == cli.plan_sha256, "Monitor plan changed")
                markers(plan)
                state = load(cli.output / "phase.json")
                require(state["plan_sha256"] == cli.plan_sha256 and state["status"] not in
                        ("failed", "stopped", "reconciling_failure", "reconciliation_required"), "Controller failure")
                status.update(observed_at=time.time(), state=state["status"], active_phase=state.get("active_phase"))
                evidence.atomic(directory / "status.json", status)
                if (cli.output / "authorization.json").exists():
                    if auth_sha is None:
                        auth_sha = sha(cli.output / "authorization.json")
                        initial, _ = validate_authorization(plan, load(cli.output / "authorization.json"))
                        scheduled = {item["name"]: item for item in phases(plan, initial)}
                    require(sha(cli.output / "authorization.json") == auth_sha, "Monitor authorization changed")
                if state.get("attempts"):
                    require(auth_sha == state.get("authorization_sha256"), "Controller authorization binding differs")
                    names = [attempt["name"] for attempt in state["attempts"]]
                    expected = [name for name, item in scheduled.items() if item["start_cursor"] < item["target_count"]]
                    require(names == expected[:len(names)] and len(names) <= len(expected), "Repeated/reordered phase")
                    attempt = state["attempts"][-1]
                    current = scheduled[attempt["name"]]
                    require(attempt["run_id"] == current["run_id"] and attempt["selection"] == current["selection"]
                            and attempt["start_cursor"] == current["start_cursor"]
                            and attempt["base_step"] == current["base_step"], "Attempt bounds/order changed")
                    predecessor = initial
                    for completed in state['completed_phases']:
                        if completed['name'] == current['name']:
                            break
                        predecessor = completed['checkpoint']
                    require(attempt['parent_checkpoint'] == predecessor,
                            'Phase skipped the latest independently verified predecessor')
                    if state["status"] not in ("completed", "launching"):
                        require(evidence.alive(state.get("owner")), "Controller owner disappeared")
                        if not (directory / (current['name'] + '-final.json')).exists():
                            observe_phase(current, attempt["parent_checkpoint"], state, cli,
                                          caches.setdefault(current["name"], []))
                if state["status"] == "completed":
                    require([item["name"] for item in state["completed_phases"]] == ["remaining", "replay", "fix"]
                            and state["optimizer_step"] == 10186 and state["phase_cursor"] == 2637,
                            "Final three-phase endpoint differs")
                    for completed in state["completed_phases"]:
                        if not completed.get("skipped_empty"):
                            proof = resolve_pin(completed["proof"])
                            require(proof["state"] == "verified_completed" and proof["checkpoint"] == completed["checkpoint"],
                                    "Final phase proof changed")
                    evidence.atomic(directory / "final.json", dict(status, state="verified_completed",
                        all_new_updates_verified=True, phases=state["completed_phases"]))
                    return 0
                time.sleep(cli.interval)
        except BaseException as error:
            evidence.atomic(directory / "failure.json", dict(status, state="failed", error_type=type(error).__name__))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare-only", "authorize-run", "wait-only", "monitor"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan-sha256")
    for name in ("root", "parent", "dataset-receipt", "source-directory", "source-manifest",
                 "capture", "migration-receipt", "admission", "host-profile", "operations-manifest"):
        parser.add_argument("--" + name, type=Path)
    for name in ("parent-plan", "dataset-receipt", "source-manifest", "capture", "migration-receipt", "admission",
                 "operations-manifest", "cleanup-launcher"):
        parser.add_argument("--" + name + "-sha256")
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--probe-timeout", type=int, default=1800)
    cli = parser.parse_args()
    cli.output = cli.output.resolve()
    require(cli.interval > 0 and cli.probe_timeout > 0, "Positive monitor intervals required")
    if cli.prepare_only:
        for name in ("root", "parent", "dataset_receipt", "source_directory", "source_manifest", "host_profile", "operations_manifest"):
            require(getattr(cli, name) is not None, "Missing prepare option: " + name)
            setattr(cli, name, getattr(cli, name).resolve())
        return prepare(cli)
    require(cli.plan_sha256 is not None, "Explicit plan pin required")
    if cli.authorize_run:
        return authorize(cli)
    return monitor(cli) if cli.monitor else run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
