"""Append a SHA-bound ordered supplied corpus once after a successful Spark parent.

Preparation never launches, prunes or changes the parent. Authorization waits
without a deadline and is restartable only before the durable launch claim.
The separate --monitor process records real owner/Adam/transfer evidence.
Retention is scoped to this new run. Legacy policy preserves full COMPLETE
metadata, first/recent/milestone/final payloads; explicit latest_only retains two
full states and compact durable prune/loss receipts. No resume fallback.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from resume_spark_truncated_replay import HEX, event, load, owner_lock, require, sha
import monitor_spark_replay as evidence

SCHEMA = "spark-ordered-corpus-queue-v1"
HELPER = "scripts/qwen_exo/run_spark_continuation.py"
FLAGS = ["--training-qsa-cache-mib", "192", "--training-qsa-reuse-kv"]
TRANSFER_KEYS = {"prepared_data", "prepared_sha256", "precomputed_think_sha256",
                 "precomputed_think_source_sha256", "precomputed_think_manifest_sha256",
                 "sample_order_sha256", "dataset_transfer", "restart_dataset_epoch",
                 "previous_data_sha256", "start_sample_index", "dataset_epoch", "parent_training_state"}


def artifact(path, digest):
    require(isinstance(digest, str) and HEX.fullmatch(digest) and sha(path) == digest,
            "Immutable artifact digest mismatch")
    return load(path)


def helper(plan):
    path = Path(plan["source_directory"]) / HELPER
    spec = importlib.util.spec_from_file_location("ordered_corpus_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_receipt(receipt, root):
    require(receipt.get("schema") == "native-ordered-supplied-corpus-v1"
            and receipt.get("supervision") == "think_and_answer"
            and receipt.get("context_limit") == 262144, "Wrong supplied-corpus contract")
    profile = receipt.get("profile_binding", {})
    require(set(profile) == {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
            and all(isinstance(value, str) and HEX.fullmatch(value) for value in profile.values()),
            "Incomplete profile tokenizer binding")
    selection = receipt["selection"]
    count = selection["target_count"]
    lengths = selection["actual_token_lengths"]
    require(type(count) is int and count > 0 and len(lengths) == count
            and all(type(n) is int and 0 < n <= 262144 for n in lengths)
            and selection["min_actual_tokens"] == min(lengths)
            and selection["max_actual_tokens"] == max(lengths)
            and selection["context_limit"] == 262144, "Unaccounted/overlength corpus target")
    for name in ("data", "precomputed_think", "sample_order"):
        path = Path(selection[name])
        require(path.is_absolute() and path.resolve().is_relative_to(root), "Dataset outside mounted root")
        require(sha(path) == selection[name + "_sha256"], "Prepared corpus bytes changed")
    order = load(selection["sample_order"])
    require(order.get("schema") == "native-pipeline-sample-order-v1"
            and order.get("prepared_sha256") == selection["data_sha256"]
            and order.get("indices") == list(range(count))
            and len(order.get("sample_hashes", [])) == count
            and len(set(order["sample_hashes"])) == count
            and all(isinstance(h, str) and HEX.fullmatch(h) for h in order["sample_hashes"]),
            "Corpus order must be a unique, complete physical-order pass")
    cursor = 0
    previous = None
    for index, trajectory in enumerate(receipt["trajectories"]):
        position = (trajectory["source_file"], trajectory["source_line"])
        require(trajectory["trajectory_index"] == index and trajectory["start_index"] == cursor
                and trajectory["end_index"] > cursor
                and trajectory["assistant_targets"] == trajectory["accepted_targets"]
                == trajectory["end_index"] - cursor
                and (previous is None or position > previous), "Trajectory boundaries/order incomplete")
        cursor, previous = trajectory["end_index"], position
    require(cursor == count, "Corpus contains unaccounted assistant targets")
    return selection


def validate_sources(plan, module=None):
    parent = artifact(Path(plan["parent"]) / "plan.json", plan["parent_plan_sha256"])
    change = parent["transition"]
    require(parent["target_step"] == 7460 and parent["target_count"] == 89
            and parent["window"] == 262144 and parent.get("capacity_fallback") is False
            and change["decision"] == "guarded_backward"
            and len(change["trainer_arguments"]) == 7 and change["trainer_arguments"][:3] == FLAGS
            and change["trainer_arguments"][3] == "--training-first-update-witness"
            and change["trainer_arguments"][5] == "--training-first-update-witness-sha256",
            "Parent is not the approved accelerated 7460 endpoint")
    require(Path(parent["options"]["root"]).resolve() == Path(plan["root"])
            and len(parent["options"]["hosts"]) == 4
            and len(set(parent["options"]["hosts"])) == 4,
            "Original root/owner topology differs")
    production = artifact(change["source_manifest"], change["source_manifest_sha256"])
    snapshot = artifact(plan["source_manifest"], plan["source_manifest_sha256"])
    source = Path(plan["source_directory"])
    require(source.is_absolute() and source.resolve().is_relative_to(Path(plan["root"])),
            "Source snapshot outside mounted root")
    require(all(snapshot["files"].get(name) == digest for name, digest in production["files"].items()),
            "Snapshot changes accepted production source")
    for name, digest in snapshot["files"].items():
        target = source / name
        require(not Path(name).is_absolute() and target.resolve().is_relative_to(source.resolve())
                and HEX.fullmatch(digest) and sha(target) == digest, "Snapshot file identity changed")
    acceptance = artifact(plan["acceptance_reference"], plan["acceptance_reference_sha256"])
    require(acceptance.get("schema") == "spark-ordered-corpus-acceptance-v1"
            and acceptance.get("parent_plan_sha256") == plan["parent_plan_sha256"]
            and acceptance.get("source_manifest_sha256") == change["source_manifest_sha256"],
            "Acceptance source/parent mismatch")
    guards = acceptance["first_guard_receipts"]
    require(len(guards) == 4, "All four actual production guards required")
    for rank, item in enumerate(guards):
        guard = artifact(item["path"], item["sha256"])
        require(guard.get("schema") == "native-pipeline-first-update-guard-v1"
                and guard.get("status") == "passed" and guard.get("rank") == rank
                and guard.get("witness_sha256") == change["trainer_arguments"][-1]
                and guard.get("parent_complete_sha256") == parent["checkpoint"]["complete_sha256"]
                and len(guard.get("ranks", [])) == 4,
                "Actual production first-update acceptance missing")
        require(all(item.get("rank") == i and item.get("comparison") == "exact"
                    and item.get("optimizer_step") == parent["checkpoint"]["optimizer_step"] + 1
                    and item.get("witness_sha256") == guard["witness_sha256"]
                    for i, item in enumerate(guard["ranks"])), "Production guard rank proof differs")
    receipt = artifact(plan["dataset_receipt"], plan["dataset_receipt_sha256"])
    selection = validate_receipt(receipt, Path(plan["root"]))
    require(selection == plan["selection"] and receipt["profile_binding"] == plan["profile_binding"],
            "Prepared corpus selection/profile changed")
    require(plan["options"] == dict(parent["options"], output=plan["output"]),
            "Original optimizer/model/execution options changed")
    if module is not None:
        code = '''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); files=json.loads(sys.argv[2]); ok=True
for name,digest in files.items():
 p=root/name
 if not p.resolve().is_relative_to(root.resolve()): raise ValueError('source escape')
 with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 ok=ok and actual==digest
print(json.dumps({'verified':ok}))'''
        for host in plan["options"]["hosts"]:
            require(module.remote_json(host, code, source, json.dumps(snapshot["files"])) == {"verified": True},
                    "Remote source snapshot mismatch")
    return parent, receipt


def check_markers(plan):
    for directory in (Path(plan["output"]), Path(plan["parent"]), Path(plan["root"])):
        require(not any((directory / name).exists() for name in ("STOP", "NO_REPLAY")),
                "Explicit STOP/NO_REPLAY marker prevents ordered continuation")


def prepare(cli):
    parent = artifact(cli.parent / "plan.json", cli.parent_plan_sha256)
    receipt = artifact(cli.dataset_receipt, cli.dataset_receipt_sha256)
    selection = validate_receipt(receipt, cli.root)
    require(cli.output.is_relative_to(cli.root)
            and not cli.output.is_relative_to(cli.parent) and not cli.parent.is_relative_to(cli.output)
            and not cli.output.is_relative_to(cli.source_directory)
            and not cli.source_directory.is_relative_to(cli.output),
            "Output must be a fresh mounted sibling, not overlap parent/source")
    require(cli.retention_latest >= 10 and cli.retention_every > 0, "Unsafe retention configuration")
    plan = {"schema": SCHEMA, "root": str(cli.root), "output": str(cli.output),
            "parent": str(cli.parent), "parent_plan_sha256": cli.parent_plan_sha256,
            "dataset_receipt": str(cli.dataset_receipt), "dataset_receipt_sha256": cli.dataset_receipt_sha256,
            "source_directory": str(cli.source_directory), "source_manifest": str(cli.source_manifest),
            "source_manifest_sha256": cli.source_manifest_sha256,
            "acceptance_reference": str(cli.acceptance_reference),
            "acceptance_reference_sha256": cli.acceptance_reference_sha256,
            "runner_sha256": sha(__file__), "monitor_sha256": sha(evidence.__file__),
            "selection": selection, "profile_binding": receipt["profile_binding"],
            "options": dict(parent["options"], output=str(cli.output)),
            "run_id": "ordered-corpus-" + uuid.uuid4().hex[:12], "base_step": 7460,
            "start_cursor": 0, "target_count": selection["target_count"],
            "target_step": 7460 + selection["target_count"], "window": 262144,
            "dataset_transfer": True, "passes": 1, "capacity_fallback": False,
            "retention": {"latest": cli.retention_latest, "every": cli.retention_every}}
    check_markers(plan)
    validate_sources(plan)
    module = helper(plan)
    cli.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with owner_lock(cli.output):
        module.atomic(cli.output / "plan.json", plan)
        digest = sha(cli.output / "plan.json")
        module.atomic(cli.output / "phase.json", {"status": "prepared", "phase": "replay",
            "root": str(cli.root), "hosts": plan["options"]["hosts"], "plan_sha256": digest,
            "attempts": [], "owner": None, "controller": None, "phase_cursor": 0,
            "optimizer_step": 7460, "updated_at": time.time()})
        event(cli.output, "prepared", plan_sha256=digest, training_started=False)
    print(json.dumps({"prepared": True, "plan_sha256": digest, "target_count": plan["target_count"],
                      "target_step": plan["target_step"], "training_started": False}))
    return 0


def read_plan(cli):
    plan = artifact(cli.output / "plan.json", cli.plan_sha256)
    require(plan.get("schema") == SCHEMA and plan["output"] == str(cli.output)
            and plan["runner_sha256"] == sha(__file__) and plan["monitor_sha256"] == sha(evidence.__file__),
            "Queue code/plan identity changed")
    return plan


def idle_parent(module, plan, parent, state):
    identities = [state.get(k) for k in ("owner", "controller", "watchdog")]
    for attempt in state.get("attempts", []):
        identities += [attempt.get("controller"), *attempt.get("local_child_identities", [])]
    if any(module.alive(item) for item in identities):
        return False
    code = '''import json,subprocess,sys
p=subprocess.run(['docker','ps','--filter','name='+sys.argv[1],'--format','{{.Names}}'],capture_output=True,text=True)
if p.returncode: raise RuntimeError('container observation failed')
print(json.dumps({'idle':not p.stdout.strip()}))'''
    for rank, host in enumerate(plan["options"]["hosts"]):
        if module.remote_json(host, code, f'qwen250k-{parent["run_id"]}-r{rank}') != {"idle": True}:
            return False
    return True


def parent_monitor_ready(plan, parent):
    directory = Path(plan["parent"]) / "monitor"
    require(not (directory / "failure.json").exists(), "Parent independent monitor failed")
    path = directory / "final.json"
    if not path.exists():
        return False
    final = load(path)
    require(final.get("state") == "verified_completed" and final.get("all_new_updates_verified") is True
            and final.get("plan_sha256") == plan["parent_plan_sha256"]
            and final.get("run_id") == parent["run_id"]
            and final.get("latest_committed_step") == 7460 and final.get("logical_cursor") == 89
            and len(final.get("owners", [])) == 4
            and all(owner.get("rank") == rank and owner.get("metadata_verified") is True
                    for rank, owner in enumerate(final["owners"])),
            "Parent independent final evidence differs")
    return True


def parent_endpoint(module, plan, parent, state):
    require(state.get("status") == "completed" and state.get("plan_sha256") == plan["parent_plan_sha256"]
            and state.get("optimizer_step") == 7460 and state.get("phase_cursor") == 89
            and len(state.get("attempts", [])) == 1, "Parent did not successfully finish exactly 7460")
    attempt = state["attempts"][0]
    require(attempt.get("run_id") == parent["run_id"] and attempt.get("controller_exit_code") == 0
            and attempt["selection"] == parent["selection"] and attempt["base_step"] == parent["base_step"],
            "Parent final attempt differs")
    require(parent_monitor_ready(plan, parent), "Parent independent verification not finished")
    final_path = Path(plan["parent"]) / "monitor/final.json"
    final_sha = sha(final_path)
    final = load(final_path)
    args = argparse.Namespace(**parent["options"])
    checkpoint, _ = module.collect_latest(args, Path(plan["root"]), dict(attempt))
    require(checkpoint == state.get("parent_checkpoint") and checkpoint["optimizer_step"] == 7460
            and checkpoint["cursor"] == 89, "Parent latest all-owner checkpoint mismatch")
    require(sha(final_path) == final_sha and final["commits"][-1] == {
        "step": 7460, "sha256": checkpoint["complete_sha256"]}, "Parent final digest differs from collected owners")
    return checkpoint


def configure_command(module, plan):
    original = module.trainer_command
    def command(args, root, attempt, parent):
        require(attempt["selection"] == plan["selection"] and parent["optimizer_step"] == 7460,
                "Transfer parent/selection changed")
        argv = original(args, root, attempt, parent)
        require(argv.count("--transfer-dataset") == 1 and argv[argv.index("--steps") + 1] == str(plan["target_count"]),
                "Trainer transfer/step contract changed")
        source = Path(plan["source_directory"])
        argv[1] = str(source / "scripts/qwen_exo/launch_spark_pipeline.py")
        separator = argv.index("--")
        argv[separator:separator] = ["--source-directory", str(source)]
        return argv + FLAGS
    module.trainer_command = command


def transferred_training(parent, manifest, plan, checkpoint):
    before, after = parent["training"], manifest["training"]
    require({k: v for k, v in before.items() if k not in TRANSFER_KEYS} ==
            {k: v for k, v in after.items() if k not in TRANSFER_KEYS}, "Non-dataset training contract changed")
    selection = plan["selection"]
    for key, expected in {"prepared_sha256": selection["data_sha256"],
                          "precomputed_think_sha256": selection["precomputed_think_sha256"],
                          "precomputed_think_source_sha256": selection["data_sha256"],
                          "precomputed_think_manifest_sha256": None,
                          "sample_order_sha256": selection["sample_order_sha256"],
                          "dataset_transfer": True, "restart_dataset_epoch": False,
                          "previous_data_sha256": before["prepared_sha256"], "start_sample_index": 0}.items():
        require(after.get(key) == expected, "Transferred training binding mismatch: " + key)
    epoch = after["dataset_epoch"]
    origin = epoch["origin"]
    require(epoch["prepared_sha256"] == selection["data_sha256"] and epoch["index"] == 0
            and epoch["start_sample_index"] == 0
            and epoch["lineage"] == [*before.get("dataset_epoch", {}).get("lineage", []), origin]
            and origin["training_state_sha256"] == checkpoint["complete_sha256"]
            and origin["prepared_sha256"] == before["prepared_sha256"]
            and all(origin[k] == parent["progress"][k] for k in
                    ("optimizer_step", "optimizer_session_step", "next_sample_index"))
            and after["parent_training_state"] == origin["training_state"]
            and manifest["progress"]["dataset_epoch"] == epoch,
            "Dataset epoch lost exact parent/Adam lineage")


def validate_commit(path, plan, checkpoint, parent):
    manifest = load(path)
    adapted = dict(plan, checkpoint=checkpoint)
    transferred_training(parent, manifest, plan, checkpoint)
    # Reuse all existing structural/Adam/ownership checks; dataset-only fields
    # have just been checked explicitly instead of pretending training is equal.
    evidence.checkpoint(path, adapted, dict(parent, training=manifest["training"]))
    return manifest


def protected_steps(steps, base, latest, every, final):
    return set(steps[-latest:]) | {base + 1, final} | {s for s in steps if (s - base) % every == 0}


RETENTION_CODE = '''import hashlib,json,pathlib,sys
run=pathlib.Path(sys.argv[1]); name=sys.argv[2]; expected=json.loads(sys.argv[3]); newest=json.loads(sys.argv[4])
if run.is_symlink() or run.resolve()!=run or not name.startswith('step-'): raise ValueError('unsafe run')
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=run/name; complete=p/'COMPLETE.json'
if p.is_symlink() or p.parent!=run or p.resolve()!=p or digest(complete)!=expected['complete_sha256']: raise ValueError('commit changed')
n=run/newest['directory']
if n.is_symlink() or digest(n/'COMPLETE.json')!=newest['complete_sha256']: raise ValueError('newer commit changed')
owner=n/newest['owner']['file']
if owner.is_symlink() or owner.stat().st_size!=newest['owner']['bytes'] or digest(owner)!=newest['owner']['sha256']: raise ValueError('newer owner missing')
manifest=json.loads(complete.read_text()); removed=[]
if manifest['progress']['optimizer_step']>=newest['step']: raise ValueError('not older')
for shard in expected['shards']:
 if shard not in manifest['shards']: raise ValueError('unbound shard')
 target=p/shard['file']
 if target.is_symlink() or target.parent!=p: raise ValueError('unsafe shard')
 if not target.exists(): continue
 if target.stat().st_size!=shard['bytes'] or digest(target)!=shard['sha256']: raise ValueError('old shard changed')
 target.unlink(); removed.append(shard['file'])
print(json.dumps({'removed':removed,'complete_preserved':True}))'''


LATEST_RETENTION_CODE = '''import hashlib,json,os,pathlib,sys
run=pathlib.Path(sys.argv[1]); journal=pathlib.Path(sys.argv[2]); expected=sys.argv[3]; rank=int(sys.argv[4])
def require(ok,msg):
 if not ok: raise ValueError(msg)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_bounded(p,limit):
 with p.open('rb') as f:raw=f.read(limit+1)
 require(len(raw)<=limit, 'oversized metadata')
 return json.loads(raw)
require(not run.is_symlink() and run.resolve()==run, 'unsafe run')
require(journal.parent==run/'retention-prunes' and not journal.parent.is_symlink() and not journal.is_symlink() and digest(journal)==expected, 'unbound intent')
intent=load_bounded(journal,1048576); step=intent['step']
require(intent['schema']=='spark-latest-only-prune-v1' and intent['policy']=={'mode':'latest_only','latest':2} and intent['run_id']==run.name and journal.name==f'step-{step:06d}.json', 'invalid intent')
interval=intent.get('interval',1)
require(type(interval) is int and interval in (1,5) and len(intent['protected'])==2, 'invalid protected pair')
first,last=[v['step'] for v in intent['protected']]
require(last-first==interval or (last==intent.get('target_step') and 0<last-first<interval), 'invalid protected pair')
for proof in intent['protected']:
 require(step<proof['step'], 'not older')
 n=run/f"step-{proof['step']:06d}"; complete=n/'COMPLETE.json'
 require(not n.is_symlink() and not complete.is_symlink() and digest(complete)==proof['sha256'], 'newer commit changed')
 manifest=load_bounded(complete,512*1024*1024); owner=manifest['shards'][rank]
 require(owner['rank']==rank and owner['file']==f'rank-{rank:05d}.pt', 'unsafe newer owner')
 p=n/owner['file']
 require(not p.is_symlink() and p.stat().st_size==owner['bytes'] and digest(p)==owner['sha256'], 'newer owner missing')
p=run/f'step-{step:06d}'; complete=p/'COMPLETE.json'
require(not p.is_symlink() and p.resolve()==p and not complete.is_symlink(), 'unsafe old checkpoint')
if complete.exists(): require(digest(complete)==intent['complete_sha256'], 'old commit changed')
require(len(intent['shards'])==4, 'missing old owners')
targets=[]
for i,shard in enumerate(intent['shards']):
 require(shard['rank']==i and shard['file']==f'rank-{i:05d}.pt', 'unsafe old owner')
 target=p/shard['file']; require(not target.is_symlink(), 'unsafe shard')
 if target.exists():
  require(target.stat().st_size==shard['bytes'] and digest(target)==shard['sha256'], 'old shard changed')
  targets.append(target)
for target in targets: target.unlink()
complete.unlink(missing_ok=True)
if p.exists():
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try: os.fsync(fd)
 finally: os.close(fd)
print(json.dumps({'complete_removed':True,'intent_sha256':expected,'rank':rank}))'''


def committed_loss(run, plan, step, digest):
    """Preserve the real committed scalar update, never derive loss from a label."""
    update = None
    with (run / "rank-00" / "events.jsonl").open("rb") as stream:
        while True:
            raw = stream.readline(evidence.MAX_EVENT + 1)
            if not raw:
                break
            require(len(raw) <= evidence.MAX_EVENT, "Oversized training event")
            if not raw.endswith(b"\n"):
                break
            item = json.loads(raw)
            if item.get("event") == "step_verified" and item.get("sample_index") == step - plan["base_step"] - 1:
                update = {k: item[k] for k in ("sample_index", "loss", "gradient_norm_before_clip", "seconds",
                          "full_backward", "optimizer_update_performed")}
                update["optimizer_step"] = step
            if item.get("event") == "checkpoint_committed" and item.get("optimizer_step") == step:
                require(update is not None and item.get("complete_sha256") == digest,
                        "Pruned commit lacks matching update event")
                require(update["full_backward"] is True and update["optimizer_update_performed"] is True,
                        "Pruned update lacks full backward/Adam proof")
                return update
    raise ValueError("Pruned commit missing durable loss/commit events")


def first_proof_ready(plan, digest, shards):
    directory = Path(plan["output"]) / "monitor"
    paths = [directory / "fix-first-update.json", directory / "first-finite.json"]
    if not all(path.is_file() for path in paths):
        return False
    proof, finite = [evidence.load(path) for path in paths]
    plan_sha = sha(Path(plan["output"]) / "plan.json")
    require(proof.get("schema") == "spark-expanded-first-update-v1" and proof.get("run_id") == plan["run_id"],
            "First-update observer proof mismatch")
    require(all(item.get("plan_sha256") == plan_sha and item.get("complete_sha256") == digest
                and len(item.get("owners", [])) == 4 for item in (proof, finite)),
            "First-update proof lacks plan/commit/all-owner binding")
    require(all(owner.get("metadata_verified") is True for owner in proof["owners"])
            and all(owner.get("finite") is True for owner in finite["owners"])
            and finite.get("discarded_updates") == 0, "First-update finite/metadata proof incomplete")
    require(all(owner.get("rank") == rank and owner.get("sha256") == shards[rank]["sha256"]
                and owner.get("bytes") == shards[rank]["bytes"] for rank, owner in enumerate(proof["owners"]))
            and all(owner.get("sha256") == shards[rank]["sha256"] for rank, owner in enumerate(finite["owners"])),
            "First-update owner receipts differ from committed shards")
    return True


class Retention:
    def __init__(self, module, plan, checkpoint, validate=validate_commit):
        self.validate = validate
        self.module, self.plan, self.checkpoint = module, plan, checkpoint
        self.parent = load(Path(checkpoint["directory"]) / "COMPLETE.json")
        require(plan.get("retention", {}).get("mode") in (None, "latest_only"), "Unknown retention policy")
        if plan.get("retention", {}).get("mode") == "latest_only":
            require(plan["retention"] == {"mode": "latest_only", "latest": 2}, "Unsafe latest-only policy")
        self.base_step = checkpoint['optimizer_step']
        self.last_step = self.base_step
        self.pruned_through = self.base_step

    def tick(self, step):
        if step <= self.base_step:
            return
        if self.plan["retention"].get("mode") == "latest_only":
            self.latest_only(step)
            return
        if step <= self.last_step:
            return
        plan, module = self.plan, self.module
        run = Path(plan["root"]) / "runs" / plan["run_id"]
        for new_step in range(self.last_step + 1, step + 1):
            require((run / f"step-{new_step:06d}" / "COMPLETE.json").is_file(),
                    "Retention refuses missing new commit metadata")
        newest_path = run / f"step-{step:06d}" / "COMPLETE.json"
        newest = self.validate(newest_path, plan, self.checkpoint, self.parent)
        newest_sha = sha(newest_path)
        # Verify every owner BEFORE deleting even one old payload, without
        # collecting four full payload copies on the coordinator each update.
        code = '''import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1])
with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'bytes':p.stat().st_size,'sha256':h}))'''
        for host, shard in zip(plan["options"]["hosts"], newest["shards"]):
            require(module.remote_json(host, code, newest_path.parent / shard["file"]) ==
                    {k: shard[k] for k in ("bytes", "sha256")}, "Retention newer all-owner proof failed")
            # Distributed publication keeps COMPLETE on rank zero only. Copy
            # its immutable metadata (never tensors) before per-host deletion.
            module.push_named(host, newest_path)
        cutoff = step - plan["retention"]["latest"]
        for old_step in range(self.pruned_through + 1, cutoff + 1):
            if (old_step == self.base_step + 1 or old_step == plan["target_step"]
                    or (old_step - self.base_step) % plan["retention"]["every"] == 0):
                continue
            path = run / f"step-{old_step:06d}" / "COMPLETE.json"
            old = self.validate(path, plan, self.checkpoint, self.parent)
            expected = {"complete_sha256": sha(path), "shards": old["shards"]}
            for rank, host in enumerate(plan["options"]["hosts"]):
                module.push_named(host, path)
                proof = {"directory": newest_path.parent.name, "complete_sha256": newest_sha,
                         "step": step, "owner": newest["shards"][rank]}
                result = module.remote_json(host, RETENTION_CODE, run, path.parent.name,
                                            json.dumps(expected), json.dumps(proof))
                require(result.get("complete_preserved") is True, "Retention receipt missing")
                event(Path(plan["output"]), "retention_pruned", step=old_step, rank=rank,
                      newer_step=step, newer_complete_sha256=newest_sha, **result)
        self.pruned_through = max(self.pruned_through, cutoff)
        self.last_step = step

    def latest_only(self, step):
        plan, module = self.plan, self.module
        run = Path(plan["root"]) / "runs" / plan["run_id"]
        require(run.parent == Path(plan["root"]) / "runs" and run.name == plan["run_id"]
                and run.name not in ("", ".", ".."), "Retention refuses unsafe run identifier")
        adapted = dict(plan, checkpoint=self.checkpoint)
        require(type(step) is int and self.base_step < step <= plan["target_step"], "Invalid retention step")
        records, _ = evidence.retention_records(run, adapted, self.base_step,
            lambda path: self.validate(path, plan, self.checkpoint, self.parent))
        by_step = {record["step"]: record for record in records}
        require(step in by_step, "Retention latest checkpoint missing")
        observed = [entry for entry in records if entry["step"] <= step]
        if len(observed) < 3:
            return
        # Validate both full protected states and every owner before publishing
        # any deletion authority. Missing/corrupt latest is never a prune receipt.
        protected = observed[-2:]
        code = '''import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1])
if p.is_symlink(): raise ValueError('unsafe owner')
with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
print(json.dumps({'bytes':p.stat().st_size,'sha256':h}))'''
        for proof in protected:
            path = run / f'step-{proof["step"]:06d}' / "COMPLETE.json"
            manifest = self.validate(path, plan, self.checkpoint, self.parent)
            require(sha(path) == proof["sha256"], "Protected commit changed")
            for host, shard in zip(plan["options"]["hosts"], manifest["shards"]):
                require(module.remote_json(host, code, path.parent / shard["file"]) ==
                        {k: shard[k] for k in ("bytes", "sha256")}, "Retention newer all-owner proof failed")
            for host in plan["options"]["hosts"]:
                module.push_named(host, path)
        journals = run / "retention-prunes"
        journals.mkdir(exist_ok=True)
        fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        for entry in observed[:-2]:
            old_step = entry["step"]
            path = run / f"step-{old_step:06d}" / "COMPLETE.json"
            journal = journals / f"step-{old_step:06d}.json"
            done = journal.with_suffix(".done.json")
            if journal.exists():
                intent = evidence.prune_intent(journal, run, adapted, self.base_step)
                if done.exists():
                    require(not path.exists(), "Completed prune metadata reappeared")
                    continue
            else:
                old = self.validate(path, plan, self.checkpoint, self.parent)
                digest = sha(path)
                if old_step == self.base_step + 1 and not first_proof_ready(plan, digest, old["shards"]):
                    return  # Observer must finish metadata AND finite-owner proof first.
                intent = {"schema": evidence.PRUNE_SCHEMA, "run_id": run.name,
                    "parent_complete_sha256": self.checkpoint["complete_sha256"],
                    "policy": plan["retention"], "step": old_step, "complete_sha256": digest,
                    "shards": old["shards"], "protected": protected,
                    "update": committed_loss(run, plan, old_step, digest)}
                if plan.get("performance_flags", {}).get("checkpoint_interval", 1) != 1:
                    intent.update(interval=plan["performance_flags"]["checkpoint_interval"],
                                  target_step=plan["target_step"])
                evidence.atomic(journal, intent)
                evidence.prune_intent(journal, run, adapted, self.base_step)
            # Pending authority retains its original newer pair. Sequential
            # completion guarantees neither can have been pruned behind it.
            for proof in intent["protected"]:
                newer = run / f'step-{proof["step"]:06d}' / "COMPLETE.json"
                require(newer.is_file() and sha(newer) == proof["sha256"], "Pending prune protected commit missing")
            journal_sha = sha(journal)
            for rank in (1, 2, 3, 0):
                host = plan["options"]["hosts"][rank]
                module.push_named(host, journal)
                result = module.remote_json(host, LATEST_RETENTION_CODE, run, journal, journal_sha, rank)
                require(result == {"complete_removed": True, "intent_sha256": journal_sha, "rank": rank},
                        "Incomplete latest-only prune receipt")
            evidence.atomic(done, {"schema": evidence.PRUNE_SCHEMA, "intent_sha256": journal_sha,
                                  "step": old_step, "completed": True})
        self.last_step = step


def reconcile(module, args, plan, state, attempt):
    checkpoint, summary = module.collect_latest(args, Path(plan["root"]), attempt)
    if checkpoint:
        require(checkpoint["optimizer_step"] == 7460 + checkpoint["cursor"], "Transferred cursor mismatch")
        state.update(parent_checkpoint=checkpoint, optimizer_step=checkpoint["optimizer_step"],
                     phase_cursor=checkpoint["cursor"])
    state["progress_summary"] = summary
    attempt.update(reconciled=True, checkpoint=checkpoint, finished_at=time.time())
    module.atomic(Path(plan["output"]) / "phase.json", state)
    return checkpoint


def run(cli):
    plan = read_plan(cli)
    parent, _ = validate_sources(plan)
    module = helper(plan)
    output, root = cli.output, Path(plan["root"])
    args = argparse.Namespace(**plan["options"])
    with owner_lock(output):
        state = load(output / "phase.json")
        require(state.get("plan_sha256") == cli.plan_sha256 and not state.get("attempts")
                and state.get("status") in ("prepared", "waiting_parent") and not module.alive(state.get("owner")),
                "Already launched/terminal queue cannot restart")
        state.update(status="waiting_parent", owner=module.identity(os.getpid()))
        require(state["owner"] is not None, "No durable queue identity")
        module.atomic(output / "phase.json", state)
        def stop(_signum, _frame):
            (output / "STOP").touch(exist_ok=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        attempt = None
        try:
            while True:
                check_markers(plan)
                artifact(Path(plan["parent"]) / "plan.json", plan["parent_plan_sha256"])
                previous = load(Path(plan["parent"]) / "phase.json")
                require(previous.get("plan_sha256") == plan["parent_plan_sha256"]
                        and previous.get("status") not in ("failed", "stopped"), "Parent failed/stopped; no automatic fallback")
                state.update(updated_at=time.time(), waiting_parent_status=previous.get("status"),
                             waiting_parent_step=previous.get("optimizer_step"))
                module.atomic(output / "phase.json", state)
                if (previous.get("status") == "completed" and parent_monitor_ready(plan, parent)
                        and idle_parent(module, plan, parent, previous)):
                    break
                time.sleep(cli.interval)
            checkpoint = parent_endpoint(module, plan, parent, previous)
            validate_sources(plan, module)
            check_markers(plan)
            parent_manifest = load(Path(checkpoint["directory"]) / "COMPLETE.json")
            require(parent_manifest["training"]["prepared_sha256"] != plan["selection"]["data_sha256"],
                    "Dataset transfer must be a distinct corpus")
            for name in ("data", "precomputed_think", "sample_order"):
                for host in args.hosts:
                    module.push_named(host, Path(plan["selection"][name]))
            check_markers(plan)
            claims = root / "ordered-corpus-claims"
            claims.mkdir(mode=0o700, exist_ok=True)
            claim = claims / (plan["parent_plan_sha256"] + ".json")
            with claim.open("x", encoding="utf-8") as stream:
                json.dump({"output": str(output), "plan_sha256": cli.plan_sha256,
                           "run_id": plan["run_id"], "checkpoint": checkpoint}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            fd = os.open(claims, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            binding = {"checkpoint": checkpoint, "plan_sha256": cli.plan_sha256,
                       "parent_plan_sha256": plan["parent_plan_sha256"]}
            module.atomic(output / "launch-binding.json", binding)
            require(not (root / "runs" / plan["run_id"]).exists(), "Run ID already used")
            attempt = {"run_id": plan["run_id"], "phase": "replay", "start_cursor": 0,
                       "base_step": 7460, "resume_cursor": 0, "resume_step": 7460,
                       "window": 262144, "hosts": args.hosts, "selection": plan["selection"],
                       "started_at": time.time()}
            state.update(attempts=[attempt], parent_checkpoint=checkpoint, launch_binding_sha256=sha(output / "launch-binding.json"),
                         predecessor_claim=str(claim), status="launching")
            module.atomic(output / "phase.json", state)
            configure_command(module, plan)
            watcher = subprocess.Popen([sys.executable, str(Path(plan["source_directory"]) / HELPER),
                "--watchdog", str(output), "--owner-json", json.dumps(state["owner"])],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            state["watchdog"] = module.identity(watcher.pid)
            require(state["watchdog"] is not None, "Watchdog missing before launch")
            module.atomic(output / "phase.json", state)
            retention = Retention(module, plan, checkpoint)
            original_atomic = module.atomic
            def controlled_atomic(path, value):
                original_atomic(path, value)
                if Path(path) == output / "phase.json" and value.get("status") == "running":
                    check_markers(plan)
                    step = value.get("progress_summary", {}).get("committed_step", 0)
                    if step:
                        retention.tick(step)
            module.atomic = controlled_atomic
            try:
                module.supervise(args, root, output, state, attempt)
            finally:
                module.atomic = original_atomic
            state["shutdown_receipts"] = module.require_stopped(state)
            latest = reconcile(module, args, plan, state, attempt)
            require(attempt.get("controller_exit_code") == 0 and latest
                    and latest["optimizer_step"] == plan["target_step"]
                    and latest["cursor"] == plan["target_count"], "Incomplete ordered pass; progress retained, no retry")
            retention.tick(plan["target_step"])
            state.update(status="completed", completed_at=time.time())
            module.atomic(output / "phase.json", state)
            return 0
        except BaseException as error:
            state.update(status="reconciling_failure", error_type=type(error).__name__,
                         termination_requested=state.get("controller"))
            module.atomic(output / "phase.json", state)
            module.terminate(state.get("controller"))
            if attempt is not None:
                try:
                    deadline = time.monotonic() + 180
                    while module.alive(state.get("controller")) and time.monotonic() < deadline:
                        try:
                            os.waitpid(state["controller"]["pid"], os.WNOHANG)
                        except ChildProcessError:
                            pass
                        time.sleep(1)
                    require(not module.alive(state.get("controller")), "Controller alive; reconciliation unresolved")
                    state["shutdown_receipts"] = module.require_stopped(state)
                    reconcile(module, args, plan, state, attempt)
                except BaseException as cleanup_error:
                    state["reconciliation_error_type"] = type(cleanup_error).__name__
                    state["status"] = "reconciliation_required"
                    module.atomic(output / "phase.json", state)
                    raise
            state.update(status="failed", failed_at=time.time())
            module.atomic(output / "phase.json", state)
            raise


def trajectory_progress(receipt, cursor):
    return [{"trajectory_index": t["trajectory_index"], "start_index": t["start_index"],
             "end_index": t["end_index"], "accepted_targets": t["accepted_targets"],
             "committed_targets": max(0, min(cursor, t["end_index"]) - t["start_index"])}
            for t in receipt["trajectories"]]


def monitor(cli):
    plan = read_plan(cli)
    receipt = artifact(plan["dataset_receipt"], plan["dataset_receipt_sha256"])
    directory = cli.output / "monitor"
    directory.mkdir(mode=0o700, exist_ok=True)
    with owner_lock(directory):
        require(not (directory / "final.json").exists() and not (directory / "failure.json").exists(),
                "Observer terminal evidence already exists")
        status = {"schema": "spark-ordered-corpus-observer-v1", "plan_sha256": cli.plan_sha256}
        commit_cache = {}
        latest = None
        try:
            while True:
                require(sha(cli.output / "plan.json") == cli.plan_sha256, "Observer plan changed")
                state = load(cli.output / "phase.json")
                require(state.get("plan_sha256") == cli.plan_sha256, "Phase plan changed")
                status.update(observed_at=time.time(), phase_status=state["status"],
                              owner_alive=evidence.alive(state.get("owner")))
                require(state["status"] not in ("failed", "stopped", "reconciliation_required"),
                        "Controller stopped/failed; durable evidence preserved")
                if not state.get("attempts"):
                    status["state"] = "waiting_parent"
                    evidence.atomic(directory / "status.json", status)
                    time.sleep(cli.interval)
                    continue
                binding = artifact(cli.output / "launch-binding.json", state["launch_binding_sha256"])
                require(binding["plan_sha256"] == cli.plan_sha256
                        and binding["parent_plan_sha256"] == plan["parent_plan_sha256"], "Launch binding changed")
                checkpoint = binding["checkpoint"]
                require(checkpoint["optimizer_step"] == 7460 and checkpoint["cursor"] == 89,
                        "Observer parent endpoint differs")
                parent = artifact(Path(checkpoint["directory"]) / "COMPLETE.json", checkpoint["complete_sha256"])
                expected_transfer = {"old_sha256": parent["training"]["prepared_sha256"],
                    "new_sha256": plan["selection"]["data_sha256"], "new_cursor": 0,
                    "optimizer_step": 7460, "optimizer_session_step": parent["progress"]["optimizer_session_step"]}
                probe_plan = dict(plan, expected_transfer=expected_transfer)
                run_dir = Path(plan["root"]) / "runs" / plan["run_id"]
                # COMPLETE metadata is append-only. Read newly contiguous
                # commits only; rehash the entire immutable ledger once at final.
                while True:
                    step = 7461 + len(commit_cache)
                    path = run_dir / f"step-{step:06d}" / "COMPLETE.json"
                    if not path.exists():
                        break
                    latest = validate_commit(path, plan, checkpoint, parent)
                    stat = path.stat()
                    signature = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                    commit_cache[path] = (signature, {"step": step, "sha256": sha(path)})
                commits = [cached[1] for cached in commit_cache.values()]
                final = state["status"] == "completed"
                if final:
                    for path, cached in commit_cache.items():
                        require(sha(path) == cached[1]["sha256"], "Immutable COMPLETE metadata changed")
                need_first = bool(commits) and not (directory / "first-update.json").exists()
                proof_step = 7461 if need_first else (plan["target_step"] if final else None)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(pool.map(lambda item: evidence.rank_probe(item[1], item[0], probe_plan,
                        Path(plan["root"]), cli.probe_timeout, proof_step), enumerate(plan["options"]["hosts"])))
                for result in results:
                    require(result["failure"] is None, "Owner failure evidence exists")
                    for commit in result["events"]["committed"]:
                        path = run_dir / f'step-{commit["step"]:06d}' / "COMPLETE.json"
                        cached = commit_cache.get(path)
                        if cached is None:
                            validate_commit(path, plan, checkpoint, parent)
                            require(sha(path) == commit["sha256"], "Owner commit digest differs")
                        else:
                            require(cached[1] == commit, "Owner commit digest differs")
                cursor = latest["progress"]["next_sample_index"] if latest else 0
                status.update(state="observing", committed_targets=cursor, target_count=plan["target_count"],
                    trajectories=trajectory_progress(receipt, cursor),
                    ranks=[{"rank": r["rank"], "verified": len(r["events"]["verified"]),
                            "committed": len(r["events"]["committed"]), "completed": r["events"]["completed"]} for r in results])
                if proof_step is not None:
                    proven = validate_commit(run_dir / f"step-{proof_step:06d}" / "COMPLETE.json", plan, checkpoint, parent)
                    owners = [evidence.verify_owner(r, proven, rank) for rank, r in enumerate(results)]
                    require(all(r["events"]["dataset_transfer"] == expected_transfer
                                and r["events"]["ready"] is not None for r in results), "Transfer/ready proof missing")
                    if proof_step == 7461:
                        evidence.atomic(directory / "first-update.json", {"schema": "spark-ordered-first-update-v1",
                            "plan_sha256": cli.plan_sha256, "parent": checkpoint, "transfer": expected_transfer,
                            "owners": owners, "optimizer_session_step": proven["progress"]["optimizer_session_step"],
                            "update": results[0]["events"]["first_update"],
                            "complete_sha256": sha(run_dir / "step-007461" / "COMPLETE.json")})
                if final and not need_first:
                    require(len(commits) == plan["target_count"] and state["phase_cursor"] == plan["target_count"]
                            and state["optimizer_step"] == plan["target_step"], "Final exact pass mismatch")
                    require(len(state["attempts"]) == 1 and state["attempts"][0].get("controller_exit_code") == 0,
                            "Final lacks one successful controller")
                    final_checkpoint = state.get("parent_checkpoint", {})
                    require(final_checkpoint.get("optimizer_step") == plan["target_step"]
                            and final_checkpoint.get("cursor") == plan["target_count"]
                            and final_checkpoint.get("complete_sha256") == commits[-1]["sha256"],
                            "Controller final checkpoint differs from independent owner proof")
                    for result in results:
                        events = result["events"]
                        require(events["completed"] and events["verified"] == list(range(plan["target_count"]))
                                and events["committed"] == commits, "Owner lacks complete one-pass evidence")
                    status.update(state="verified_completed", owners=owners, commits=commits,
                                  all_new_updates_verified=True)
                    evidence.atomic(directory / "final.json", status)
                    evidence.atomic(directory / "status.json", status)
                    return 0
                evidence.atomic(directory / "status.json", status)
                time.sleep(cli.interval)
        except BaseException as error:
            status.update(state="failed", error_type=type(error).__name__)
            evidence.atomic(directory / "failure.json", status)
            evidence.atomic(directory / "status.json", status)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--authorize-run", action="store_true")
    mode.add_argument("--monitor", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plan-sha256")
    for name in ("root", "parent", "dataset-receipt", "source-directory", "source-manifest", "acceptance-reference"):
        p.add_argument("--" + name, type=Path)
    for name in ("parent-plan-sha256", "dataset-receipt-sha256", "source-manifest-sha256", "acceptance-reference-sha256"):
        p.add_argument("--" + name)
    p.add_argument("--interval", type=int, default=30)
    p.add_argument("--probe-timeout", type=int, default=1800)
    p.add_argument("--retention-latest", type=int, default=10)
    p.add_argument("--retention-every", type=int, default=100)
    cli = p.parse_args()
    cli.output = cli.output.resolve()
    require(cli.interval > 0 and cli.probe_timeout > 0, "Positive observer intervals required")
    if cli.prepare_only:
        for name in ("root", "parent", "dataset_receipt", "source_directory", "source_manifest", "acceptance_reference"):
            require(getattr(cli, name) is not None, "Missing preparation input: " + name)
            setattr(cli, name, getattr(cli, name).resolve())
        return prepare(cli)
    require(cli.plan_sha256 is not None, "Explicit immutable plan authorization required")
    return monitor(cli) if cli.monitor else run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
