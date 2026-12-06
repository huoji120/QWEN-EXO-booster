"""Content-blind synthetic recovery policy/lifecycle tests; no GPU or host I/O."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Spark ownership uses POSIX flock")


@pytest.fixture
def driver(monkeypatch):
    scripts = Path(__file__).resolve().parents[3] / "scripts/qwen_exo"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("oom_supervisor_test", scripts / "supervise_spark_expanded_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def base_plan(tmp_path):
    return {"root":str(tmp_path), "parent":str(tmp_path/"parent"), "output":str(tmp_path/"supervisor"),
        "run_ids":["old-remaining","old-replay","old-fix"],
        "original_selection":{"target_count":89,"data_sha256":"a"*64},
        "corpus_selection":{"target_count":2637,"data_sha256":"b"*64}}


def cp(step, cursor):
    return {"directory":"/synthetic/checkpoint", "complete_sha256":"c"*64,
            "optimizer_step":step,"cursor":cursor}


def test_policy_is_finite_and_chunk_first(driver):
    policy = (128,47)
    observed = []
    for _ in range(6):
        policy = driver.next_policy(*policy)
        observed.append(policy)
    assert observed == [(64,47),(32,47),(32,43),(32,39),(32,35),(32,31)]
    with pytest.raises(ValueError, match="exhausted"):
        driver.next_policy(*policy)


def test_unknown_policy_cannot_reset_budget(driver):
    with pytest.raises(ValueError):
        driver.next_policy(64,43)


@pytest.mark.parametrize("cursor", [64,65,88])
def test_remaining_exact_cursor(driver, tmp_path, cursor):
    phase = driver.select_phase(base_plan(tmp_path), [], "remaining", cp(7371+cursor,cursor), True)
    assert phase["start_cursor"] == cursor
    assert phase["base_step"] == 7371 and phase["target_step"] == 7460
    assert phase["epoch_action"] is None


@pytest.mark.parametrize("name,completed,checkpoint,action", [
    ("replay",[{"name":"remaining"}],cp(7460,89),"restart"),
    ("fix",[{"name":"remaining"},{"name":"replay"}],cp(7549,89),"transfer")])
def test_pending_epoch_only_once(driver,tmp_path,name,completed,checkpoint,action):
    phase = driver.select_phase(base_plan(tmp_path),completed,name,checkpoint,False)
    assert phase["start_cursor"] == 0 and phase["epoch_action"] == action
    checkpoint = cp(phase["base_step"]+4,4)
    resumed = driver.select_phase(base_plan(tmp_path),completed,name,checkpoint,True)
    assert resumed["start_cursor"] == 4 and resumed["epoch_action"] is None


def test_endpoint_without_proof_not_silently_advanced(driver,tmp_path):
    with pytest.raises(ValueError,match="Endpoint requires"):
        driver.select_phase(base_plan(tmp_path),[],"remaining",cp(7460,89),True)


def test_phase_order_cannot_skip_replay(driver,tmp_path):
    with pytest.raises(ValueError,match="skip"):
        driver.select_phase(base_plan(tmp_path),[{"name":"remaining"}],"fix",cp(7549,89),False)


def test_bad_completed_order_rejected(driver,tmp_path):
    with pytest.raises(ValueError,match="order"):
        driver.select_phase(base_plan(tmp_path),[{"name":"replay"}],"fix",cp(7549,89),False)


@pytest.mark.parametrize("marker",["STOP","NO_REPLAY","NO_RECOVERY"])
def test_supervisor_queue_markers_propagate_to_child(driver,tmp_path,marker):
    plan = base_plan(tmp_path)
    plan["supervisor_output"] = str(tmp_path/"queue")
    Path(plan["supervisor_output"]).mkdir()
    (Path(plan["supervisor_output"])/marker).touch()
    with pytest.raises(ValueError,match="marker"):
        driver.check_markers(plan)


def oom_row(rank=0,**kwargs):
    return dict(rank=rank,cuda_oom=False,integrity_failure=False,owned=False,oom_killed=False,
                container_id=None,failure_sha256=None,**kwargs)


def fake_oom_module(rows):
    return SimpleNamespace(remote_json=lambda host,code,run,rank,rid:copy.deepcopy(rows[rank]))


def attempt():
    return {"run_id":"owned", "hosts":["h0","h1","h2","h3"],"controller_exit_code":-9}


def test_generic_sigkill_is_not_oom(driver,tmp_path):
    with pytest.raises(ValueError,match="No owned"):
        driver.oom_evidence(fake_oom_module([oom_row(i) for i in range(4)]),tmp_path,attempt())


@pytest.mark.parametrize("kind",["cuda","docker","captured"])
def test_exact_owned_oom_allows_retry(driver,tmp_path,kind):
    rows = [oom_row(i) for i in range(4)]
    att = attempt()
    if kind == "cuda":
        rows[2]["cuda_oom"] = True
    elif kind == "docker":
        rows[2].update(owned=True,oom_killed=True,container_id="cid")
    else:
        att["host_processes"] = {"h2":{"container_id":"cid","boot_id":"boot","start_ticks":13,
                                        "memory_events":{"oom_kill":1}}}
    assert len(driver.oom_evidence(fake_oom_module(rows),tmp_path,att)) == 4


def test_integrity_overrides_oom(driver,tmp_path):
    rows = [oom_row(i) for i in range(4)]
    rows[0]["cuda_oom"] = True
    rows[3]["integrity_failure"] = True
    with pytest.raises(ValueError,match="Integrity"):
        driver.oom_evidence(fake_oom_module(rows),tmp_path,attempt())


def test_unowned_oom_flag_rejected(driver,tmp_path):
    rows = [oom_row(i) for i in range(4)]
    rows[0]["oom_killed"] = True
    with pytest.raises(ValueError,match="No owned"):
        driver.oom_evidence(fake_oom_module(rows),tmp_path,attempt())


def test_replaced_container_fails_closed(driver,tmp_path):
    rows = [oom_row(i) for i in range(4)]
    rows[0].update(container_id="replacement",owned=True,oom_killed=True)
    att = attempt()
    att["host_processes"] = {"h0":{"container_id":"original"}}
    with pytest.raises(ValueError,match="identity changed"):
        driver.oom_evidence(fake_oom_module(rows),tmp_path,att)


@pytest.mark.parametrize("integrity", [False, True])
def test_remote_rank_pre_failure_oom_uses_coordinator_log(driver,tmp_path,monkeypatch,capsys,integrity):
    att = attempt()
    coordinator = tmp_path / "coordinator"
    log = coordinator / "runs" / att["run_id"] / "controller-logs" / "h2.log"
    log.parent.mkdir(parents=True)
    log.write_text("torch.cuda.OutOfMemoryError: CUDA out of memory\n" +
                   ("hash mismatch\n" if integrity else ""), encoding="utf-8")
    calls = []
    def remote_json(host,code,run,rank,rid):
        assert host == att["hosts"][rank]
        assert run == coordinator / "runs" / rid
        owner_run = tmp_path / host / "runs" / rid
        owner_run.mkdir(parents=True)
        # No failure.json was emitted before this worker died. Its container
        # inspection still belongs to the remote owner, not the coordinator.
        assert not (owner_run / f"rank-{rank:02d}" / "failure.json").exists()
        def inspect(argv,**kwargs):
            assert argv[-1] == f"qwen250k-{rid}-r{rank}"
            calls.append(host)
            return SimpleNamespace(returncode=0,stdout=json.dumps({
                "Id":f"cid-{rank}","Config":{"Labels":{"qwen-exo-pipeline-run":rid}},
                "State":{"OOMKilled":False}}))
        with monkeypatch.context() as patch:
            patch.setattr(sys,"argv",["probe",str(owner_run),str(rank),rid])
            patch.setattr(driver.subprocess,"run",inspect)
            exec(code,{})
        return json.loads(capsys.readouterr().out)
    module = SimpleNamespace(remote_json=remote_json)
    if integrity:
        with pytest.raises(ValueError,match="Integrity"):
            driver.oom_evidence(module,coordinator,att)
    else:
        rows = driver.oom_evidence(module,coordinator,att)
        assert [row["rank"] for row in rows if row["cuda_oom"]] == [2]
        assert rows[2]["failure_sha256"] is None
        assert rows[2]["owned"] is True and rows[2]["oom_killed"] is False
    assert calls == att["hosts"]


def test_no_complete_uses_exact_phase_parent(driver,tmp_path,monkeypatch):
    parent = cp(7435,64)
    parent["directory"] = str(tmp_path/"checkpoint")
    path = save(Path(parent["directory"])/"COMPLETE.json",{"source":{"adapter_sha256":"a"*64,"state_sha256":"b"*64}})
    parent["complete_sha256"] = driver.sha(path)
    att = dict(attempt(),parent_checkpoint=parent,name="remaining",base_step=7371,start_cursor=64,
               selection={"target_count":89})
    module = SimpleNamespace(collect_latest=lambda args,root,attempt:(None,{}))
    plan = {"root":str(tmp_path),"options":{}}
    result, committed, _ = driver.reconcile(module,plan,{"attempts":[att]})
    assert result == parent and committed is False


def test_corrupt_newest_is_not_replaced_by_parent(driver,tmp_path):
    parent = cp(7435,64)
    parent["directory"] = str(tmp_path/"checkpoint")
    path = save(Path(parent["directory"])/"COMPLETE.json",{"source":{"adapter_sha256":"a"*64,"state_sha256":"b"*64}})
    parent["complete_sha256"] = driver.sha(path)
    def corrupt(*args):
        raise ValueError("corrupt latest COMPLETE")
    module = SimpleNamespace(collect_latest=corrupt)
    with pytest.raises(ValueError,match="corrupt latest"):
        driver.reconcile(module,{"root":str(tmp_path),"options":{}},
                         {"attempts":[dict(attempt(),parent_checkpoint=parent)]})


def test_cpu_prefix_requires_no_gpu_and_hash_pin(driver,tmp_path):
    value = ["docker","run","--runtime=runc","--network=none","--read-only","-e","CUDA_VISIBLE_DEVICES=",
             "--entrypoint","/cpu/python","image:pinned"]
    file = save(tmp_path/"cpu.json",value)
    plan = {"cpu_prefix":driver.expanded.pin(file)}
    assert driver.cpu_prefix(plan) == value
    save(file,value+["--gpus=all"])
    with pytest.raises(ValueError,match="digest"):
        driver.cpu_prefix(plan)
    plan["cpu_prefix"] = driver.expanded.pin(file)
    with pytest.raises(ValueError,match="CPU-only"):
        driver.cpu_prefix(plan)


def test_completed_proof_hash_is_preserved(driver,tmp_path):
    checkpoint = cp(7460,89)
    file = save(tmp_path/"final.json",{"state":"verified_completed","checkpoint":checkpoint})
    completed = [{"name":"remaining","checkpoint":checkpoint,"proof":driver.expanded.pin(file)}]
    driver.verify_completed(completed)
    save(file,{"state":"verified_completed","checkpoint":cp(7461,1)})
    with pytest.raises(ValueError,match="digest"):
        driver.verify_completed(completed)


def test_stop_never_signals_parent_owner_marker_handler(driver,monkeypatch):
    sent = []
    module = SimpleNamespace(identity=lambda pid:{"pid":999},alive=lambda owner:False,
                             terminate=lambda owner:sent.append(owner),require_stopped=lambda state:["stopped"]*4)
    state = {"owner":{"pid":1},"controller":{"pid":2}}
    assert driver.stop_owned(module,state) == ["stopped"]*4
    assert sent == [{"pid":2}]


def test_healthy_parent_completed_does_not_migrate(driver,tmp_path,monkeypatch):
    original = base_plan(tmp_path)
    original.update(options={"hosts":["h0","h1","h2","h3"]})
    parent = Path(original["parent"])
    original["output"] = str(parent)
    parent_plan = save(parent/"plan.json",original)
    completed = []
    for name,step,cursor in [("remaining",7460,89),("replay",7549,89),("fix",10186,2637)]:
        point = cp(step,cursor)
        proof = save(parent/"monitor"/(name+"-final.json"),{"state":"verified_completed","checkpoint":point})
        completed.append({"name":name,"checkpoint":point,"proof":driver.expanded.pin(proof)})
    save(parent/"monitor/final.json",{"state":"verified_completed"})
    save(parent/"phase.json",{"status":"completed","plan_sha256":driver.sha(parent_plan),
        "optimizer_step":10186,"phase_cursor":2637,"completed_phases":completed})
    prefix = save(tmp_path/"cpu.json",[])
    cli = SimpleNamespace(authorize_oom_recovery=True,parent=parent,parent_plan_sha256=driver.sha(parent_plan),
        output=tmp_path/"supervisor",source_directory=tmp_path/"new-source",source_manifest=tmp_path/"source.json",
        source_manifest_sha256="d"*64,interval=1,run_timeout=100,progress_timeout=30,migration_timeout=100,
        cpu_prefix_json=prefix)
    monkeypatch.setattr(driver,"validate_original",lambda *args,**kwargs:None)
    monkeypatch.setattr(driver,"validate_release",lambda *args:None)
    monkeypatch.setattr(driver,"cpu_prefix",lambda plan:[])
    monkeypatch.setattr(driver.ordered,"helper",lambda plan:SimpleNamespace())
    monkeypatch.setattr(driver.signal,"signal",lambda *args:None)
    monkeypatch.setattr(driver,"migrate",lambda *args:pytest.fail("healthy parent must not migrate"))
    assert driver.supervise(cli) == 0
    final = driver.load(cli.output/"final.json")
    assert final["recovery_count"] == 0
    assert driver.sha(parent_plan) == cli.parent_plan_sha256


@pytest.mark.parametrize("repair_entry", [False, True])
def test_retry_keeps_latest_cursor_then_runs_each_pending_epoch_once(driver,tmp_path,monkeypatch,repair_entry):
    original = base_plan(tmp_path)
    parent = Path(original["parent"])
    original.update(output=str(parent),options={"hosts":["h0","h1","h2","h3"],"profile":"/profile"})
    parent_path = save(parent/"plan.json",original)
    initial = cp(7436,65) if repair_entry else cp(7435,64)
    initial["directory"] = str(tmp_path/"initial")
    manifest = save(Path(initial["directory"])/"COMPLETE.json",{
        "training":{"context_query_chunk_size":128},"adapter_metadata":{"config":{"last_layer":47}}})
    initial["complete_sha256"] = driver.sha(manifest)
    att = dict(attempt(),name="remaining",parent_checkpoint=initial)
    save(parent/"phase.json",{"status":"failed","plan_sha256":driver.sha(parent_path),
                              "attempts":[att],"completed_phases":[]})
    cli = SimpleNamespace(authorize_oom_recovery=True,parent=parent,parent_plan_sha256=driver.sha(parent_path),
        output=tmp_path/"supervisor",source_directory=tmp_path/"release",source_manifest=tmp_path/"source.json",
        source_manifest_sha256="d"*64,interval=1,run_timeout=100,progress_timeout=30,migration_timeout=100,
        cpu_prefix_json=save(tmp_path/"cpu.json",[]))
    if repair_entry:
        cli.authorize_controller_repair=True
        cli.controller_repair_receipt=save(tmp_path/"repair.json",{
            "schema":"spark-expanded-controller-repair-v1","reason":"expanded_metadata_bound",
            "parent_plan_sha256":cli.parent_plan_sha256})
        cli.controller_repair_receipt_sha256=driver.sha(cli.controller_repair_receipt)
        monkeypatch.setattr(driver,"controller_repair",lambda *args:({"newest_checkpoint":initial},{},
            {"path":"/original-migration","sha256":"a"*64}))
    monkeypatch.setattr(driver,"validate_original",lambda *args,**kwargs:None)
    monkeypatch.setattr(driver,"validate_release",lambda *args:None)
    monkeypatch.setattr(driver,"cpu_prefix",lambda plan:[])
    monkeypatch.setattr(driver.ordered,"helper",lambda plan:SimpleNamespace())
    monkeypatch.setattr(driver.signal,"signal",lambda *args:None)
    monkeypatch.setattr(driver,"stop_owned",lambda *args:None)
    monkeypatch.setattr(driver,"oom_evidence",lambda *args:[{"rank":0,"cuda_oom":True}])
    checkpoints = iter([(initial,repair_entry,{}),(cp(7437,66) if repair_entry else cp(7436,65),True,{})])
    monkeypatch.setattr(driver,"reconcile",lambda *args:next(checkpoints))
    migrations = []
    def migrate(module,plan,checkpoint,destination,policy):
        migrations.append((checkpoint["optimizer_step"],checkpoint["cursor"],policy))
        changed = dict(checkpoint,complete_sha256=str(len(migrations))*64)
        return changed,{}, {"path":str(destination/"receipt.json"),"sha256":"f"*64}
    monkeypatch.setattr(driver,"migrate",migrate)
    runs = []
    def execute(module,plan,receipt,supervisor):
        runs.append((plan["name"],plan["start_cursor"],plan["epoch_action"],plan["options"]["query_chunk_size"]))
        if len(runs)==1:
            return {"oom_evidence":[{"rank":0,"cuda_oom":True}]},None
        point = cp(plan["target_step"],plan["target_count"])
        path = save(tmp_path/(plan["name"]+"-proof.json"),{"state":"verified_completed","checkpoint":point})
        return {},{"name":plan["name"],"checkpoint":point,"proof":driver.expanded.pin(path)}
    monkeypatch.setattr(driver,"execute_phase",execute)
    assert driver.supervise(cli)==0
    if repair_entry:
        assert migrations==[(7437,66,(64,47))]
        assert runs==[("remaining",65,None,128),("remaining",66,None,64),
                      ("replay",0,"restart",64),("fix",0,"transfer",64)]
    else:
        assert migrations==[(7435,64,(64,47)),(7436,65,(32,47))]
        assert runs==[("remaining",64,None,64),("remaining",65,None,32),
                      ("replay",0,"restart",32),("fix",0,"transfer",32)]
    final=driver.load(cli.output/"final.json")
    assert final["recovery_count"]==(1 if repair_entry else 2)
    assert [row["name"] for row in final["phases"]]==["remaining","replay","fix"]


def test_collector_never_persists_exception_payload(driver,tmp_path):
    attempt={}
    def collect(args,root,attempt):
        attempt["failure_reports"]=[{"error_type":"OutOfMemoryError","error":"private untrusted payload",
                                     "publication_status":None}]
        return None,{}
    driver.collect_latest(SimpleNamespace(collect_latest=collect),None,tmp_path,attempt)
    assert attempt["failure_reports"]==[{"error_type":"OutOfMemoryError","publication_status":None}]


def test_parent_validator_executes_original_operations_not_new_import(driver,tmp_path,monkeypatch):
    original={"operations_directory":str(tmp_path/"original-ops")}
    path=save(tmp_path/"parent/plan.json",original)
    calls=[]
    def run(argv,**kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(driver.subprocess,"run",run)
    driver.validate_original(path,driver.sha(path),remote=True)
    assert calls[0][3]==str(tmp_path/"original-ops/scripts/qwen_exo")
    assert calls[0][-1]=="remote"


def test_recovered_nonzero_cursor_real_monitor_closes_all_four_owners(driver,tmp_path,monkeypatch):
    spec=importlib.util.spec_from_file_location("expanded_synthetic_fixtures",
        Path(__file__).with_name("test_spark_expanded_continuation.py"))
    fixtures=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    original=fixtures.basic_plan(tmp_path)
    checkpoint=fixtures.parent_fixture(driver.expanded,tmp_path,7458,87)
    phase=driver.select_phase(original,[],"remaining",checkpoint,True)
    phase.update(run_id="recovered-nonzero",output=str(tmp_path/"recovered"))
    directory=Path(phase["output"])/"monitor"
    directory.mkdir(parents=True)
    commits=[]
    for step in (7459,7460):
        path,value=fixtures.committed(driver.expanded,tmp_path,phase,checkpoint,step)
        commits.append({"step":step,"sha256":driver.sha(path)})
    events=[{"event":"ready","cursor":87,"optimizer_step":7458,"mode":"train"}]
    for cursor,commit in zip((87,88),commits):
        events.append({"event":"step_verified","sample_index":cursor,"loss":0.5,
            "gradient_norm_before_clip":1.0,"seconds":1.0,"full_backward":True,"optimizer_update_performed":True})
        events.append({"event":"checkpoint_committed","optimizer_step":commit["step"],"complete_sha256":commit["sha256"]})
    events.append({"event":"completed"})
    eventfile=tmp_path/"synthetic-events.jsonl"
    eventfile.write_text("".join(json.dumps(event)+"\n" for event in events))
    def probe(host,rank,plan,root,timeout,final_step):
        result={"rank":rank,"host":host,"failure":None,
                "events":driver.evidence.scan_events(eventfile,87,89,7371)}
        if final_step is not None:
            manifest=driver.load(tmp_path/"runs"/phase["run_id"]/f"step-{final_step:06d}"/"COMPLETE.json")
            metadata={key:copy.deepcopy(manifest[key]) for key in ("source","global_parameter_names",
                "global_optimizer_groups","adapter_metadata","training","progress")}
            metadata.update(schema="native-pipeline-lora-shard-v1",rank=rank,world_size=4,
                            parameter_names=manifest["rank_parameter_names"][rank])
            result["payload"]={"metadata":metadata,"sha256":manifest["shards"][rank]["sha256"],
                               "bytes":manifest["shards"][rank]["bytes"]}
        return result
    monkeypatch.setattr(driver.evidence,"rank_probe",probe)
    cache=[]
    cli=SimpleNamespace(output=Path(phase["output"]),plan_sha256="e"*64,probe_timeout=30)
    state={"status":"running"}
    driver.expanded.observe_phase(phase,checkpoint,state,cli,cache)
    first=driver.load(directory/"remaining-first-update.json")
    assert first["update"]["sample_index"]==87 and len(first["owners"])==4
    latest=dict(directory=str(tmp_path/"runs"/phase["run_id"]/"step-007460"),
                complete_sha256=commits[-1]["sha256"],optimizer_step=7460,cursor=89)
    state.update(status="awaiting_phase_proof",parent_checkpoint=latest,optimizer_step=7460,
        phase_cursor=89,attempts=[{"controller_exit_code":0}],shutdown_receipts=[{}]*4)
    driver.expanded.observe_phase(phase,checkpoint,state,cli,cache)
    final=driver.load(directory/"remaining-final.json")
    assert final["state"]=="verified_completed" and final["checkpoint"]==latest
    assert final["commits"]==commits and len(final["owners"])==4


def test_expanded_complete_above_old_json_bound_loads(driver,tmp_path):
    # Synthetic metadata, no model tensors or trajectory data.
    path=tmp_path/"expanded-COMPLETE.json"
    path.write_text('{"canonical_metadata":"'+'x'*(34*1024*1024)+'"}')
    assert len(driver.evidence.load(path)["canonical_metadata"])==34*1024*1024


def test_metadata_loader_remains_bounded(driver,tmp_path,monkeypatch):
    path=tmp_path/"oversize.json"
    path.write_text('{"value":"'+'x'*256+'"}')
    monkeypatch.setattr(driver.evidence,"MAX_JSON",128)
    with pytest.raises(ValueError,match="bounded JSON"):
        driver.evidence.load(path)


def repair_fixture(driver,tmp_path,monkeypatch):
    parent=tmp_path/"parent"
    old_monitor=tmp_path/"original-ops/scripts/qwen_exo/monitor_spark_replay.py"
    old_monitor.parent.mkdir(parents=True)
    old_monitor.write_text("MAX_JSON = 32 * 1024 * 1024\n")
    original={"output":str(parent),"operations_directory":str(tmp_path/"original-ops"),
              "monitor_sha256":driver.sha(old_monitor)}
    original_path=save(parent/"plan.json",original)
    state={"status":"failed","error_type":"ValueError","owner":None,"controller":None,
           "shutdown_receipts":[{"status":"absent"} for _ in range(4)]}
    phase_path=save(parent/"phase.json",state)
    auth_path=save(parent/"authorization.json",{"migration_receipt":{"path":"/migration","sha256":"f"*64}})
    migration={"adapter":{"sha256":"a"*64},"training_state":{"sha256":"b"*64}}
    monkeypatch.setattr(driver.expanded,"validate_authorization",lambda *args:(None,migration))
    checkpoint=cp(7436,65)
    checkpoint["directory"]=str(tmp_path/"step-007436")
    path=save(Path(checkpoint["directory"])/"COMPLETE.json",{
        "source":{"adapter_sha256":"a"*64,"state_sha256":"b"*64},
        "progress":{"optimizer_step":7436,"next_sample_index":65}})
    checkpoint["complete_sha256"]=driver.sha(path)
    log=tmp_path/"controller.log"
    log.write_text('File "monitor_spark_replay.py", line 53, in load\nValueError: Metadata exceeds bounded JSON size\n')
    receipt={"schema":"spark-expanded-controller-repair-v1","reason":"expanded_metadata_bound",
        "parent_plan_sha256":driver.sha(original_path),"parent_phase":driver.expanded.pin(phase_path),
        "failed_monitor":driver.expanded.pin(old_monitor),"fixed_monitor":driver.expanded.pin(driver.evidence.__file__),
        "failure_log":driver.expanded.pin(log),"authorization":driver.expanded.pin(auth_path),
        "newest_checkpoint":checkpoint}
    receipt_path=save(tmp_path/"repair.json",receipt)
    plan={"root":str(tmp_path),"controller_repair":driver.expanded.pin(receipt_path)}
    return plan,original,state,receipt,receipt_path


def test_controller_repair_exact_bound_failure_admitted(driver,tmp_path,monkeypatch):
    plan,original,state,receipt,_=repair_fixture(driver,tmp_path,monkeypatch)
    admitted,migration,pin=driver.controller_repair(plan,original,state,SimpleNamespace(alive=lambda _:False))
    assert admitted["newest_checkpoint"]["optimizer_step"]==7436
    assert admitted["newest_checkpoint"]["cursor"]==65
    assert migration["adapter"]["sha256"]=="a"*64
    assert pin["path"]=="/migration"

def test_controller_repair_rejects_bound_below_committed_metadata(driver,tmp_path,monkeypatch):
    plan,original,state,receipt,_=repair_fixture(driver,tmp_path,monkeypatch)
    manifest=Path(receipt["newest_checkpoint"]["directory"])/"COMPLETE.json"
    monkeypatch.setattr(driver.evidence,"MAX_JSON",manifest.stat().st_size-1)
    with pytest.raises(ValueError,match="cannot read committed metadata"):
        driver.controller_repair(plan,original,state,SimpleNamespace(alive=lambda _:False))



def test_controller_repair_other_error_is_not_generic_retry(driver,tmp_path,monkeypatch):
    plan,original,state,receipt,path=repair_fixture(driver,tmp_path,monkeypatch)
    log=Path(receipt["failure_log"]["path"])
    log.write_text('File "monitor_spark_replay.py"\nValueError: wrong owner identity\n')
    receipt["failure_log"]=driver.expanded.pin(log)
    save(path,receipt)
    plan["controller_repair"]=driver.expanded.pin(path)
    with pytest.raises(ValueError,match="exact metadata-bound"):
        driver.controller_repair(plan,original,state,SimpleNamespace(alive=lambda _:False))


def test_controller_repair_live_parent_rejected(driver,tmp_path,monkeypatch):
    plan,original,state,_,_=repair_fixture(driver,tmp_path,monkeypatch)
    with pytest.raises(ValueError,match="terminal closed"):
        driver.controller_repair(plan,original,state,SimpleNamespace(alive=lambda _:True))


def claimed_repair_fixture(driver,tmp_path):
    parent_sha="a"*64
    old_plan={"schema":driver.SCHEMA,"root":str(tmp_path),"parent":str(tmp_path/"parent"),
              "output":str(tmp_path/"old-supervisor")}
    old_path=save(tmp_path/"old-supervisor/plan.json",old_plan)
    failure=save(tmp_path/"old-supervisor/failure.json",{
        "schema":driver.SCHEMA,"error_type":"ValueError","automatic_restart":False})
    original=save(tmp_path/"expanded-oom-supervisor-claims"/(parent_sha+".json"),
        {"plan":driver.expanded.pin(old_path),"owner":{"pid":123,"boot_id":"old","start_ticks":1}})
    receipt=save(tmp_path/"repair.json",{
        "schema":"spark-expanded-controller-repair-v1","reason":"expanded_metadata_bound",
        "parent_plan_sha256":parent_sha,"previous_supervisor":{
            "claim":driver.expanded.pin(original),"failure":driver.expanded.pin(failure)}})
    plan=dict(old_plan,output=str(tmp_path/"new-supervisor"),controller_repair=driver.expanded.pin(receipt))
    save(tmp_path/"new-supervisor/plan.json",plan)
    return plan,parent_sha,original


def test_explicit_repair_preserves_old_terminal_claim(driver,tmp_path,monkeypatch):
    plan,parent_sha,old=claimed_repair_fixture(driver,tmp_path)
    previous_hash=driver.sha(old)
    monkeypatch.setattr(driver.evidence,"alive",lambda owner:False)
    new=driver.claim_supervisor(plan,parent_sha)
    assert new.name==parent_sha+"-repair-"+plan["controller_repair"]["sha256"]+".json"
    assert driver.sha(old)==previous_hash
    assert driver.load(new)["plan"]["path"]==str(tmp_path/"new-supervisor/plan.json")
    with pytest.raises(ValueError,match="already has"):
        driver.claim_supervisor(plan,parent_sha)


def test_repair_cannot_replace_live_claimed_supervisor(driver,tmp_path,monkeypatch):
    plan,parent_sha,old=claimed_repair_fixture(driver,tmp_path)
    previous_hash=driver.sha(old)
    monkeypatch.setattr(driver.evidence,"alive",lambda owner:True)
    with pytest.raises(ValueError,match="remains alive"):
        driver.claim_supervisor(plan,parent_sha)
    assert driver.sha(old)==previous_hash
