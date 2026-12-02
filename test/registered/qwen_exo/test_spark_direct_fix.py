import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest

@pytest.fixture
def direct(monkeypatch):
 p=Path(__file__).resolve().parents[3]/'scripts/qwen_exo';monkeypatch.syspath_prepend(str(p))
 spec=importlib.util.spec_from_file_location('direct_fix',p/'run_spark_direct_fix.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

@pytest.mark.parametrize('committed',[False,True])
def test_oom_retries_preserve_target_order_and_only_transfer_once(direct,monkeypatch,tmp_path,committed):
 out=tmp_path/'out';checkpoint={'directory':'parent','complete_sha256':'a'*64,'optimizer_step':7460,'cursor':89}
 plan={'schema':direct.SCHEMA,'runner_sha256':'runner','output':str(out),'root':str(tmp_path),'checkpoint':checkpoint,'options':{},'selection':{'data_sha256':'data'},'base_step':7460,'target_step':10097,'target_count':2637,'cancellation':{'sha256':'c'*64}}
 monkeypatch.setattr(direct.expanded,'pinned',lambda *a:plan);monkeypatch.setattr(direct,'sha',lambda *a:'runner');monkeypatch.setattr(direct,'validate_boundary',lambda *a:{'binding':True});monkeypatch.setattr(direct.supervisor,'cpu_prefix',lambda *a:[]);monkeypatch.setattr(direct.supervisor,'check_markers',lambda *a:None)
 monkeypatch.setattr(direct,'load',lambda *a:{'training':{'context_query_chunk_size':128},'adapter_metadata':{'config':{'last_layer':47}}})
 module=SimpleNamespace(identity=lambda pid:{'pid':pid},atomic=lambda p,v:None);monkeypatch.setattr(direct.supervisor,'recovery_helper',lambda *a:module);monkeypatch.setattr(direct.ordered,'helper',lambda *a:module)
 calls=[]
 def execute(m,p,r,s):
  calls.append(p)
  if len(calls)==1:return {'oom_evidence':[{'cuda_oom':True}]},None
  return {},{'checkpoint':{'optimizer_step':10097,'cursor':2637}}
 monkeypatch.setattr(direct.supervisor,'execute_phase',execute)
 cp={'directory':'new','complete_sha256':'b'*64,'optimizer_step':7467,'cursor':7} if committed else checkpoint
 monkeypatch.setattr(direct.supervisor,'reconcile',lambda *a:(cp,committed,{}));monkeypatch.setattr(direct.supervisor,'migrate',lambda *a:(cp,{},{}))
 direct.run(SimpleNamespace(plan=tmp_path/'plan',plan_sha256='p'))
 assert calls[0]['name']=='fix' and calls[0]['epoch_action']=='transfer' and calls[0]['start_cursor']==0
 assert calls[1]['epoch_action']==(None if committed else 'transfer')
 assert calls[1]['start_cursor']==(7 if committed else 0)
 assert all(p['target_step']==10097 and p['selection']==plan['selection'] for p in calls)
 assert calls[1]['options']['query_chunk_size']==64


def test_replay_commit_refuses_rollback(direct,monkeypatch,tmp_path):
 old=tmp_path/'old';replay=old/'replay';replay.mkdir(parents=True);(old/'STOP').touch();(replay/'STOP').touch()
 cp={'optimizer_step':7460,'cursor':89}
 items={'cancel':{'schema':'spark-replay-cancellation-v1','cancel_replay':True,'supervisor_plan':'old','replay_plan':'replay','replay_phase':'phase'},'old':{'output':str(old)},'replay':{'name':'replay','base_step':7460,'target_step':7549,'output':str(replay),'run_id':'replay'},'phase':{'status':'failed','parent_checkpoint':cp}}
 monkeypatch.setattr(direct.expanded,'resolve_pin',lambda p:items[p])
 m=SimpleNamespace(alive=lambda x:False,require_stopped=lambda x:None,remote_json=lambda *a:['COMPLETE.json'])
 with pytest.raises(ValueError,match='Replay committed'):
  direct.validate_boundary({'cancellation':'cancel','checkpoint':cp,'root':str(tmp_path),'options':{'hosts':['r0']}},m)


def test_policy_exhaustion_is_bounded(direct):
 with pytest.raises(ValueError,match='exhausted'):direct.supervisor.next_policy(32,31)


@pytest.fixture
def boundary(direct,monkeypatch,tmp_path):
 def save(name,value):
  path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')
  return direct.expanded.pin(path)
 old=tmp_path/'old';replay=old/'replay';replay.mkdir(parents=True);(old/'STOP').touch();(replay/'STOP').touch()
 adapter=save('adapter.json',{});state=save('state.json',{});shard=save('checkpoint/owner.json',{})
 manifest={'progress':{'optimizer_step':7460,'next_sample_index':89},'shards':[{'file':'owner.json','sha256':shard['sha256']}],
           'source':{'adapter_sha256':adapter['sha256'],'state_sha256':state['sha256']},
           'training':{'context_query_chunk_size':128},'adapter_metadata':{'config':{'last_layer':47}}}
 complete=save('checkpoint/COMPLETE.json',manifest)
 checkpoint={'directory':str(tmp_path/'checkpoint'),'complete_sha256':complete['sha256'],'optimizer_step':7460,'cursor':89}
 cancellation={'schema':'spark-replay-cancellation-v1','cancel_replay':True,
  'supervisor_plan':save('old/plan.json',{'output':str(old)}),
  'replay_plan':save('old/replay/plan.json',{'name':'replay','base_step':7460,'target_step':7549,'output':str(replay),'run_id':'replay'}),
  'replay_phase':save('old/replay/phase.json',{'status':'failed','parent_checkpoint':checkpoint}),
  'remaining_final':save('remaining-final.json',{'state':'verified_completed','checkpoint':checkpoint})}
 selection={'target_count':2637}
 for key in ('data','precomputed_think','sample_order'):
  pin=save(key+'.json',{});selection[key]=pin['path'];selection[key+'_sha256']=pin['sha256']
 plan={'schema':direct.SCHEMA,'runner_sha256':direct.sha(direct.__file__),'root':str(tmp_path),'output':str(tmp_path/'out'),
  'checkpoint':checkpoint,'options':{'hosts':['r0']},'base_step':7460,'target_step':10097,'target_count':2637,'selection':selection,
  'cancellation':save('cancellation.json',cancellation),'binding_pair':save('binding.json',{'adapter':adapter,'training_state':state}),
  'dataset_receipt':save('dataset.json',{'selection':selection,'trajectories':[{} for _ in range(77)]})}
 def remote(host,code,*args):
  if code==direct.expanded.HASH_CODE:return {str(path):direct.sha(path) for path in args}
  return []
 module=SimpleNamespace(alive=lambda owner:False,require_stopped=lambda phase:None,remote_json=remote,
                        identity=lambda pid:{'pid':pid},atomic=lambda path,value:None)
 monkeypatch.setattr(direct.ordered,'validate_receipt',lambda receipt,root:receipt['selection'])
 monkeypatch.setattr(direct.supervisor,'validate_release',lambda *args:None)
 return plan,module,save


@pytest.mark.parametrize('count',[2636,2638])
def test_receipt_selection_count_must_match_fixed_plan(direct,boundary,count):
 plan,module,save=boundary
 plan['selection']=dict(plan['selection'],target_count=count)
 plan['dataset_receipt']=save('dataset.json',{'selection':plan['selection'],'trajectories':[{} for _ in range(77)]})
 with pytest.raises(ValueError,match='FIX scope or order changed'):
  direct.validate_boundary(plan,module)


@pytest.mark.skipif(sys.platform=='win32',reason='Spark ownership uses POSIX flock')
def test_reserialized_cancellation_cannot_claim_same_predecessor_twice(direct,boundary,monkeypatch,tmp_path):
 plan,module,save=boundary
 monkeypatch.setattr(direct.supervisor,'recovery_helper',lambda plan:module)
 monkeypatch.setattr(direct.supervisor,'cpu_prefix',lambda plan:[])
 monkeypatch.setattr(direct.supervisor,'check_markers',lambda plan:None)
 monkeypatch.setattr(direct.ordered,'helper',lambda plan:module)
 monkeypatch.setattr(direct.signal,'signal',lambda *args:None)
 calls=[]
 def execute(*args):
  calls.append(args[1])
  return {},{'checkpoint':{'optimizer_step':10097,'cursor':2637}}
 monkeypatch.setattr(direct.supervisor,'execute_phase',execute)
 first=save('direct-plan.json',plan)
 direct.run(SimpleNamespace(plan=Path(first['path']),plan_sha256=first['sha256']))
 claim=tmp_path/'direct-fix-claims'/(plan['checkpoint']['complete_sha256']+'-fix.json')
 original_claim=claim.read_bytes()
 cancellation=direct.expanded.resolve_pin(plan['cancellation'])
 alternate=tmp_path/'reserialized-cancellation.json'
 alternate.write_text(json.dumps(cancellation,sort_keys=True,indent=2)+'\n',encoding='utf-8')
 other_pin=direct.expanded.pin(alternate)
 assert other_pin['sha256']!=plan['cancellation']['sha256']
 assert direct.expanded.resolve_pin(other_pin)==cancellation
 plan=dict(plan,output=str(tmp_path/'other-output'),cancellation=other_pin)
 second=save('other-plan.json',plan)
 with pytest.raises(FileExistsError):
  direct.run(SimpleNamespace(plan=Path(second['path']),plan_sha256=second['sha256']))
 assert len(calls)==1
 assert claim.read_bytes()==original_claim
