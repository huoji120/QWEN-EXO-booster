"""Explicitly cancel an uncommitted replay and transfer once to ordered FIX.

Reuses the verified single-phase controller, independent monitor and bounded
OOM recovery. Never rewrites a prior plan or clears its stop marker.
"""
import argparse,json,os,signal,time,uuid
from pathlib import Path
import supervise_spark_expanded_training as supervisor
import run_spark_expanded_continuation as expanded
import run_spark_ordered_corpus as ordered
from resume_spark_truncated_replay import require,load,sha,owner_lock
SCHEMA='spark-direct-fix-v1'

def validate_boundary(plan,module):
    cancellation=expanded.resolve_pin(plan['cancellation'])
    require(cancellation['schema']=='spark-replay-cancellation-v1' and cancellation['cancel_replay'] is True,'Explicit replay cancellation required')
    old=expanded.resolve_pin(cancellation['supervisor_plan'])
    replay=expanded.resolve_pin(cancellation['replay_plan'])
    phase=expanded.resolve_pin(cancellation['replay_phase'])
    require(replay['name']=='replay' and replay['base_step']==7460 and replay['target_step']==7549,'Wrong replay scope')
    require(phase['status'] in ('failed','stopped') and not any(module.alive(phase.get(k)) for k in ('owner','controller','watchdog')),'Replay still has live owners')
    require((Path(old['output'])/'STOP').exists() and (Path(replay['output'])/'STOP').exists(),'Old replay stop markers missing')
    require(phase['parent_checkpoint']==plan['checkpoint'],'Replay parent differs')
    module.require_stopped(phase)
    code="import json;from pathlib import Path;import sys;print(json.dumps([p.name for p in Path(sys.argv[1]).glob('step-*/COMPLETE.json')]))"
    for host in plan['options']['hosts']:
        require(module.remote_json(host,code,Path(plan['root'])/'runs'/replay['run_id'])==[],'Replay committed; refusing implicit rollback')
    final=expanded.resolve_pin(cancellation['remaining_final'])
    require(final['state']=='verified_completed' and final['checkpoint']==plan['checkpoint'],'Remaining batch not independently complete')
    checkpoint=plan['checkpoint'];manifest=expanded.pinned(Path(checkpoint['directory'])/'COMPLETE.json',checkpoint['complete_sha256'])
    require(checkpoint['optimizer_step']==7460 and checkpoint['cursor']==89 and manifest['progress']['optimizer_step']==7460 and manifest['progress']['next_sample_index']==89,'Wrong direct transfer boundary')
    files={str(Path(checkpoint['directory'])/r['file']):r['sha256'] for r in manifest['shards']}
    require(all(sha(p)==h for p,h in files.items()),'Collected parent owners differ')
    for rank,host in enumerate(plan['options']['hosts']):
        r=manifest['shards'][rank];p=str(Path(checkpoint['directory'])/r['file'])
        require(module.remote_json(host,expanded.HASH_CODE,p)=={p:r['sha256']},'Remote parent owner differs')
    receipt=expanded.resolve_pin(plan['binding_pair'])
    require(manifest['source']=={'adapter_sha256':receipt['adapter']['sha256'],'state_sha256':receipt['training_state']['sha256']},'Binding pair differs from current parent')
    for key in ('adapter','training_state'):require(sha(receipt[key]['path'])==receipt[key]['sha256'],'Binding pair changed')
    data=expanded.resolve_pin(plan['dataset_receipt'])
    selection=ordered.validate_receipt(data,Path(plan['root']))
    require(selection==plan['selection'] and selection['target_count']==plan['target_count']==2637 and len(data['trajectories'])==77,'FIX scope or order changed')
    require(plan['base_step']==7460 and plan['target_step']==10097,'Unexpected extra epoch')
    supervisor.validate_release(plan,module)
    for host in plan['options']['hosts']:
        files={plan['selection'][key]:plan['selection'][key+'_sha256'] for key in ('data','precomputed_think','sample_order')}
        require(module.remote_json(host,expanded.HASH_CODE,*files)==files,'Remote prepared corpus differs')
    return receipt

def phase_plan(plan,checkpoint,cursor,action,policy,retries):
    rid='direct-fix-'+uuid.uuid4().hex[:12]
    return dict(plan,name='fix',run_id=rid,output=str(Path(plan['output'])/rid),supervisor_output=plan['output'],
        checkpoint=checkpoint,start_cursor=cursor,epoch_action=action,window=262144,
        options=dict(plan['options'],query_chunk_size=policy[0],output=str(Path(plan['output'])/rid)),
        recovery_index=retries,reduced_layer_coverage={'first_layer':16,'last_layer':policy[1]})

def run(cli):
    plan=expanded.pinned(cli.plan,cli.plan_sha256)
    require(plan['schema']==SCHEMA and plan['runner_sha256']==sha(__file__),'Direct FIX runner changed')
    output=Path(plan['output']);require(not output.exists(),'Refusing duplicate direct transfer')
    module=supervisor.recovery_helper(plan)
    receipt=validate_boundary(plan,module);supervisor.cpu_prefix(plan)
    supervisor.check_markers(plan)
    output.mkdir(mode=0o700)
    with owner_lock(output):
        expanded.exclusive_json(output/'plan.json',plan)
        claims=Path(plan['root'])/'direct-fix-claims';claims.mkdir(exist_ok=True)
        # Claim the validated predecessor and destination phase, not the receipt's
        # serialization: reformatting cancellation evidence cannot authorize replay.
        expanded.exclusive_json(claims/(plan['checkpoint']['complete_sha256']+'-fix.json'),{'plan':expanded.pin(output/'plan.json'),'owner':module.identity(os.getpid())})
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:(output/'STOP').touch(exist_ok=True))
        checkpoint=plan['checkpoint'];cursor=0;action='transfer';retries=0
        manifest=load(Path(checkpoint['directory'])/'COMPLETE.json');policy=(manifest['training']['context_query_chunk_size'],manifest['adapter_metadata']['config']['last_layer'])
        while True:
            supervisor.check_markers(plan)
            current=phase_plan(plan,checkpoint,cursor,action,policy,retries)
            state,closure=supervisor.execute_phase(module,current,receipt,plan)
            if closure:
                require(closure['checkpoint']['optimizer_step']==10097 and closure['checkpoint']['cursor']==2637,'Wrong terminal cursor')
                ordered.helper(plan).atomic(output/'final.json',{'state':'verified_completed','replay_cancelled':True,'recovery_count':retries,'phase':closure,'policy':list(policy)})
                return
            supervisor.check_markers(plan)
            require(state.get('oom_evidence'),'No confirmed OOM; no automatic retry')
            checkpoint,committed,_=supervisor.reconcile(module,current,state)
            if committed:cursor=checkpoint['cursor'];action=None
            policy=supervisor.next_policy(*policy);retries+=1
            checkpoint,receipt,_=supervisor.migrate(module,plan,checkpoint,output/('migration-'+str(retries)),policy)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--authorize-direct-transfer',action='store_true',required=True);a=p.parse_args()
    try:run(a)
    except BaseException as e:
        plan=expanded.pinned(a.plan,a.plan_sha256);out=Path(plan['output']);out.mkdir(exist_ok=True)
        supervisor.evidence.atomic(out/'failure.json',{'schema':SCHEMA,'error_type':type(e).__name__,'automatic_restart':False,'observed_at':time.time()});raise
if __name__=='__main__':main()
