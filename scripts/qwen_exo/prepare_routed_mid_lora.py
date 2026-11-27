"""Expand a preserved shared-MLP checkpoint with independent routed-expert LoRA.
CPU-only; does not train, mutate the parent, reset old Adam, or change the dataset.
The private output directory must be outside the source tree and must not exist.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,os
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def prepare(parent_receipt, output):
    if torch.cuda.is_initialized():raise RuntimeError('Migration must not initialize CUDA')
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Private migration output must remain outside the source tree')
    receipt=json.loads(Path(parent_receipt).read_text());archive=Path(receipt['parent_archive'])
    adapter=archive/Path(receipt['checkpoint']).name;companion=archive/Path(receipt['optimizer_checkpoint']).name
    if sha(adapter)!=receipt['adapter_sha256'] or sha(companion)!=receipt['optimizer_sha256']:raise ValueError('Parent SHA mismatch')
    state=torch.load(companion,map_location='cpu',weights_only=True)
    with safe_open(str(adapter),framework='pt',device='cpu') as f:
        metadata=json.loads(f.metadata()['native_mid_lora']);tensors={name:f.get_tensor(name) for name in f.keys()}
    if metadata['schema']!='native-mid-lora-shared-mlp-v4-fp32-block8' or metadata['config']!=state['training']['config']:raise ValueError('Expected shared-only v4 parent')
    cfg=metadata['config'];profile=Path(state['training']['profile']);text=json.loads((profile/'config.json').read_text())['text_config']
    if (cfg['rank'],cfg['alpha'],cfg['first_layer'],cfg['last_layer'],cfg['target_modules'])!=(32,16.,16,31,['gate_proj','up_proj','down_proj']):raise ValueError('Parent geometry mismatch')
    if text['num_experts']!=512 or text['hidden_size']!=2560 or text['moe_intermediate_size']!=640:raise ValueError('Base expert geometry mismatch')
    if state['adapter_sha256']!=receipt['adapter_sha256'] or state['progress']['optimizer_step']!=receipt['optimizer_step']:raise ValueError('Optimizer binding mismatch')
    names=state['parameter_names'];groups=state['optimizer']['param_groups'];session=state['progress']['optimizer_session_step'];offsets=dict(state['progress']['parameter_step_offsets'])
    if len(groups)!=1 or len(names)!=96 or set(names)!=set(tensors):raise ValueError('Unexpected parent parameter set')
    by_name=dict(zip(names,groups[0]['params']))
    if len(set(by_name.values()))!=96 or set(by_name.values())!=set(state['optimizer']['state']):raise ValueError('Optimizer parameter index mismatch')
    for name in names:
        value=state['optimizer']['state'][by_name[name]];tensor=tensors[name]
        if value['step'].item()!=session-offsets[name] or not torch.isfinite(tensor).all():raise ValueError('Invalid parent state age or tensor')
        for key in ('exp_avg','exp_avg_sq'):
            v=value[key]
            if v.shape!=tensor.shape or v.dtype!=torch.float32 or not torch.isfinite(v).all():raise ValueError('Invalid parent Adam moment')
        if (value['exp_avg_sq']<0).any():raise ValueError('Invalid parent Adam variance')
    shared_targets=list(metadata['targets']);shared_names=[n+s for n in shared_targets for s in ('.lora_A','.lora_B')]
    if shared_names!=names:raise ValueError('Parent shared ordering changed')
    ordered={name:tensors[name] for name in names};new_states={i:state['optimizer']['state'][by_name[name]] for i,name in enumerate(names)};birth=dict(offsets);inactive={};targets=list(shared_targets)
    generator=torch.Generator(device='cpu').manual_seed(193);rank=4
    for layer in range(16,32):
        for expert in range(text['num_experts']):
            for projection in ('gate_proj','up_proj','down_proj'):
                name=f'model.layers.{layer}.mlp.experts.{expert}.{projection}';targets.append(name)
                input_dim,output_dim=(640,2560) if projection=='down_proj' else (2560,640)
                a=torch.empty((rank,input_dim),dtype=torch.float32);torch.nn.init.kaiming_uniform_(a,a=math.sqrt(5),generator=generator)
                b=torch.zeros((output_dim,rank),dtype=torch.float32)
                for suffix,value in (('.lora_A',a),('.lora_B',b)):
                    key=name+suffix;identifier=len(ordered);ordered[key]=value;offsets[key]=session;birth[key]=session;inactive[key]=0
                    new_states[identifier]={'step':torch.zeros_like(state['optimizer']['state'][groups[0]['params'][0]]['step']),'exp_avg':torch.zeros_like(value),'exp_avg_sq':torch.zeros_like(value)}
    metadata=copy.deepcopy(metadata);metadata.update(schema='native-mid-lora-shared-routed-v5-fp32-block8',targets=targets,shapes={n:list(v.shape) for n,v in ordered.items()});metadata['config'].update(routed_rank=4,routed_alpha=8.0)
    output.mkdir(parents=True,exist_ok=False);out=output/'initial.safetensors';temp=out.with_suffix('.safetensors.partial');save_file(ordered,str(temp),metadata={'native_mid_lora':json.dumps(metadata,sort_keys=True)})
    with temp.open('rb') as f:os.fsync(f.fileno())
    temp.replace(out)
    state['adapter_path']=str(out.resolve());state['adapter_sha256']=sha(out);state['parameter_names']=list(ordered);state['optimizer']['state']=new_states;state['optimizer']['param_groups'][0]['params']=list(range(len(ordered)))
    state['progress'].update(parameter_step_offsets=offsets,parameter_birth_steps=birth,parameter_inactive_steps=inactive)
    state['training']['config']=metadata['config']
    state['expansion_provenance']={'schema':'native-routed-expert-expansion-v1','parent_archive':str(archive),'parent_adapter_sha256':receipt['adapter_sha256'],'parent_optimizer_sha256':receipt['optimizer_sha256'],'parent_step':receipt['optimizer_step'],'parent_cursor':receipt['dataset_updates'],'parent_session_step':session,'routed_rank':4,'routed_alpha':8.0,'router_frozen':True,'new_B_zero':True,'new_A_seed':193,'same_dataset_epoch_restart_required':True}
    stateout=output/'initial.training.pt';temporary=stateout.with_suffix('.pt.partial')
    with temporary.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    temporary.replace(stateout)
    result={'schema':'routed-lora-migration-receipt-v1','adapter':str(out.resolve()),'adapter_sha256':sha(out),'training_state':str(stateout.resolve()),'training_state_sha256':sha(stateout),'parent_step':receipt['optimizer_step'],'parent_dataset_updates':receipt['dataset_updates'],'parent_session_step':session,'existing_parameter_tensors':96,'new_parameter_tensors':len(ordered)-96,'total_trainable_parameters':sum(v.numel() for v in ordered.values()),'routed_parameters':sum(v.numel() for n,v in ordered.items() if '.experts.' in n),'checkpoint_pair_bytes':out.stat().st_size+stateout.stat().st_size,'new_optimizer_step':0,'router_frozen':True,'cuda_initialized':torch.cuda.is_initialized(),'training_started':False,'prepared_data_sha256':state['training']['prepared_sha256']}
    (output/'receipt.json').write_text(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-receipt',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(prepare(a.parent_receipt,a.output)),flush=True)


if __name__=='__main__':main()
