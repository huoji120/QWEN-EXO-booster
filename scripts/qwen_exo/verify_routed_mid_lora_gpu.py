"""GPU acceptance for current shared adapter plus zero-increment rank4 experts.
All optimizer steps here are discarded; training begins from the untouched migrated pair.
"""
import argparse,copy,gc,hashlib,json,math,time
from pathlib import Path
from mid_lora_capacity import capacity_binding


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--authorize-gpu',action='store_true');args=parser.parse_args()
    if not args.authorize_gpu:parser.error('Explicit GPU authorization required')
    root=Path(args.root).resolve();approval=json.loads((root/'gpu-approval.json').read_text());assert approval['authorized'] is True and approval['root']==str(root)
    import torch
    from transformers import AutoTokenizer
    from qwen_exo_booster.native_mid_lora import MidLoraConfig,_targets,load_mid_lora_reference,build_persistent_mid_lora,collect_prefix
    from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation,_forward
    from qwen_exo_booster.native_mid_lora_experiment import _backward,_restore_training_state,_advance_inactive_offsets,_optimizer_parameter_steps
    from qwen_exo_booster.native_mid_lora_self_think import example_from_record
    from qwen_exo_booster.native_precomputed_think import validate_record
    initial=json.loads((root/'initial-checkpoint/receipt.json').read_text());parent=json.loads((root/'parent-receipt.json').read_text());parent_adapter=Path(parent['parent_archive'])/Path(parent['checkpoint']).name
    state=torch.load(initial['training_state'],map_location='cpu',weights_only=True);profile=state['training']['profile'];data=Path(state['training']['prepared_data']);cache=data.parent/'think-cache.jsonl';longest=None
    binding = capacity_binding(initial['adapter'], profile, packed_cache_mib=8192,
        data=data, cache=cache, optimizer_capacity_verified=True)
    with data.open() as ps,cache.open() as cs:
        import itertools
        for a,b in itertools.zip_longest(ps,cs):
            assert a is not None and b is not None
            example=example_from_record(json.loads(a));record=json.loads(b);length=len(example.question_input_ids)+len(record['token_ids'])+len(example.answer_suffix_ids)
            if longest is None or length>longest[0]:
                assembled=validate_record(record,example,prepared_data_sha256=state['training']['prepared_sha256']);longest=(len(assembled['input_ids']),assembled,example.provenance['sample_hash'])
    assert longest[0]>=32000 and longest[0]<=32768
    torch.manual_seed(193);torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;reference=suffix=None
    report={'passed':False,'optimizer_steps_committed':0,'cases':[],'parent_step':parent['optimizer_step'],'router_frozen':True,'routed_rank':4,'routed_alpha':8.0}
    report['binding'] = binding
    def emit(row):
        with (root/'gpu-gate-events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush()
        print(json.dumps(row),flush=True)
    def router_digest():
        h=hashlib.sha256()
        for layer in reference.model.layers:
            for n,p in layer.mlp.gate.named_parameters():
                assert not p.requires_grad and p.grad is None;h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    try:
        reference=load_mid_lora_reference(profile,device='cuda:0',dtype=torch.bfloat16);reference.native_checkpoint.packed_cache_bytes=8192*1024**2;install_frozen_fp32_accumulation(reference)
        shared=MidLoraConfig(rank=32,alpha=16.,target_modules=('gate_proj','up_proj','down_proj'));suffix=build_persistent_mid_lora(reference,shared);suffix.load_adapter(parent_adapter)
        tokenizer=AutoTokenizer.from_pretrained(profile,local_files_only=True,trust_remote_code=False);tokens=tokenizer.encode('Synthetic native model gradient and checkpoint validation. Return four. ',add_special_tokens=False);short=(tokens*(256//len(tokens)+1))[:256];x=torch.tensor([short],device='cuda',dtype=torch.int64)
        def logits():
            with torch.no_grad():
                prefix=collect_prefix(reference,x,first_layer=16);hidden=suffix.forward_hidden(prefix);return _forward(hidden[:,-16:],suffix.lm_head.weight).float().cpu()
        before=logits();router_before=router_digest();config=MidLoraConfig(rank=32,alpha=16.,target_modules=('gate_proj','up_proj','down_proj'),routed_rank=4,routed_alpha=8.)
        for layer in suffix.layers[:16]:layer.mlp.experts.attach_lora(4,8.,device='cuda:0')
        suffix.config=config;suffix.target_names=_targets(config,reference.config.num_experts);suffix.load_adapter(initial['adapter']);after=logits();torch.testing.assert_close(after,before,rtol=0,atol=0);assert router_digest()==router_before
        report['initial_logits_max_abs_error']=float((after-before).abs().max());emit({'event':'zero_increment_passed','max_abs_error':report['initial_logits_max_abs_error'],'trainable_parameters':sum(p.numel() for p in suffix.adapter_parameters())})
        cases=[{'input_ids':short,'labels':[-100]*128+short[128:]},longest[1]];names=list(suffix._adapter_tensors())
        for number,case in enumerate(cases):
            if number:suffix.load_adapter(initial['adapter'])
            optimizer=torch.optim.AdamW(list(suffix.adapter_parameters()),lr=state['training']['learning_rate'],betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
            _restore_training_state(copy.deepcopy(state),optimizer,names);offsets=dict(state['progress']['parameter_step_offsets']);inactive=dict(state['progress']['parameter_inactive_steps'])
            x=torch.tensor([case['input_ids']],device='cuda',dtype=torch.int64);labels=torch.tensor([case['labels']],device='cuda',dtype=torch.int64);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.monotonic()
            metrics=_backward(reference,suffix,x,labels,clip_norm=1.);active=suffix.active_parameter_names();routed_active=active&suffix.optional_parameter_names();assert routed_active
            group_gradients={}
            for name,p in suffix._adapter_tensors().items():
                if name in routed_active and name.endswith('.lora_B'):
                    pieces=name.split('.');key=f'layer{pieces[2]}.{pieces[-2]}'
                    value=p.grad.detach().abs().sum()
                    group_gradients[key]=value if key not in group_gradients else group_gradients[key]+value
            gradient_keys=sorted(group_gradients)
            gradient_values=torch.stack([group_gradients[k] for k in gradient_keys]).cpu().tolist()
            assert len(gradient_values)==48 and all(math.isfinite(v) and v>0 for v in gradient_values)
            optimizer.step();_advance_inactive_offsets(suffix,offsets,inactive);session=state['progress']['optimizer_session_step']+1;steps=_optimizer_parameter_steps(optimizer,names,session,offsets)
            assert router_digest()==router_before;torch.cuda.synchronize()
            row={'event':'capacity_update','case':number,'tokens':len(case['input_ids']),'seconds':time.monotonic()-begin,'routed_active_parameter_tensors':len(routed_active),'routed_inactive_parameter_tensors':len(suffix.optional_parameter_names()-active),'peak_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3,'peak_reserved_GiB':torch.cuda.max_memory_reserved()/1024**3,'optimizer_step_min':min(steps),'optimizer_step_max':max(steps),**metrics}
            row['routed_B_gradient_l1_by_layer_projection']=dict(zip(gradient_keys,gradient_values))
            assert math.isfinite(row['loss']) and row['gradient_norm_before_clip']>0 and row['peak_reserved_GiB']<90
            report['cases'].append(row);emit(row);(root/'gpu-gate-progress.json').write_text(json.dumps(report,indent=2));suffix.zero_grad(set_to_none=True);del optimizer,labels,group_gradients;gc.collect();torch.cuda.empty_cache()
        report['binding']['max_tested_tokens'] = max(case['tokens'] for case in report['cases'])
        report['passed']=True;(root/'capacity-verified.json').write_text(json.dumps(report,indent=2));emit({'event':'gpu_gate_passed','cases':len(report['cases']),'optimizer_steps_committed':0})
    finally:
        if suffix is not None:suffix.close()
        if reference is not None:reference.close()


if __name__=='__main__':main()
