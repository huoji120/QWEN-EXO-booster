"""Explicitly authorized GPU acceptance for a prepared shared-MLP expansion.

Never controls services or starts training. Run only inside an approved isolated
GPU window. No optimizer update or checkpoint publication occurs here.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
from mid_lora_capacity import capacity_binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--authorize-gpu', action='store_true')
    args = parser.parse_args()
    if not args.authorize_gpu:
        parser.error('GPU verification requires fresh explicit authorization')
    root = Path(args.root)
    approval = root / 'gpu-approval.json'
    if not approval.exists():
        parser.error('Missing explicit GPU-window approval receipt')
    permission = json.loads(approval.read_text())
    if permission.get('authorized') is not True or permission.get('root') != str(root.resolve()):
        parser.error('Invalid GPU-window approval receipt')
    import hashlib
    import torch
    from transformers import AutoTokenizer
    from qwen_exo_booster.native_mid_lora import (
        MidLoraConfig, SharedProjectionLoRA, load_mid_lora_reference,
        build_persistent_mid_lora, collect_prefix, _targets,
    )
    from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation, _forward
    from qwen_exo_booster.native_mid_lora_experiment import _backward
    receipt = json.loads((root / 'expanded-checkpoint/receipt.json').read_text())
    def sha(path):
        with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    if sha(receipt['adapter']) != receipt['adapter_sha256'] or sha(receipt['training_state']) != receipt['training_state_sha256']:
        raise ValueError('Prepared checkpoint changed')
    state = torch.load(receipt['training_state'], map_location='cpu', weights_only=True)
    profile = state['training']['profile']
    parent = state['expansion_provenance']['adapter_path']
    if sha(parent) != receipt['source_adapter_sha256']:
        raise ValueError('Parent adapter changed')
    torch.manual_seed(193)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = suffix = None
    report = {'passed': False, 'optimizer_updates': 0, 'cases': [],
              'adapter_sha256': receipt['adapter_sha256'],
              'binding': capacity_binding(receipt['adapter'], profile, packed_cache_mib=256)}
    try:
        model = load_mid_lora_reference(profile, device='cuda:0', dtype=torch.bfloat16)
        install_frozen_fp32_accumulation(model)
        suffix = build_persistent_mid_lora(model, MidLoraConfig(rank=32, alpha=16.))
        suffix.load_adapter(parent)
        tokenizer = AutoTokenizer.from_pretrained(profile, local_files_only=True, trust_remote_code=False)
        tokens = tokenizer.encode('Synthetic numerical consistency check. Return the number four. ', add_special_tokens=False)
        ids = torch.tensor([(tokens * (256 // len(tokens) + 1))[:256]], device='cuda', dtype=torch.int64)
        def logits():
            with torch.no_grad():
                prefix = collect_prefix(model, ids, first_layer=16)
                hidden = suffix.forward_hidden(prefix)
                return _forward(hidden[:, -16:], suffix.lm_head.weight).float().cpu()
        before = logits()
        config = MidLoraConfig(rank=32, alpha=16., target_modules=('gate_proj','up_proj','down_proj'))
        for layer in suffix.layers[:16]:
            for name in ('gate_proj', 'up_proj'):
                setattr(layer.mlp.shared_expert, name,
                        SharedProjectionLoRA(getattr(layer.mlp.shared_expert, name), config))
        suffix.config = config
        suffix.target_names = _targets(config)
        suffix.load_adapter(receipt['adapter'])
        after = logits()
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        report['initial_logits_max_abs_error'] = float((after-before).abs().max())
        report['initial_greedy_equal'] = bool(torch.equal(after.argmax(-1), before.argmax(-1)))
        for length in (256, 4096, 8192, 32768):
            x = torch.tensor([(tokens * (length // len(tokens) + 1))[:length]], device='cuda', dtype=torch.int64)
            labels = torch.full_like(x, -100)
            labels[:, -min(length//2, 256):] = x[:, -min(length//2, 256):]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            metrics = _backward(model, suffix, x, labels, clip_norm=1.)
            gradients = {}
            for target, module in zip(suffix.target_names, suffix._adapters()):
                gradient = module.lora_B.grad
                if gradient is None or not torch.isfinite(gradient).all():
                    raise FloatingPointError('Missing or nonfinite projection gradient')
                gradients[target] = float(gradient.abs().sum())
            if not math.isfinite(metrics['loss']) or any(v <= 0 for v in gradients.values()):
                raise FloatingPointError('Loss or projection-gradient gate failed')
            torch.cuda.synchronize()
            row = {'tokens':length, 'seconds':time.monotonic()-start,
                   'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                   'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                   'projection_B_gradient_l1':gradients, **metrics}
            report['cases'].append(row)
            (root/'capacity-progress.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(row),flush=True)
            suffix.zero_grad(set_to_none=True)
            del x, labels
        report['binding']['max_tested_tokens'] = max(case['tokens'] for case in report['cases'])
        report['passed'] = True
        (root/'capacity-verified.json').write_text(json.dumps(report,indent=2))
    finally:
        if suffix is not None:suffix.close()
        if model is not None:model.close()
    print(json.dumps({'passed':report['passed'],'optimizer_updates':0}),flush=True)


if __name__ == '__main__':
    main()
