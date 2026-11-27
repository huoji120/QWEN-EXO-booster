"""Explicit GPU acceptance of Attention/GDN expansion; test updates are discarded."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from mid_lora_capacity import capacity_binding


def projection_gpu_gate(config, text):
    import torch
    from qwen_exo_booster.native_mid_lora import SharedProjectionLoRA
    from qwen_exo_booster.native_attention_lora_geometry import attention_projection_shapes
    from qwen_exo_booster.native_attention_lora_serving import ProjectionResidual
    checked = set()
    cases = 0
    with torch.no_grad():
        for target, (outputs, inputs) in attention_projection_shapes(config, text).items():
            family = target.rsplit('.', 1)[1]
            if family in checked:
                continue
            checked.add(family)
            base = torch.nn.Linear(inputs, outputs, bias=False, device='cuda', dtype=torch.bfloat16)
            native = SharedProjectionLoRA(base, config, target_name=target)
            native.lora_B.normal_(mean=0., std=.01)
            serving = ProjectionResidual(native.lora_A.detach(), native.lora_B.detach(),
                native.scale, target, ('gpu-gate', 'synthetic-nonzero'))
            for length in (1, 8, 9, 1025):
                x = torch.randn(length, inputs, device='cuda', dtype=torch.bfloat16)
                expected = native(x)
                actual = serving(x, base(x))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        actual = serving(x, base(x))
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replay = serving(x, base(x))
                x.normal_()
                graph.replay()
                torch.testing.assert_close(replay, native(x), rtol=0, atol=0)
                cases += 1
                del graph, replay, x, expected, actual
            del serving, native, base
    gc.collect()
    torch.cuda.empty_cache()
    return {'projection_families': len(checked), 'eager_and_changed_input_graph_cases': cases,
            'full_sglang_generation_verified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--authorize-gpu', action='store_true')
    args = parser.parse_args()
    if not args.authorize_gpu:
        parser.error('GPU authorization required')
    root = Path(args.root).resolve()
    approval = json.loads((root / 'gpu-approval.json').read_text())
    assert approval['authorized'] is True and approval['root'] == str(root)
    import torch
    from transformers import AutoTokenizer
    from qwen_exo_booster.native_mid_lora import MidLoraConfig, load_mid_lora_reference, build_persistent_mid_lora, collect_prefix
    from qwen_exo_booster.native_mid_lora_precision import install_frozen_fp32_accumulation, _forward
    from qwen_exo_booster.native_mid_lora_experiment import _backward, _restore_training_state, _advance_inactive_offsets, _optimizer_parameter_steps
    from qwen_exo_booster.native_long_context_qsa import bounded_qsa
    from qwen_exo_booster.native_precomputed_think import validate_record
    from safetensors import safe_open
    initial = json.loads((root / 'initial-checkpoint/receipt.json').read_text())
    def sha(path):
        with Path(path).open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    assert sha(initial['adapter']) == initial['adapter_sha256']
    assert sha(initial['training_state']) == initial['training_state_sha256']
    state = torch.load(initial['training_state'], map_location='cpu', weights_only=True, mmap=True)
    parent = json.loads((root / 'parent-paths.json').read_text())
    profile = state['training']['profile']
    def config_from(path):
        with safe_open(path, framework='pt', device='cpu') as stream:
            config = json.loads(stream.metadata()['native_mid_lora'])['config']
        config['target_modules'] = tuple(config['target_modules'])
        return MidLoraConfig(**config)
    tokenizer = AutoTokenizer.from_pretrained(profile, local_files_only=True, trust_remote_code=False)
    tokens = tokenizer.encode('Check the calculation carefully and return four. ', add_special_tokens=False)
    short = (tokens * (256 // len(tokens) + 1))[:256]
    report = {'passed': False, 'committed_optimizer_updates': 0, 'cases': [], 'adapter_sha256': initial['adapter_sha256']}
    data = Path(state['training']['prepared_data'])
    report['binding'] = capacity_binding(initial['adapter'], profile, packed_cache_mib=1024,
        long_context=True, query_chunk_size=128, execution_checkpoint_group_size=1,
        offload_checkpoints_runtime=True, data=data, cache=data.parent / 'think-cache.jsonl',
        optimizer_capacity_verified=True)
    def emit(row):
        with (root / 'gpu-gate-events.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
    torch.set_num_threads(2)
    torch.manual_seed(193)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report['serving_projection_gpu'] = projection_gpu_gate(config_from(initial['adapter']),
        json.loads((Path(profile) / 'config.json').read_text())['text_config'])
    emit({'event': 'serving_projection_gpu_passed', **report['serving_projection_gpu']})
    def load(path):
        reference = load_mid_lora_reference(profile, device='cuda:0', dtype=torch.bfloat16)
        reference.native_checkpoint.packed_cache_bytes = 1024 * 1024**2
        install_frozen_fp32_accumulation(reference)
        suffix = build_persistent_mid_lora(reference, config_from(path))
        suffix.load_adapter(path)
        suffix._execution_checkpoint_group_size = 1
        suffix._execution_offload_checkpoints = True
        return reference, suffix
    def logits(reference, suffix):
        with torch.no_grad(), bounded_qsa(reference, query_chunk_size=128):
            ids = torch.tensor([short], device='cuda', dtype=torch.int64)
            hidden = suffix.forward_hidden(collect_prefix(reference, ids, first_layer=16))
            return _forward(hidden[:, -16:], suffix.lm_head.weight).float().cpu()
    reference, suffix = load(parent['adapter'])
    try:
        before = logits(reference, suffix)
    finally:
        suffix.close(); reference.close()
    del reference, suffix
    gc.collect(); torch.cuda.empty_cache()
    reference, suffix = load(initial['adapter'])
    try:
        after = logits(reference, suffix)
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        report['zero_increment_max_abs'] = float((after - before).abs().max())
        emit({'event': 'zero_increment_passed', 'max_abs': report['zero_increment_max_abs']})
        names = list(suffix._adapter_tensors())
        new_names = [name for name in names if '.self_attn.' in name or '.linear_attn.' in name]
        assert len(new_names) == 152
        # Select one complete longest original example. No cropping or source text output.
        data = Path(state['training']['prepared_data'])
        from qwen_exo_booster.native_lazy_training_data import load_prepared_examples_lazy, load_precomputed_thinks_lazy
        examples = load_prepared_examples_lazy(data, profile=profile)
        cache = load_precomputed_thinks_lazy(data.parent / 'think-cache.jsonl', examples,
            prepared_data_sha256=state['training']['prepared_sha256'])
        assembled = None
        for example in examples:
            candidate = validate_record(cache[example.provenance['sample_hash']], example,
                prepared_data_sha256=state['training']['prepared_sha256'])
            if assembled is None or len(candidate['input_ids']) > len(assembled['input_ids']):
                assembled = candidate
        if assembled is None:
            raise ValueError('No complete capacity sample')
        if not 64000 <= len(assembled['input_ids']) <= 65536:
            raise ValueError('Capacity gate requires complete near-64K original example')
        cases = []
        for length in (256, 4096, 8192):
            ids = (tokens * (length // len(tokens) + 1))[:length]
            cases.append({'input_ids': ids, 'labels': [-100] * (length - 128) + ids[-128:]})
        cases.append(assembled)
        for number, case in enumerate(cases):
            suffix.load_adapter(initial['adapter'])
            optimizer = torch.optim.AdamW(list(suffix.adapter_parameters()), lr=1.5e-5,
                betas=(.9, .999), eps=1e-8, weight_decay=0., foreach=False)
            _restore_training_state(copy.deepcopy(state), optimizer, names)
            offsets = dict(state['progress']['parameter_step_offsets'])
            inactive = dict(state['progress']['parameter_inactive_steps'])
            ids = torch.tensor([case['input_ids']], device='cuda', dtype=torch.int64)
            labels = torch.tensor([case['labels']], device='cuda', dtype=torch.int64)
            torch.cuda.reset_peak_memory_stats(); begin = time.monotonic()
            emit({'event': 'case_start', 'case': number, 'tokens': ids.shape[1]})
            with bounded_qsa(reference, query_chunk_size=128):
                metrics = _backward(reference, suffix, ids, labels, clip_norm=1.)
            gradients = {}
            for name, parameter in suffix._adapter_tensors().items():
                if name in new_names and name.endswith('.lora_B'):
                    assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                    gradients[name] = float(parameter.grad.abs().sum())
            assert len(gradients) == 76 and all(math.isfinite(value) and value > 0 for value in gradients.values())
            optimizer.step()
            _advance_inactive_offsets(suffix, offsets, inactive)
            steps = _optimizer_parameter_steps(optimizer, names, state['progress']['optimizer_session_step'] + 1, offsets)
            assert all(steps[names.index(name)] == 1 for name in new_names)
            assert all(bool(torch.isfinite(parameter).all()) for parameter in suffix.adapter_parameters())
            torch.cuda.synchronize()
            row = {'event': 'capacity_case', 'case': number, 'tokens': ids.shape[1],
                'seconds': time.monotonic() - begin, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'new_B_gradient_l1': gradients, **metrics}
            report['cases'].append(row)
            (root / 'capacity-progress.json').write_text(json.dumps(report, indent=2))
            emit(row)
            suffix.zero_grad(set_to_none=True)
            del optimizer, ids, labels
            gc.collect(); torch.cuda.empty_cache()
        report['binding']['max_tested_tokens'] = max(case['tokens'] for case in report['cases'])
        report['passed'] = True
        (root / 'capacity-verified.json').write_text(json.dumps(report, indent=2))
        emit({'event': 'gpu_gate_passed', 'committed_optimizer_updates': 0})
    finally:
        suffix.close(); reference.close()


if __name__ == '__main__':
    main()
