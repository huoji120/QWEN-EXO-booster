"""CPU admission for GPU capacity receipts, separate from numerical resume validity."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def adapter_contract(path):
    from safetensors import safe_open
    with safe_open(str(path), framework='pt', device='cpu') as source:
        metadata = json.loads((source.metadata() or {}).get('native_mid_lora', 'null'))
        if not isinstance(metadata, dict) or metadata.get('adapter_dtype') != 'torch.float32':
            raise ValueError('Capacity adapter metadata missing or unsupported')
        shapes = metadata.get('shapes')
        if not isinstance(shapes, dict) or set(source.keys()) != set(shapes):
            raise ValueError('Capacity adapter tensor set mismatch')
        for name, shape in shapes.items():
            tensor = source.get_slice(name)
            if tensor.get_shape() != shape or tensor.get_dtype() != 'F32':
                raise ValueError('Capacity adapter tensor geometry mismatch')
    return metadata


def execution_policy(config, *, packed_cache_mib, long_context=False,
                     query_chunk_size=128, execution_checkpoint_group_size=2,
                     offload_checkpoints_runtime=False, reference_dtype='bfloat16',
                     fp32_linear_accumulation=True, device='cuda:0'):
    return {'batch_size': 1, 'device': device, 'reference_dtype': reference_dtype,
            'fp32_linear_accumulation': fp32_linear_accumulation,
            'packed_cache_mib': packed_cache_mib,
            'checkpoint_group_size': execution_checkpoint_group_size if long_context else config['checkpoint_group_size'],
            'offload_checkpoints': offload_checkpoints_runtime if long_context else config['offload_checkpoints'],
            'query_chunk_size': query_chunk_size if long_context else None,
            'optimizer': 'AdamW-foreach-false', 'bf16_reduced_precision_reduction': False}


def physical_gpu_identity(device):
    """Query CUDA's actual logical-device mapping, only after explicit GPU approval.

    CUDA resolves CUDA_VISIBLE_DEVICES (including UUID/MIG selections); never
    equate its logical index with an nvidia-smi physical index. No model/tensor
    is allocated, but querying properties may initialize the CUDA runtime.
    """
    import torch
    selected = torch.device(device)
    if selected.type != 'cuda' or selected.index is None:
        raise ValueError('Capacity requires an explicit CUDA device index')
    properties = torch.cuda.get_device_properties(selected)
    uuid = getattr(properties, 'uuid', None)
    if uuid is None or not str(uuid).strip():
        raise ValueError('Physical GPU UUID unavailable; capacity identity cannot be established')
    return {'uuid': str(uuid), 'name': properties.name,
            'total_memory_bytes': properties.total_memory,
            'compute_capability': [properties.major, properties.minor],
            'multiprocessor_count': properties.multi_processor_count}


def validate_capacity_gpu(report, device):
    """Authorized launcher check, deliberately separate from CPU admission."""
    tested = report.get('binding', {}).get('physical_gpu')
    if not isinstance(tested, dict) or not tested.get('uuid'):
        raise ValueError('Missing tested physical GPU identity')
    if physical_gpu_identity(device) != tested:
        raise ValueError('Physical GPU differs from the tested capacity device')


def capacity_binding(adapter, profile, *, packed_cache_mib, long_context=False,
                     query_chunk_size=128, execution_checkpoint_group_size=2,
                     offload_checkpoints_runtime=False, data=None, cache=None,
                     optimizer_capacity_verified=False):
    """Capture before the GPU gate; distinguish backward-only from Adam capacity."""
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    metadata = adapter_contract(adapter)
    if metadata['identity'] != NativePLEIdentity.from_profile(profile).to_dict():
        raise ValueError('Capacity adapter base identity mismatch')
    return {'schema': 'native-mid-lora-capacity-v1',
            'tested_adapter_sha256': sha256(adapter), 'adapter': metadata,
            'physical_gpu': physical_gpu_identity('cuda:0'),
            'execution': execution_policy(metadata['config'], packed_cache_mib=packed_cache_mib,
                long_context=long_context, query_chunk_size=query_chunk_size,
                execution_checkpoint_group_size=execution_checkpoint_group_size,
                offload_checkpoints_runtime=offload_checkpoints_runtime),
            'optimizer_capacity_verified': optimizer_capacity_verified,
            'prepared_data_sha256': sha256(data) if data is not None else None,
            'precomputed_think_sha256': sha256(cache) if cache is not None else None}


def parse_training_argv(argv):
    from run_mid_lora_experiment import build_parser
    # Do not accept a receipt for an arbitrary subprocess or a different CLI.
    if (not isinstance(argv, list) or len(argv) < 3
            or any(not isinstance(value, str) for value in argv)
            or Path(argv[1]).resolve() != Path(__file__).with_name('run_mid_lora_experiment.py').resolve()):
        raise ValueError('Capacity receipt requires the native training entry point')
    args = build_parser().parse_args(argv[2:])
    if (args.mode != 'experiment' or not args.authorize_gpu or not args.authorize_training
            or tuple(args.arms) != ('self_think_sft',) or not args.initial_adapter
            or not args.data or not args.precomputed_think or not args.precomputed_think_source
            or args.heldout_limit != 0 or args.generation_mode != 'fresh'
            or args.allow_numeric_drift_research or args.generation_expert_backend != 'reference'):
        raise ValueError('Capacity receipt covers fixed-cache single-arm training, not generation')
    return args




def validate_capacity(report, argv):
    from qwen_exo_booster.native_mid_lora import MidLoraConfig
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity
    args = parse_training_argv(argv)
    binding = report.get('binding', {})
    if (report.get('passed') is not True or binding.get('schema') != 'native-mid-lora-capacity-v1'
            or binding.get('optimizer_capacity_verified') is not True):
        raise ValueError('Missing bound training-capacity receipt; backward-only or legacy passed is insufficient')
    tested_digest = binding.get('tested_adapter_sha256')
    if (not isinstance(tested_digest, str) or len(tested_digest) != 64
            or any(c not in '0123456789abcdef' for c in tested_digest)):
        raise ValueError('Missing tested adapter SHA256')
    metadata = adapter_contract(args.initial_adapter)
    if metadata != binding.get('adapter') or metadata['identity'] != NativePLEIdentity.from_profile(args.profile).to_dict():
        raise ValueError('Capacity adapter topology or base identity mismatch')
    if args.long_context:
        from qwen_exo_booster.native_mid_lora_experiment import _long_context_adapter_config
        config = _long_context_adapter_config(args.initial_adapter)
    else:
        config = MidLoraConfig(first_layer=args.first_layer, last_layer=args.last_layer,
            rank=args.rank, alpha=args.alpha, routed_rank=args.routed_rank, routed_alpha=args.routed_alpha,
            attention_rank=args.attention_rank, attention_alpha=args.attention_alpha,
            target_modules=tuple(args.target_modules), checkpoint_group_size=args.checkpoint_group_size,
            offload_checkpoints=args.offload_checkpoints)
    if config.to_dict() != metadata['config']:
        raise ValueError('Capacity training adapter configuration mismatch')
    execution = execution_policy(config.to_dict(), packed_cache_mib=args.packed_cache_mib,
        long_context=args.long_context, query_chunk_size=args.query_chunk_size,
        execution_checkpoint_group_size=args.execution_checkpoint_group_size,
        offload_checkpoints_runtime=args.offload_checkpoints_runtime,
        reference_dtype=args.reference_dtype, fp32_linear_accumulation=args.fp32_linear_accumulation,
        device=args.device)
    if execution != binding.get('execution'):
        raise ValueError('Capacity execution settings mismatch')
    digest = sha256(args.initial_adapter)
    if digest != binding.get('tested_adapter_sha256'):
        # Capacity depends on topology, not trained weight values. A later checkpoint
        # must be explicitly resumed; this is not proof of optimizer/RNG correctness.
        if not args.resume_training_state:
            raise ValueError('Different adapter requires an explicit same-topology continuation')
        import torch
        state = torch.load(args.resume_training_state, map_location='cpu', weights_only=True, mmap=True)
        if (state.get('schema') != 'native-mid-lora-training-state-v1'
                or state.get('adapter_sha256') != digest
                or state.get('training', {}).get('config') != metadata['config']):
            raise ValueError('Capacity continuation companion mismatch')
        del state
    tested = binding.get('max_tested_tokens')
    if type(tested) is not int or tested < 2:
        raise ValueError('Missing tested context capacity')
    # Current gates scan their complete fixed-cache dataset for the longest case.
    # A dataset transfer needs new evidence, not a guessed token bound.
    if (args.precomputed_think_manifest is not None
            or sha256(args.data) != binding.get('prepared_data_sha256')
            or sha256(args.precomputed_think_source) != binding.get('prepared_data_sha256')
            or sha256(args.precomputed_think) != binding.get('precomputed_think_sha256')):
        raise ValueError('Capacity dataset/cache identity mismatch; revalidate transferred data')
    return args
