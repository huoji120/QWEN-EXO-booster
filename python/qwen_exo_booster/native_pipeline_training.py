"""Four-node Ulysses context parallelism with named ZeRO-1 Adam ownership.

All ranks execute every layer concurrently on disjoint token/head partitions.
The original full causal sequence and backward remain connected through A2A.
Capacity updates are discarded; only admitted real-data runs publish a
transactional distributed checkpoint and advance their selection cursor.
Allocator reclamation is opt-in, runs before input allocation, and is timed
separately from the unchanged forward/backward/update window. It does not
change the checkpoint's numerical or execution-memory contract.
"""
from __future__ import annotations

import copy
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from threading import Lock
import time

import torch
import torch.distributed as dist

from .native_pipeline_checkpoint import (
    advance_after_step, load_checkpoint_shard, load_distributed_checkpoint,
    save_distributed_checkpoint, _durable_mkdir, _sync_directory,
    reassemble_adapter, CheckpointPublicationError, CheckpointWriter,
)
from .native_context_model import load_context_model
from .native_context_collectives import ContextLayout
from .native_context_optimizer import owned_parameters, reduce_gradients, broadcast_parameters
from .native_pipeline_kernel_policy import deterministic_fla_kernels
from .native_pipeline_communication import admit, metadata_all
from .native_pipeline_assets import verify_pipeline_assets
from .native_joint_supervision import JointOrder, SCHEMA as JOINT_ORDER
from .native_training_allocator import (
    allocator_reclaim_threshold, reclaim_training_allocator,
    verification_allocator_precondition_bytes,
)


def _sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    with temporary.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)




def _activity(stage, parameters):
    names = set(parameters)
    optional = set(stage.optional_parameter_names())
    active = set(stage.active_parameter_names())
    if not optional <= names or not active <= names or not names - optional <= active:
        raise RuntimeError('pipeline_invalid_route_activity')
    if optional and not active & optional:
        raise RuntimeError('pipeline_no_routed_experts_executed')
    for name, parameter in parameters.items():
        if (parameter.grad is not None) != (name in active):
            raise FloatingPointError('pipeline_gradient_activity_mismatch: ' + name)
    return active, optional - active


def _global_clip(parameters, active, global_names, clip_norm, device, group):
    """Keep the reference's canonical active-parameter norm ordering.

    Each norm has exactly one owner. Summing zero-filled vectors does not
    reassociate its reduction; filtering in global order matches serial clipping.
    """
    world = dist.get_world_size()
    error = None
    try:
        positions = {name: i for i, name in enumerate(global_names)}
        names = [name for name in parameters if name in active]
        norms = torch.zeros(len(global_names), device=device, dtype=torch.float32)
        present = torch.zeros(len(global_names), device=device, dtype=torch.int32)
        gradients = [parameters[name].grad for name in names]
        if gradients:
            index = torch.tensor([positions[name] for name in names], device=device, dtype=torch.int64)
            norms[index] = torch.stack(torch._foreach_norm(gradients, 2.0))
            present[index] = 1
        torch.cuda.synchronize(device)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, world, 'norm_preparation')
    dist.all_reduce(norms, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(present, op=dist.ReduceOp.SUM, group=group)
    error = None
    try:
        if bool((present > 1).any()) or not bool((present == 1).any()):
            raise RuntimeError('pipeline_gradient_ownership_invalid')
        total = torch.linalg.vector_norm(norms[present == 1], 2.0)
        if not bool(torch.isfinite(total)) or not bool(total > 0):
            raise FloatingPointError('pipeline_nonfinite_or_zero_global_gradient')
        coefficient = torch.clamp(clip_norm / (total + 1e-6), max=1.0)
        if gradients:
            torch._foreach_mul_(gradients, coefficient)
        result = float(total.detach().cpu())
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, world, 'gradient_clipping')
    return result


def _finite_parameters(parameters, device, group):
    error = None
    try:
        values = list(parameters.values())
        valid = (torch.isfinite(torch.stack(torch._foreach_norm(values, 2.0))).all()
                 if values else torch.ones((), device=device, dtype=torch.bool))
        flag = valid.to(torch.int32)
        torch.cuda.synchronize(device)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    admit(error, dist.get_world_size(), 'updated_parameter_validation')
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    if not bool(flag):
        raise FloatingPointError('pipeline_nonfinite_updated_adapter')


def _memory(device):
    result = {'allocated_bytes': torch.cuda.memory_allocated(device),
              'reserved_bytes': torch.cuda.memory_reserved(device),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, value = line.split(':', 1)
        if name in ('MemTotal', 'MemAvailable'):
            result[name + '_bytes'] = int(value.split()[0]) * 1024
    return result


def _dataset(args, training):
    from .native_lazy_training_data import load_prepared_examples_lazy, load_precomputed_thinks_lazy
    examples = load_prepared_examples_lazy(args.data, profile=args.profile)
    source_sha = (examples.sha256 if args.transfer_dataset else
                  training.get('precomputed_think_source_sha256', training['prepared_sha256']))
    if args.precomputed_think_source:
        originals = load_prepared_examples_lazy(args.precomputed_think_source, profile=args.profile)
        if not args.transfer_dataset and originals.sha256 != source_sha:
            raise ValueError('pipeline_original_think_source_changed')
        source_sha = originals.sha256
        for example in examples:
            sample = example.provenance['sample_hash']
            if sample not in originals.sample_indices or originals.by_sample(sample) != example:
                raise ValueError('pipeline_prepared_subset_differs_from_original')
    cache = load_precomputed_thinks_lazy(args.precomputed_think, examples,
        prepared_data_sha256=source_sha, merge_manifest=args.precomputed_think_manifest)
    if cache.sha256 != args.precomputed_think_sha256:
        raise ValueError('pipeline_admitted_think_cache_changed')
    manifest_sha = _sha(args.precomputed_think_manifest) if args.precomputed_think_manifest else None
    if args.transfer_dataset:
        if examples.sha256 == training['prepared_sha256']:
            raise ValueError('pipeline_dataset_transfer_requires_distinct_data')
    else:
        if examples.sha256 != training['prepared_sha256'] or cache.sha256 != training['precomputed_think_sha256']:
            raise ValueError('pipeline_dataset_transfer_requires_explicit_flag')
        if training.get('precomputed_think_manifest_sha256') != manifest_sha:
            raise ValueError('pipeline_think_manifest_changed')
    train = examples.split('train')
    if not train:
        raise ValueError('pipeline_empty_training_split')
    order_sha = None
    if args.sample_order:
        order_bytes = Path(args.sample_order).read_bytes()
        order_sha = hashlib.sha256(order_bytes).hexdigest()
        if order_sha != args.sample_order_sha256:
            raise ValueError('pipeline_sample_order_hash_mismatch')
        ordering = json.loads(order_bytes)
        order = ordering.get('indices')
        if ordering.get('schema') == JOINT_ORDER:
            if source_sha != examples.sha256 or manifest_sha or args.precomputed_think_source:
                raise ValueError('joint_requires_original_data_and_cache')
            order = JointOrder(ordering, train, cache)
        elif (ordering.get('schema') != 'native-pipeline-sample-order-v1'
                or ordering.get('prepared_sha256') != examples.sha256
                or not isinstance(order, list) or any(type(i) is not int for i in order)
                or sorted(order) != list(range(len(train)))
                or ordering.get('sample_hashes') != [train[i].provenance['sample_hash'] for i in order]):
            raise ValueError('pipeline_sample_order_coverage_or_identity_mismatch')
    else:
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(training['seed'])).tolist()
    if not args.transfer_dataset and training.get('sample_order_sha256') != order_sha:
        if not isinstance(order, JointOrder) or training.get('sample_order_sha256') != order.origin:
            raise ValueError('pipeline_sample_order_changed_without_transfer')
    binding = {'prepared_data': str(Path(args.data).resolve()), 'prepared_sha256': examples.sha256,
               'precomputed_think_sha256': cache.sha256,
               'precomputed_think_source_sha256': source_sha,
               'precomputed_think_manifest_sha256': manifest_sha,
               'sample_order_sha256': order_sha}
    return examples, train, cache, order, binding


def _check_order_cursor(order, progress, old_sha, new_sha, reset):
    """Changing a flat schedule is legal only at the exact bound singleton prefix."""
    cursor = 0 if reset else progress['next_sample_index']
    saved = None if reset else progress.get('joint_source_cursor')
    if not isinstance(order, JointOrder):
        if saved is not None:
            raise ValueError('joint_order_required_on_resume')
        return
    if reset or old_sha != new_sha:
        if saved is not None or cursor != order.start or (not reset and old_sha != order.origin):
            raise ValueError('joint_transition_cursor_mismatch')
    elif type(saved) is not int or saved != order.source_cursor(cursor) or cursor < order.start:
        raise ValueError('joint_resume_cursor_mismatch')


def _input(args, state, dataset, iteration, vocabulary, limit):
    if args.mode == 'capacity':
        generator = torch.Generator(device='cpu').manual_seed(args.seed)
        ids = torch.randint(1, min(vocabulary, 200000), (1, args.capacity_tokens), generator=generator)
        labels = torch.full_like(ids, -100)
        supervised = min(args.supervised_tokens, ids.shape[1] - 1)
        labels[:, -supervised:] = ids[:, -supervised:]
        metadata = {'capacity_only': True, 'sample_index': state['progress']['next_sample_index'],
                    'example_index': None, 'synthetic_capacity_input': True}
    else:
        from .native_precomputed_think import validate_record
        examples, train, cache, order, _binding = dataset
        cursor = state['progress']['next_sample_index']
        if args.sample_order and not 0 <= cursor < len(order):
            raise ValueError('pipeline_selection_exhausted')
        if isinstance(order, JointOrder):
            inputs, targets, metadata = order.assemble(train, cache, cursor)
            if state['progress'].get('joint_source_cursor', cursor) != metadata['source_start']:
                raise ValueError('joint_noncontiguous_source_cursor')
        else:
            example_index = order[cursor % len(order)]
            example = train[example_index]
            assembled = validate_record(cache[example.provenance['sample_hash']], example,
                                        prepared_data_sha256=_binding['precomputed_think_source_sha256'])
            inputs, targets = assembled['input_ids'], assembled['labels']
            metadata = {'example_index': example_index, 'sample_hash': example.provenance['sample_hash']}
        ids = torch.tensor(inputs, dtype=torch.int64).unsqueeze(0)
        labels = torch.tensor(targets, dtype=torch.int64).unsqueeze(0)
        metadata.update(capacity_only=False, sample_index=cursor, synthetic_capacity_input=False)
    if (ids.shape != labels.shape or ids.shape[1] < 36
            or bool(((ids < 0) | (ids >= vocabulary)).any())
            or bool(((labels != -100) & (labels != ids)).any())
            or not bool((labels[:, 1:] != -100).any())):
        raise ValueError('pipeline_sequence_or_causal_labels_invalid')
    if ids.shape[1] > limit:
        raise ValueError('pipeline_sequence_capacity_exceeded')
    metadata.update(tokens=ids.shape[1], supervised_tokens=int((labels[:, 1:] != -100).sum()),
                    input_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest())
    if getattr(args, 'verify_one_update', False):
        metadata['labels_sha256'] = hashlib.sha256(labels.numpy().tobytes()).hexdigest()
    return ids, labels, metadata


def _export_numerics(path, parameters, gradients, state, loss, norm, input_metadata):
    """Private numerical evidence only; never a resumable checkpoint schema."""
    payload = {'schema': 'native-pipeline-capacity-numerics-v1',
               'parameters': {name: value.detach().cpu() for name, value in parameters.items()},
               'gradients': gradients, 'loss': loss, 'gradient_norm': norm,
               'source': state['source'], 'input': input_metadata, 'capacity_only': input_metadata['capacity_only']}
    torch.save(payload, path)


def _capacity_optimizer_steps(optimizer, parameters, state):
    steps = {}
    for name, parameter in parameters.items():
        item = optimizer.state.get(parameter) if optimizer is not None else None
        if not item:
            steps[name] = 0
            continue
        value = item['step']
        value = value.item() if isinstance(value, torch.Tensor) else value
        if not isinstance(value, (int, float)) or not float(value).is_integer() or value < 0:
            raise ValueError('capacity_invalid_actual_optimizer_step')
        steps[name] = int(value)
    return {'schema': 'native-pipeline-capacity-adam-steps-v1',
            'parent_optimizer_step': state['progress']['optimizer_step'],
            'parent_optimizer_session_step': state['progress']['optimizer_session_step'],
            'parameter_steps': steps}


def _apply_dataset_epoch(state, binding, epoch, *, restart):
    """Change dataset cursor/lineage only; optimizer, RNG and ages stay owned."""
    previous_data = state['training']['prepared_sha256']
    state['training'].update(binding)
    state['training'].update(dataset_transfer=not restart, restart_dataset_epoch=restart,
        previous_data_sha256=previous_data, start_sample_index=0, dataset_epoch=epoch,
        parent_training_state=epoch['origin']['training_state'])
    state['progress'].update(next_sample_index=0, accepted_example_indices=[], dataset_epoch=epoch)
    state['progress'].pop('joint_source_cursor', None)
    return {'old_sha256': previous_data, 'new_sha256': binding['prepared_sha256'], 'new_cursor': 0,
            'optimizer_step': state['progress']['optimizer_step'],
            'optimizer_session_step': state['progress']['optimizer_session_step']}


def _activation_policy(length, world, budget_mib):
    """Cache only known 2560-wide FP32 attention outputs on short sequences."""
    from .native_context_model import SelectiveCheckpointPolicy

    if not budget_mib or length > 65536:
        return None
    budget = budget_mib << 20
    per_layer = ((length + world - 1) // world) * 2560 * 4
    # 16..47 have one output per layer: either GDN or QSA.
    count = min(32, budget // per_layer)
    if count < 4:
        return None
    layers = tuple(range(16, 16 + count))
    return SelectiveCheckpointPolicy(length, layers, ('linear_attn.out_proj', 'self_attn.o_proj'), budget)


def _save_due(iteration, steps, interval):
    return iteration % interval == 0 or iteration + 1 == steps


def run_pipeline(args):
    from .native_first_update_guard import FirstUpdateGuard, validate_options
    guarded_first_update = validate_options(args)
    if not args.authorize_gpu or not args.authorize_training:
        raise ValueError('pipeline_requires_explicit_gpu_and_training_authorization')
    if args.mode == 'capacity' and args.steps != 1:
        raise ValueError('pipeline_capacity_is_one_discarded_update')
    if args.mode == 'train' and (not args.data or not args.precomputed_think or not args.precomputed_think_sha256):
        raise ValueError('pipeline_training_requires_bound_prepared_data_and_think')
    if args.transfer_dataset and args.mode != 'train':
        raise ValueError('pipeline_data_transfer_requires_training_mode')
    restart_epoch = getattr(args, 'restart_dataset_epoch', False)
    if restart_epoch and (args.transfer_dataset or args.mode != 'train'
                          or not args.resume_directory or not args.sample_order or not args.sample_order_sha256):
        raise ValueError('pipeline_epoch_restart_requires_same_order_distributed_training')
    if bool(args.sample_order) != bool(args.sample_order_sha256):
        raise ValueError('pipeline_sample_order_requires_path_and_digest')
    verify_one = getattr(args, 'verify_one_update', False)
    if verify_one and (args.mode != 'train' or args.steps != 1 or args.transfer_dataset or restart_epoch
                       or not args.export_numerics or not args.resume_directory or not args.sample_order):
        raise ValueError('matched_update_requires_one_same_data_step_from_distributed_checkpoint')
    if args.mode != 'capacity' and args.export_numerics and not verify_one:
        raise ValueError('pipeline_numerical_export_requires_isolated_gate')
    if args.steps < 1 or not 36 <= args.max_context_tokens <= 262144:
        raise ValueError('pipeline_invalid_steps_or_context_limit')
    if args.mode == 'capacity' and not 36 <= args.capacity_tokens <= args.max_context_tokens:
        raise ValueError('pipeline_invalid_capacity_length')
    if args.supervised_tokens < 1 or args.transfer_chunk_mib < 1:
        raise ValueError('pipeline_invalid_supervision_or_transfer_chunk')
    if args.checkpoint_group_size != 1 or not 1 <= args.query_chunk_size <= 128:
        raise ValueError('context_parallel_requires_single_layer_checkpoints_and_query_chunks_1_to_128')
    long_recompute = getattr(args, 'long_recompute_above', 0)
    if (type(long_recompute) is not int or not 0 <= long_recompute < args.max_context_tokens
            or (long_recompute and (args.offload_checkpoints or args.training_selective_checkpoint_policy))):
        raise ValueError('invalid_long_context_recompute_policy')
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    single_node = getattr(args, 'single_node', False)
    if single_node:
        if (world != 4 or rank != local_rank or not 0 <= rank < 4
                or os.environ.get('LOCAL_WORLD_SIZE') != '4' or torch.cuda.device_count() != 1):
            raise ValueError('pipeline_requires_four_local_ranks_with_isolated_devices')
    elif world != 4 or local_rank != 0 or os.environ.get('LOCAL_WORLD_SIZE', '1') != '1':
        raise ValueError('pipeline_requires_four_nodes_one_gpu_each')
    output = Path(args.output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('private_pipeline_output_must_be_outside_source')
    rank_directory = output / f'rank-{rank:02d}'
    _durable_mkdir(output)
    rank_directory.mkdir(mode=0o700, exist_ok=False)
    _sync_directory(output)
    event_path = rank_directory / 'events.jsonl'
    event_lock = Lock()

    def emit(event, value):
        with event_lock:
            row = {'event': event, 'rank': rank, 'time': time.time(), **value}
            serialized = json.dumps(row, allow_nan=False)
            with event_path.open('a', encoding='utf-8') as f:
                f.write(serialized + '\n')
                f.flush()
            print(serialized, flush=True)

    def committed(directory, receipt):
        nonlocal last_checkpoint
        last_checkpoint = {'directory': str(directory), 'optimizer_step': receipt['optimizer_step'],
                           'complete_sha256': receipt['sha256'], 'shards': receipt['shards']}
        emit('checkpoint_committed', last_checkpoint)

    def guard_phase(phase, operation):
        value, error = None, None
        try:
            value = operation()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            rejected = isinstance(exc, ValueError) and str(exc).startswith('first_update_guard_')
            try:
                _atomic_json(rank_directory / 'first-update-guard.json', {
                    'schema': 'native-pipeline-first-update-guard-v1',
                    'status': 'rejected' if rejected else 'error',
                    'failure_code': 'FIRST_UPDATE_WITNESS_REJECTED' if rejected else 'FIRST_UPDATE_GUARD_ERROR',
                    'rank': rank,
                    'parent_complete_sha256': _sha(Path(args.resume_directory) / 'COMPLETE.json'),
                    'witness_sha256': args.training_first_update_witness_sha256,
                    'phase': phase, 'error': error})
            except Exception as receipt_error:
                error += f'; guard_receipt_failed: {type(receipt_error).__name__}: {receipt_error}'
        admit(error, world, 'first_update_guard_' + phase)
        return value
    # Both topologies expose exactly one local GPU per worker. LOCAL_RANK is
    # still the torchrun process index, not an index into the narrowed mask.
    device = torch.device('cuda', 0)
    torch.cuda.set_device(device)
    previous_bf16_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    timeout = timedelta(seconds=args.collective_timeout_seconds)
    stage, data_group = None, None
    kernel_context = deterministic_fla_kernels()
    kernel_entered = False
    last_checkpoint = pending_checkpoint = None
    writer = None
    interval = getattr(args, 'checkpoint_interval', 1)
    background = getattr(args, 'async_checkpoint', False)
    dynamic_mib = getattr(args, 'dynamic_checkpoint_mib', 0)
    failed = False
    started = time.monotonic()
    try:
        dist.init_process_group('gloo', init_method='env://', rank=rank, world_size=world, timeout=timeout)
        data_group = dist.new_group(backend='nccl', timeout=timeout)
        schedule = (interval, background, dynamic_mib, long_recompute, single_node)
        if any(v != schedule for v in metadata_all(schedule, world)):
            raise ValueError('pipeline_cross_rank_checkpoint_policy_mismatch')
        if background:
            # Keep blocked writer failures well inside the training watchdog deadline.
            writer = CheckpointWriter(dist.new_group(backend='gloo', timeout=min(timeout, timedelta(minutes=10))),
                                      committed)
        warm = torch.zeros(1, device=device)
        dist.all_reduce(warm, group=data_group)
        reclaim_threshold, error = None, None
        try:
            reclaim_threshold = allocator_reclaim_threshold(getattr(args, 'training_allocator_reclaim_mib', 0))
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'training_allocator_reclaim_policy')
        if any(value != reclaim_threshold for value in metadata_all(reclaim_threshold, world)):
            raise ValueError('pipeline_cross_rank_allocator_reclaim_policy_mismatch')
        precondition_bytes, error = None, None
        try:
            precondition_bytes = verification_allocator_precondition_bytes(args)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'verification_allocator_precondition_policy')
        if any(value != precondition_bytes for value in metadata_all(precondition_bytes, world)):
            raise ValueError('pipeline_cross_rank_allocator_precondition_policy_mismatch')
        error = None
        try:
            kernel_report = kernel_context.__enter__()
            kernel_entered = True
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'deterministic_kernel_policy')
        kernel_binding = {key: kernel_report[key] for key in ('scope', 'triton_version', 'fla_version', 'source_hashes')}
        if any(value != kernel_binding for value in metadata_all(kernel_binding, world)):
            raise ValueError('pipeline_kernel_policy_mismatch')
        training, error = None, None
        try:
            if _sha(args.training_state) != args.state_sha256 or _sha(args.initial_adapter) != args.adapter_sha256:
                raise ValueError('pipeline_original_pair_hash_mismatch')
            assets = verify_pipeline_assets(args.profile, args.weight_manifest, args.weight_manifest_sha256)
            original = torch.load(args.training_state, map_location='cpu', mmap=True, weights_only=True)
            training = copy.deepcopy(original['training'])
            del original
            if (training['profile'] != str(Path(args.profile).resolve())
                    or training['reference_dtype'] != 'bfloat16'
                    or type(training['fp32_linear_accumulation']) is not bool
                    or not math.isfinite(training['clip_norm']) or training['clip_norm'] <= 0):
                raise ValueError('pipeline_source_training_contract_mismatch')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'source_admission')
        asset_receipts = metadata_all(assets, world)
        if any(item != asset_receipts[0] for item in asset_receipts):
            raise ValueError('pipeline_cross_rank_frozen_asset_mismatch')
        emit('assets_verified', assets)
        error = None
        try:
            layout = ContextLayout.from_total(256, rank, world, data_group)
            speed_options = {}
            if getattr(args, 'training_qsa_topk', False):
                speed_options['training_qsa_topk'] = True
            if getattr(args, 'training_qsa_cache_mib', 0):
                speed_options['training_qsa_cache_bytes'] = args.training_qsa_cache_mib << 20
            cfg = getattr(args, 'training_selective_checkpoint_policy', None)
            if cfg is not None:
                from .native_context_model import SelectiveCheckpointPolicy
                policy = SelectiveCheckpointPolicy(**{**cfg, 'layers': tuple(cfg['layers']),
                                                       'projections': tuple(cfg['projections'])})
                policy.validate()
                speed_options['selective_checkpoint_policy'] = policy
            stage = load_context_model(args.profile, args.initial_adapter, layout,
                device=str(device), dtype=torch.bfloat16, offload_checkpoints=args.offload_checkpoints,
                fp32_linear_accumulation=training['fp32_linear_accumulation'],
                query_chunk_size=args.query_chunk_size, **speed_options)
            stage.long_recompute_above = long_recompute
            if getattr(args, 'training_expert_stream', False):
                stage.reference.native_checkpoint.training_expert_stream = True
            if training['config'] != stage.adapter_metadata['config']:
                raise ValueError('pipeline_source_adapter_config_mismatch')
            all_parameters = stage.named_adapter_tensors()
            parameters = owned_parameters(all_parameters, rank)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'model_load')
        numerical_keys = ('profile', 'config', 'seed', 'learning_rate', 'clip_norm',
            'reference_dtype', 'fp32_linear_accumulation', 'generation_mode',
            'cache_gate_policy', 'generation_expert_backend', 'allow_numeric_drift_research')
        expected = {'adapter_metadata': stage.adapter_metadata,
                    'adapter_sha256': args.adapter_sha256, 'state_sha256': args.state_sha256,
                    'training_contract': {key: training.get(key) for key in numerical_keys}}
        if args.resume_directory:
            expected['training_contract']['pipeline_weight_manifest_sha256'] = args.weight_manifest_sha256
            expected['training_contract']['pipeline_kernel_policy'] = kernel_binding
            expected['training_contract']['pipeline_deterministic_algorithms'] = True
            expected['training_contract']['parallel_execution'] = 'ulysses_cp4_zero1_v1'
            expected['training_contract']['context_gradient_reduction'] = 'descending_rank_fp32'
            expected['training_contract']['context_query_chunk_size'] = args.query_chunk_size
            expected['training_contract']['context_head_chunk_size'] = args.head_chunk_size
        error = None
        try:
            if args.resume_directory:
                optimizer, state = load_distributed_checkpoint(args.resume_directory, parameters,
                    rank, world, expected)
            else:
                optimizer, state = load_checkpoint_shard(args.initial_adapter, args.training_state,
                    parameters, rank, world, expected)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'optimizer_restore')
        state['training']['pipeline_weight_manifest_sha256'] = args.weight_manifest_sha256
        state['training']['pipeline_kernel_policy'] = kernel_binding
        state['training']['pipeline_deterministic_algorithms'] = True
        state['training']['parallel_execution'] = 'ulysses_cp4_zero1_v1'
        state['training']['context_gradient_reduction'] = 'descending_rank_fp32'
        state['training']['context_query_chunk_size'] = args.query_chunk_size
        state['training']['context_head_chunk_size'] = args.head_chunk_size
        broadcast_parameters(all_parameters, group=data_group)
        ownership = metadata_all({'names': list(parameters), 'source': state['source'],
            'progress': {k: state['progress'][k] for k in ('optimizer_step', 'optimizer_session_step', 'next_sample_index')}}, world)
        names = [name for item in ownership for name in item['names']]
        global_names = state['global_parameter_names']
        if (len(names) != len(set(names)) or set(names) != set(global_names)
                or any(item['source'] != ownership[0]['source'] or item['progress'] != ownership[0]['progress'] for item in ownership)):
            raise ValueError('pipeline_global_parameter_ownership_or_cursor_mismatch')
        dataset, error = None, None
        if rank == 0 and args.mode == 'train':
            try:
                dataset = _dataset(args, state['training'])
                _check_order_cursor(dataset[3], state['progress'], state['training'].get('sample_order_sha256'),
                                    dataset[4]['sample_order_sha256'], args.transfer_dataset or restart_epoch)
                first_cursor = 0 if args.transfer_dataset or restart_epoch else state['progress']['next_sample_index']
                if args.sample_order and args.steps > len(dataset[3]) - first_cursor:
                    raise ValueError('pipeline_selection_steps_exceed_remaining_targets')
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        admit(error, world, 'data_admission')
        if args.mode == 'train':
            binding_payload = [dataset[4] if rank == 0 else None]
            dist.broadcast_object_list(binding_payload, src=0)
            if args.transfer_dataset or restart_epoch:
                from .native_mid_lora_experiment import _dataset_epoch_metadata
                epoch_payload, error = [None], None
                if rank == 0:
                    try:
                        parent_path = Path(args.training_state).resolve()
                        parent_adapter_sha = args.adapter_sha256
                        if args.resume_directory:
                            parent_path = Path(args.resume_directory).resolve() / 'COMPLETE.json'
                            rebuilt = reassemble_adapter(args.resume_directory, output / 'dataset-parent.safetensors')
                            if rebuilt['optimizer_step'] != state['progress']['optimizer_step']:
                                raise ValueError('pipeline_dataset_parent_step_mismatch')
                            parent_adapter_sha = rebuilt['sha256']
                        epoch_source = {'progress': state['progress'], 'training': state['training'],
                                        'adapter_sha256': parent_adapter_sha}
                        epoch_payload[0] = _dataset_epoch_metadata(epoch_source, restart=restart_epoch,
                            state_path=parent_path, prepared_sha256=binding_payload[0]['prepared_sha256'])
                    except Exception as exc:
                        error = f'{type(exc).__name__}: {exc}'
                admit(error, world, 'dataset_lineage')
                dist.broadcast_object_list(epoch_payload, src=0)
                transition = _apply_dataset_epoch(state, binding_payload[0], epoch_payload[0], restart=restart_epoch)
                emit('dataset_restarted' if restart_epoch else 'dataset_transferred', transition)
            elif state['training'].get('sample_order_sha256') != binding_payload[0]['sample_order_sha256']:
                # Rank zero checked the original order digest and consumed boundary.
                state['training']['sample_order_sha256'] = binding_payload[0]['sample_order_sha256']
        limit = min(args.max_context_tokens, stage.model_config.max_position_embeddings)
        state['training']['execution_memory_policy'] = {
            'context_parallel_world_size': world, 'optimizer_sharding': 'zero1', 'max_sequence_tokens': limit,
            'query_chunk_size': args.query_chunk_size, 'checkpoint_group_size': args.checkpoint_group_size,
            'offload_checkpoints': args.offload_checkpoints,
            'full_sequence_backward': True, 'cropping': False, 'one_optimizer_step_per_whole_example': True}
        first_update_guard = (guard_phase('witness', lambda: FirstUpdateGuard(args, rank, state))
                              if guarded_first_update else None)
        if first_update_guard is not None:
            bindings = metadata_all(first_update_guard.witness_sha256, world)
            if any(value != bindings[0] for value in bindings):
                raise ValueError('first_update_guard_cross_rank_witness_mismatch')
        emit('ready', {'parallel_execution': 'ulysses_cp4_zero1_v1', 'owned_parameters': len(parameters),
            'optimizer_step': state['progress']['optimizer_step'], 'cursor': state['progress']['next_sample_index'],
            'mode': args.mode, 'max_context_tokens': limit})
        if precondition_bytes:
            # Synthetic allocator history for matched isolated gates only. The
            # uint8 block is zero-filled to commit pages without consuming RNG.
            precondition, error = None, None
            try:
                began = time.monotonic()
                memory_before = _memory(device)
                allocation = torch.empty(precondition_bytes, dtype=torch.uint8, device=device)
                allocation.zero_()
                torch.cuda.synchronize(device)
                del allocation
                torch.cuda.synchronize(device)
                memory_after = _memory(device)
                precondition = {
                    'synthetic_allocator_precondition': True, 'requested_bytes': precondition_bytes,
                    'zero_filled': True,
                    'allocated_before_bytes': memory_before['allocated_bytes'],
                    'reserved_before_bytes': memory_before['reserved_bytes'],
                    'allocated_after_bytes': memory_after['allocated_bytes'],
                    'reserved_after_bytes': memory_after['reserved_bytes'],
                    'mem_available_before_bytes': memory_before['MemAvailable_bytes'],
                    'mem_available_after_bytes': memory_after['MemAvailable_bytes'],
                    'seconds': time.monotonic() - began,
                }
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            admit(error, world, 'verification_allocator_precondition')
            emit('verification_allocator_precondition', precondition)
        cases = []
        drained = False
        for iteration in range(args.steps):
            # Previous graphs/inputs were deleted, reduction buffers dropped,
            # and owner gradients set to None at the previous iteration's end.
            cleanup_started = time.monotonic() if reclaim_threshold else None
            reclaim = reclaim_training_allocator(torch.cuda, device, reclaim_threshold,
                world=world, admit=admit, executing=stage._executing)
            if reclaim is not None:
                emit('training_allocator_reclaim', {
                    'iteration': iteration, 'cursor': state['progress']['next_sample_index'], **reclaim})
            allocator_cleanup_seconds = (time.monotonic() - cleanup_started
                                         if cleanup_started is not None else 0.0)
            error, ids_cpu, labels_cpu, metadata = None, None, None, None
            if rank == 0:
                try:
                    ids_cpu, labels_cpu, metadata = _input(args, state, dataset, iteration,
                                                         stage.model_config.vocab_size, limit)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
            admit(error, world, 'sample_admission')
            envelope = [metadata]
            dist.broadcast_object_list(envelope, src=0)
            metadata = envelope[0]
            error = None
            try:
                if rank:
                    ids_cpu = torch.empty((1, metadata['tokens']), dtype=torch.int64)
                    labels_cpu = torch.empty_like(ids_cpu)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            admit(error, world, 'input_receive_buffers')
            dist.broadcast(ids_cpu, src=0)
            dist.broadcast(labels_cpu, src=0)
            if first_update_guard is not None:
                guard_phase('input', lambda: first_update_guard.check_input(ids_cpu, labels_cpu, metadata))
            error = None
            try:
                ids, labels = ids_cpu.to(device), labels_cpu.to(device)
                for parameter in all_parameters.values():
                    parameter.grad = None
                stage.layout = ContextLayout.from_total(metadata['tokens'], rank, world, data_group)
                if dynamic_mib:
                    stage.selective_checkpoint_policy = (
                        None if long_recompute and metadata['tokens'] > long_recompute
                        else _activation_policy(metadata['tokens'], world, dynamic_mib))
                stage.begin_step()
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            admit(error, world, 'input_device_preparation')
            step_started = time.monotonic()
            with stage.execution_context(ids):
                emit('forward_started', {'tokens': metadata['tokens'], 'local_tokens': stage.layout.local_length})
                if getattr(args, 'training_qsa_trim_future', False):
                    stage.qsa_report['trim_future_keys'] = True
                if getattr(args, 'training_qsa_reuse_kv', False):
                    stage.qsa_report['training_reuse_expanded_kv'] = True
                began = time.monotonic()
                hidden = stage.forward(ids)
                if args.export_numerics:
                    digest = hashlib.sha256()
                    for part in hidden.detach().reshape(-1).split(2**20):
                        digest.update(part.contiguous().view(torch.uint8).cpu().numpy())
                    # The final detached view otherwise pins the full hidden
                    # storage beyond del hidden, including through checkpointing.
                    del part
                    metadata['forward_output'] = {'dtype': str(hidden.dtype),
                                                  'shape': list(hidden.shape), 'sha256': digest.hexdigest()}
                if first_update_guard is not None:
                    guard_phase('forward', lambda: first_update_guard.check_forward(hidden, metadata))
                error = None
                try:
                    local_loss = stage.loss(hidden, labels, chunk_size=args.head_chunk_size)
                    if not bool(torch.isfinite(local_loss)):
                        raise FloatingPointError('context_nonfinite_loss')
                    torch.cuda.synchronize(device)
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                admit(error, world, 'context_loss_admission')
                forward_seconds = time.monotonic() - began
                wait_started = time.monotonic()
                if writer is not None:
                    # The previous snapshot must be durable before the next
                    # backward peak. No background worker accesses CUDA.
                    writer.drain()
                checkpoint_wait_seconds = time.monotonic() - wait_started
                emit('backward_started', {'tokens': metadata['tokens'], 'local_tokens': stage.layout.local_length})
                began = time.monotonic()
                local_loss.backward()
                torch.cuda.synchronize(device)
                backward_seconds = time.monotonic() - began
            loss_value = local_loss.detach().float()
            dist.all_reduce(loss_value, op=dist.ReduceOp.SUM, group=data_group)
            del hidden, local_loss, ids, labels, ids_cpu, labels_cpu
            reduction = reduce_gradients(stage, stage.layout, group=data_group)
            active, inactive = reduction.owned_active, reduction.owned_inactive
            norm = _global_clip(parameters, active, global_names, state['training']['clip_norm'], device, data_group)
            if first_update_guard is not None:
                guard_phase('gradients', lambda: first_update_guard.check_gradients(
                    parameters, active, inactive, float(loss_value.cpu()), norm))
            error = None
            try:
                gradients = ({name: parameters[name].grad.detach().cpu().clone() for name in active}
                             if args.export_numerics else None)
                if optimizer is not None:
                    optimizer.step()
                torch.cuda.synchronize(device)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            admit(error, world, 'adam_update')
            _finite_parameters(parameters, device, data_group)
            broadcast_parameters(all_parameters, group=data_group)
            torch.cuda.synchronize(device)
            metrics = {'rank': rank, 'parallel_execution': 'ulysses_cp4_zero1_v1',
                'local_tokens': stage.layout.local_length, 'global_active_parameters': reduction.global_active_count, **metadata,
                'loss': float(loss_value.cpu()), 'gradient_norm_before_clip': norm,
                'active_parameters': len(active), 'inactive_parameters': len(inactive),
                'seconds': time.monotonic() - step_started, 'memory': _memory(device),
                'forward_seconds': forward_seconds, 'backward_seconds': backward_seconds,
                'allocator_cleanup_seconds': allocator_cleanup_seconds,
                'checkpoint_wait_seconds': checkpoint_wait_seconds,
                'full_backward': True, 'optimizer_update_performed': optimizer is not None}
            del loss_value
            emit('step_verified', metrics)
            if speed_options or dynamic_mib or long_recompute:
                emit('training_fast_path', {key: stage.qsa_report[key] for key in (
                    'nested_checkpoint', 'selection_score_calls', 'selection_cache_hits', 'selection_cache_peak_bytes',
                    'checkpoint_selection_cache_total_bound_bytes', 'selective_checkpoint'
                ) if key in stage.qsa_report})
            rank_metrics = metadata_all(metrics, world)
            if args.export_numerics:
                _export_numerics(rank_directory / 'numerics.pt', parameters, gradients, state,
                                 metrics['loss'], norm, metadata)
                del gradients
                if args.mode == 'capacity':
                    _atomic_json(rank_directory / 'capacity-optimizer-steps.json',
                                 _capacity_optimizer_steps(optimizer, parameters, state))
            del reduction
            if args.mode == 'train':
                new_step = state['progress']['optimizer_step'] + 1
                advance_after_step(state, sorted(inactive), new_step, metadata['sample_index'] + 1)
                state['progress'].setdefault('accepted_example_indices', []).append(metadata['example_index'])
                if 'source_end' in metadata:
                    state['progress']['joint_source_cursor'] = metadata['source_end']
                if first_update_guard is not None:
                    receipt = guard_phase('updated_state', lambda: first_update_guard.check_updated(
                        rank_directory / 'first-update-evidence', optimizer, parameters, state))
                    receipts = metadata_all(receipt, world)
                    passed = {'schema': 'native-pipeline-first-update-guard-v1', 'status': 'passed',
                              'rank': rank, 'witness_sha256': first_update_guard.witness_sha256,
                              'parent_complete_sha256': first_update_guard.witness['parent_complete_sha256'],
                              'ranks': receipts}
                    guard_phase('receipt', lambda: _atomic_json(rank_directory / 'first-update-guard.json', passed))
                    emit('first_update_guard_passed', passed)
                    first_update_guard = None
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                # DRAIN is a graceful request on the coordinator filesystem.
                # STOP remains the independent watchdog's emergency abort.
                if interval > 1 or background:
                    drain = [(output / 'DRAIN').is_file() if rank == 0 else False]
                    dist.broadcast_object_list(drain, src=0)
                    drained = drain[0] and iteration + 1 < args.steps
                if drained or _save_due(iteration, args.steps, interval):
                    checkpoint_directory = output / f'step-{new_step:06d}'
                    pending_checkpoint = {'directory': str(checkpoint_directory), 'optimizer_step': new_step}
                    if drained:
                        emit('checkpoint_draining', {'optimizer_step': new_step})
                    save_started = time.monotonic()
                    if writer is None:
                        committed(checkpoint_directory, save_distributed_checkpoint(
                            checkpoint_directory, optimizer, parameters, state))
                    else:
                        writer.submit(checkpoint_directory, optimizer, parameters, state)
                        emit('checkpoint_snapshot', {'optimizer_step': new_step,
                              'seconds': time.monotonic() - save_started})
                        if iteration == 0:
                            # Publish the first durable state before starting
                            # another example. The observer verifies it separately.
                            writer.drain()
            cases.append({'input': metadata, 'ranks': rank_metrics})
            if drained:
                break
        if writer is not None:
            writer.drain()
        result = {'passed': True, 'mode': args.mode, 'world_size': world, 'drained': drained,
                  'full_sequence_backward': True, 'cases': cases,
                  'execution_policy': state['training']['execution_memory_policy'],
                  'frozen_assets': assets,
                  'training_allocator_reclaim_mib': reclaim_threshold >> 20,
                  'bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                  'checkpoint_published': args.mode == 'train',
                  'capacity_update_discarded': args.mode == 'capacity',
                  'source_files_unchanged': True, 'seconds': time.monotonic() - started}
        if args.mode == 'train':
            result['last_checkpoint'] = last_checkpoint
        _atomic_json(rank_directory / 'result.json', result)
        _atomic_json(rank_directory / 'kernel-policy.json', kernel_report)
        if drained:
            emit('drained', last_checkpoint)
        else:
            emit('completed', {'mode': args.mode, 'seconds': result['seconds']})
        return result
    except BaseException as exc:
        failed = True
        failure = {'passed': False, 'error_type': type(exc).__name__, 'error': str(exc), 'rank': rank}
        if isinstance(exc, CheckpointPublicationError):
            receipt = exc.receipt or {}
            failure['publication_status'] = exc.publication_status
            failure['checkpoint'] = {**(pending_checkpoint or {}), 'complete_sha256': receipt.get('sha256')}
        _atomic_json(rank_directory / 'failure.json', failure)
        raise
    finally:
        if writer is not None:
            writer.close()
        if kernel_entered:
            kernel_context.__exit__(None, None, None)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous_bf16_reduction
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
        if stage is not None:
            stage.close()
        # A rank failing inside A2A must exit so the owned controller can stop
        # peers; waiting for orderly NCCL teardown here can deadlock forever.
        if dist.is_initialized() and not failed:
            dist.destroy_process_group()
