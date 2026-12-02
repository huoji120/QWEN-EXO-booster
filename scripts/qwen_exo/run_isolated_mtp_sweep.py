#!/usr/bin/env python3
"""Prepare (default) or explicitly execute a private, idle-GPU SM121 MTP sweep.

No service manager, proxy, live runtime, or live source is modified. Execution
requires a new output directory, an idle GPU UUID, a distinct loopback port and
--authorize-isolated-execution. Supply complete identity-bound maps: this tool
never creates a frequency ranking or truncates token IDs. Every map is compared
with the unchanged full-head control across steps 1/2/3. The prompt file is raw
model input (including any desired chat template), identical for every run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.qwen_exo.prepare_draft_vocab_map import (
    MAX_MAP_BYTES, SCHEMA, _read_json, _required_ids, _token_id,
)
from qwen_exo_booster.sm121_dense_profile import (
    sm121_dense_profile_enabled, validate_sm121_dense_profile_config, validate_sm121_mtp,
)

LIVE_DEPLOYMENT = Path('/home/sssa/zz/dgx-eval')
LIVE_ROOT = Path('/home/sssa/zz/dgx-eval/int8-candidate')
FLAGS = ('sm121_kernel_candidates', 'sm121_persistent_moe',
         'sm121_joint_a_prefill', 'routed_finish_fusion',
         'native_routed_input_reuse', 'native_routed_tensorcore', 'native_routed_grouped_gemm',
         'sm121_breakable_prefill')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a == b or a in b.parents or b in a.parents


def validate_scope(output, profile, port, protected_paths, protected_ports):
    if not 1024 <= port <= 65535 or port in {30080, 30081, *protected_ports}:
        raise ValueError('Sweep requires a distinct private unprivileged port')
    if overlaps(output, LIVE_DEPLOYMENT):
        raise ValueError('Sweep output must be outside the live deployment tree')
    if output.exists():
        raise ValueError('Sweep output/runtime must be new; existing directories are forbidden')
    for path in (profile, ROOT, LIVE_ROOT, *protected_paths):
        if overlaps(output, path):
            raise ValueError(f'Sweep output overlaps a protected input/runtime: {path}')
    if overlaps(ROOT, LIVE_ROOT / 'source'):
        raise ValueError('Run from an isolated source checkout, never the live source')


def validate_map(path, profile, config):
    mapping, sha = _read_json(path, max_bytes=MAX_MAP_BYTES)
    tokenizer, tokenizer_sha = _read_json(profile / 'tokenizer.json')
    text = config.get('text_config', config)
    if (not isinstance(mapping, dict) or mapping.get('schema') != SCHEMA
            or mapping.get('model_config_sha256') != digest(profile / 'config.json')
            or mapping.get('tokenizer_sha256') != tokenizer_sha
            or any(type(mapping.get(k)) is not int or mapping[k] != text[k]
                   for k in ('vocab_size', 'hidden_size'))):
        raise ValueError('Supplied vocabulary map identity does not match the profile')
    tokens = mapping.get('token_ids')
    if not isinstance(tokens, list) or not 0 < len(tokens) < text['vocab_size']:
        raise ValueError('Supplied map must be a proper vocabulary subset')
    checked = [_token_id(t, text['vocab_size']) for t in tokens]
    if checked != sorted(set(checked)) or not _required_ids(config, text, tokenizer, text['vocab_size']).issubset(checked):
        raise ValueError('Supplied map must have sorted unique IDs and all special tokens')
    provenance = mapping.get('provenance')
    # A source digest is evidence of a supplied list, not of its frequency rank.
    # Require an explicit source description/revision, including on rebound maps.
    cursor = provenance
    while isinstance(cursor, dict):
        if (isinstance(cursor.get('source_url'), str) and cursor['source_url'].strip()
                and isinstance(cursor.get('source_revision'), str) and cursor['source_revision'].strip()
                and isinstance(cursor.get('source_sha256'), str) and len(cursor['source_sha256']) == 64):
            break
        cursor = cursor.get('rebound_from')
    else:
        raise ValueError('Supplied maps require source_url, source_revision and source_sha256 provenance')
    return {'path': str(path.resolve()), 'sha256': sha, 'selected_tokens': len(tokens), 'provenance': provenance}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--prompt-file', required=True, type=Path)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--gpu-uuid', required=True, help='Dedicated, currently idle GPU-... UUID')
    p.add_argument('--protected-path', type=Path, action='append', default=[])
    p.add_argument('--protected-port', type=int, action='append', default=[])
    p.add_argument('--draft-vocab-map', type=Path, action='append', default=[])
    p.add_argument('--steps', nargs='+', type=int, choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--max-new-tokens', type=int, default=292)
    p.add_argument('--context', type=int, default=262144)
    p.add_argument('--startup-timeout', type=float, default=1800)
    p.add_argument('--request-timeout', type=float, default=600)
    p.add_argument('--selected-draft-int8', action='store_true')
    p.add_argument('--ple-raw-cache-mib', type=int, choices=range(9), default=0)
    p.add_argument('--ple-mmap-advice', choices=('normal', 'random'), default='normal')
    for flag in FLAGS:
        p.add_argument('--' + flag.replace('_', '-'), action='store_true')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--authorize-isolated-execution', action='store_true')
    return p


def prepare(args):
    profile, output = args.profile.resolve(), args.output.resolve()
    validate_scope(output, profile, args.port, args.protected_path, args.protected_port)
    if not args.gpu_uuid.startswith('GPU-') or len(args.gpu_uuid) < 12:
        raise ValueError('An explicit GPU UUID, not an index or inherited visible device, is required')
    if args.execute and not args.authorize_isolated_execution:
        raise ValueError('Execution requires --authorize-isolated-execution')
    if (args.repetitions < 1 or not 1 <= args.max_new_tokens <= 32768
            or not args.max_new_tokens < args.context <= 262144
            or any(not math.isfinite(t) or t <= 0 for t in (args.startup_timeout, args.request_timeout))):
        raise ValueError('Invalid bounded sweep size/timeouts')
    if args.sm121_joint_a_prefill and not args.sm121_kernel_candidates:
        raise ValueError('Joint-A prefill requires kernel candidates')
    if args.native_routed_tensorcore and (args.native_routed_input_reuse or args.routed_finish_fusion):
        raise ValueError('Tensor Core routed execution is separate from input-reuse and split-finish experiments')
    if args.native_routed_grouped_gemm and (args.native_routed_input_reuse or args.native_routed_tensorcore):
        raise ValueError('Grouped expert GEMM conflicts with other routed projection experiments')
    config, config_sha = _read_json(profile / 'config.json')
    if not sm121_dense_profile_enabled(config):
        raise ValueError('Sweep requires the independent SM121 INT8 profile')
    validate_sm121_dense_profile_config(config)
    binding = config.get('qwen_exo_native_mid_lora')
    if not isinstance(binding, dict):
        raise ValueError('Sweep requires the unchanged full native adapter binding')
    adapter = Path(binding['adapter_path'])
    if not adapter.is_absolute() or digest(adapter) != binding['adapter_sha256']:
        raise ValueError('Native adapter identity mismatch')
    steps = list(dict.fromkeys(args.steps))
    for step in steps:
        validate_sm121_mtp(step, 1, step + 1, config)
    maps = [validate_map(path.resolve(), profile, config) for path in args.draft_vocab_map]
    if len({item['sha256'] for item in maps}) != len(maps):
        raise ValueError('Duplicate vocabulary maps are not separate controls')
    prompt = args.prompt_file.read_text(encoding='utf-8')
    if not prompt:
        raise ValueError('An explicit nonempty matched prompt is required')
    identity = {'profile': str(profile), 'config_sha256': config_sha,
                'tokenizer_sha256': digest(profile / 'tokenizer.json'),
                'index_sha256': digest(profile / 'model.safetensors.index.json'),
                'native_adapter': binding,
                'source_sha256': {str(path.relative_to(ROOT)): digest(path)
                                  for base in (ROOT / 'python', ROOT / 'scripts/qwen_exo')
                                  for path in sorted(base.rglob('*.py'))}}
    runs = []
    for map_index, mapping in enumerate([None, *maps]):
        for step in steps:
            name = f'head{map_index}-steps{step}'
            runtime = output / name / 'runtime'
            command = [sys.executable, str(ROOT / 'scripts/qwen_exo/serve_dgx_eval.py'),
                       '--profile', str(profile), '--runtime', str(runtime),
                       '--key-file', str(runtime / 'key'), '--port', str(args.port),
                       '--context', str(args.context), '--mtp-steps', str(step)]
            command += ['--ple-raw-cache-mib', str(args.ple_raw_cache_mib)]
            command += ['--ple-mmap-advice', args.ple_mmap_advice]
            for flag in FLAGS:
                if getattr(args, flag):
                    command.append('--' + flag.replace('_', '-'))
            if mapping is not None:
                command += ['--draft-vocab-map', mapping['path']]
                if args.selected_draft_int8:
                    command.append('--sm121-draft-int8')
            runs.append({'name': name, 'steps': step, 'verify_width': step + 1,
                         'map': mapping, 'runtime': str(runtime), 'command': command})
    return {'schema': 1, 'prepared_only': not args.execute, 'identity': identity,
            'gpu_uuid': args.gpu_uuid, 'port': args.port, 'host': '127.0.0.1',
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'traffic_isolation': 'new private key/runtime, loopback only, idle GPU UUID; no proxy/service changes',
            'runs': runs}, prompt


def save(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def idle_gpu(uuid):
    result = subprocess.run(['nvidia-smi', '-i', uuid, '--query-gpu=uuid', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True)
    if result.stdout.strip() != uuid:
        raise ValueError('Dedicated GPU UUID did not resolve exactly')
    processes = subprocess.run(['nvidia-smi', '-i', uuid, '--query-compute-apps=pid',
                                '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    if processes.stdout.strip():
        raise ValueError('GPU is occupied; sweep refuses to interrupt or share live evaluation')
    return {'gpu_uuid': uuid, 'compute_processes': [], 'observed_at': time.time()}


def owned_gpu_processes(uuid, group):
    result = subprocess.run(['nvidia-smi', '-i', uuid, '--query-compute-apps=pid',
                             '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    pids = [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if not pids or any(os.getpgid(pid) != group for pid in pids):
        raise ValueError('GPU ownership changed; measurement is not isolated')
    return {'pids': pids, 'process_group': group, 'observed_at': time.time()}


def unchanged_inputs(plan, run):
    identity = plan['identity']
    profile = Path(identity['profile'])
    checks = [(profile / name, identity[field]) for name, field in (
        ('config.json', 'config_sha256'), ('tokenizer.json', 'tokenizer_sha256'),
        ('model.safetensors.index.json', 'index_sha256'))]
    binding = identity['native_adapter']
    checks.append((Path(binding['adapter_path']), binding['adapter_sha256']))
    checks.extend((ROOT / name, sha) for name, sha in identity['source_sha256'].items())
    if run['map'] is not None:
        checks.append((Path(run['map']['path']), run['map']['sha256']))
    if any(digest(path) != sha for path, sha in checks):
        raise ValueError('Sweep source/profile/map identity changed after preparation')


def http(opener, port, key, endpoint, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{port}{endpoint}', data=data,
                                     headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    return opener.open(request, timeout=timeout)


def measure(opener, port, key, prompt, args, raw_path):
    payload = {'text': prompt, 'stream': True,
               'sampling_params': {'temperature': 0, 'max_new_tokens': args.max_new_tokens,
                                   'ignore_eos': True}}
    start = time.perf_counter()
    first, first_count, final, done = None, 0, None, False
    with raw_path.open('x', encoding='utf-8') as raw, http(
            opener, port, key, '/generate', payload, timeout=args.request_timeout) as response:
        for line in response:
            elapsed = time.perf_counter() - start
            decoded = line.decode('utf-8').strip()
            if not decoded.startswith('data:'):
                continue
            value = decoded[5:].strip()
            if value == '[DONE]':
                raw.write(json.dumps({'elapsed_s': elapsed, 'terminal': True}) + '\n')
                raw.flush()
                done = True
                break
            final = json.loads(value)
            raw.write(json.dumps({'elapsed_s': elapsed, 'meta_info': final.get('meta_info'),
                                  'output_sha256': hashlib.sha256(final.get('text', '').encode()).hexdigest()}) + '\n')
            raw.flush()
            if 'error' in final:
                raise ValueError('Generation failed; content is not retained in sweep receipts')
            count = final.get('meta_info', {}).get('completion_tokens', 0)
            if first is None and count > 0:
                first, first_count = elapsed, count
    total = time.perf_counter() - start
    meta = (final or {}).get('meta_info', {})
    if not done or first is None or not meta.get('finish_reason') or meta.get('spec_verify_ct', 0) <= 0:
        raise ValueError('Missing terminal generation or real speculative iteration evidence')
    count = meta['completion_tokens']
    return {'ttft_s': first, 'total_s': total, 'output_tokens': count,
            'first_event_tokens': first_count, 'iterations': meta['spec_verify_ct'],
            'accepted_length': meta['spec_accept_length'],
            'correct_draft_tokens': meta['spec_num_correct_drafts'],
            'accepted_tokens_per_iteration': count / meta['spec_verify_ct'],
            'post_first_event_wall_s': total - first,
            'end_to_end_tps': count / total,
            'post_first_event_tps': (count - first_count) / (total - first) if total > first else None,
            'output_sha256': hashlib.sha256(final.get('text', '').encode()).hexdigest(),
            'meta_info': meta}


def private_caches(run_dir):
    cache_root = run_dir / 'cache'
    cache_root.mkdir(mode=0o700)
    environment = {}
    for variable, name in (
        ('TRITON_CACHE_DIR', 'triton'),
        ('FLASHINFER_WORKSPACE_BASE', 'flashinfer'),
        ('TORCH_EXTENSIONS_DIR', 'torch-extensions'),
        ('CUDA_CACHE_PATH', 'cuda'),
        ('TORCHINDUCTOR_CACHE_DIR', 'torchinductor'),
        ('XDG_CACHE_HOME', 'xdg'),
    ):
        directory = cache_root / name
        directory.mkdir(mode=0o700)
        environment[variable] = str(directory)
    return environment


def execute(args, plan, prompt):
    if not args.execute or not args.authorize_isolated_execution:
        raise ValueError('Execution requires --execute and --authorize-isolated-execution')
    if os.name != 'posix':
        raise ValueError('Execution requires Linux process-group ownership; preparation is portable')
    from qwen_exo_booster.api_keys import ApiKeyStore
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for run in plan['runs']:
        run_dir = Path(run['runtime']).parent
        runtime = Path(run['runtime'])
        run_dir.mkdir(mode=0o700)
        runtime.mkdir(mode=0o700)
        receipt = {'status': 'starting', 'run': run, 'identity': plan['identity'],
                   'traffic_isolation': plan['traffic_isolation'], 'measurements': []}
        receipt_path = run_dir / 'receipt.json'
        process = None
        try:
            unchanged_inputs(plan, run)
            receipt['idle_gpu_before'] = idle_gpu(args.gpu_uuid)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', args.port))
            key = ApiKeyStore(runtime / 'api-keys.json').create('isolated-mtp-sweep', 'private_only')['token']
            key_path = runtime / 'key'
            with key_path.open('x', encoding='utf-8') as file:
                file.write(key)
            key_path.chmod(0o600)
            environment = dict(os.environ)
            # Never inherit another deployment's profile-specific switches.
            for name in list(environment):
                if name.startswith(('QWEN_EXO_', 'DGX_EVAL_', 'SGLANG_')):
                    del environment[name]
            environment.update(CUDA_VISIBLE_DEVICES=args.gpu_uuid,
                               PYTHONPATH=str(ROOT / 'python') + os.pathsep + str(ROOT))
            cache_environment = private_caches(run_dir)
            environment.update(cache_environment)
            receipt['private_caches'] = cache_environment
            receipt['compiler_cache_condition'] = 'new empty per-run caches before server startup; startup may warm them'
            save(receipt_path, receipt)
            with (run_dir / 'server.log').open('x', encoding='utf-8') as log:
                process = subprocess.Popen(run['command'], cwd=ROOT, env=environment,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                receipt['pid'] = process.pid
                deadline = time.monotonic() + args.startup_timeout
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'Isolated server exited: {process.returncode}')
                    try:
                        with http(opener, args.port, key, '/server_info') as response:
                            info = json.load(response)
                        break
                    except (urllib.error.URLError, TimeoutError):
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Isolated server readiness deadline')
                        time.sleep(1)
                expected = {'model_path': plan['identity']['profile'], 'host': '127.0.0.1',
                            'port': args.port, 'speculative_num_steps': run['steps'],
                            'speculative_num_draft_tokens': run['verify_width'],
                            'speculative_eagle_topk': 1, 'speculative_use_rejection_sampling': True,
                            'speculative_algorithm': 'EAGLE',
                            'speculative_accept_threshold_single': 1.0,
                            'speculative_accept_threshold_acc': 1.0,
                            'speculative_draft_model_path': plan['identity']['profile'],
                            'speculative_token_map': run['map']['path'] if run['map'] else None,
                            'qwen_exo_state_dir': str(runtime / 'state')}
                if any(info.get(k) != v for k, v in expected.items()):
                    raise ValueError('Live isolated server identity/configuration mismatch')
                receipt['observed_server_identity'] = {k: info[k] for k in expected}
                # Save only selected identity fields: server_info may contain the raw API key.
                try:
                    with http(opener, args.port, 'invalid-isolation-probe', '/v1/models'):
                        pass
                except urllib.error.HTTPError as exc:
                    if exc.code != 401:
                        raise
                else:
                    raise ValueError('Private authentication boundary is not enforced')
                receipt['unauthenticated_models_status'] = 401
                for repetition in range(args.repetitions):
                    ownership_before = owned_gpu_processes(args.gpu_uuid, process.pid)
                    measurement = measure(opener, args.port, key, prompt, args,
                                          run_dir / f'stream-{repetition}.jsonl')
                    measurement['gpu_ownership_before'] = ownership_before
                    measurement['gpu_ownership_after'] = owned_gpu_processes(args.gpu_uuid, process.pid)
                    measurement['cache_condition'] = (
                        'first measured request after server startup/warmup; not a cold-kernel claim'
                        if repetition == 0 else 'repeated supplied prefix; cache hit not assumed')
                    receipt['measurements'].append(measurement)
                    save(receipt_path, receipt)
                receipt['status'] = 'completed'
        except BaseException as exc:
            receipt['status'] = 'failed'
            receipt['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            if process is not None:
                # Own process group only: never kill by name, port, GPU or systemd unit.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
                receipt['server_exit_code'] = process.returncode
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            save(receipt_path, receipt)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Isolated sweep interrupted by signal {signum}')


def main():
    p = parser()
    args = p.parse_args()
    try:
        plan, prompt = prepare(args)
        output = args.output.resolve()
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        save(output / 'plan.json', plan)
        if args.execute:
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                execute(args, plan, prompt)
            finally:
                signal.signal(signal.SIGTERM, previous)
        print(json.dumps({'prepared': True, 'executed': args.execute,
                          'plan': str(output / 'plan.json'), 'runs': len(plan['runs'])}))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
