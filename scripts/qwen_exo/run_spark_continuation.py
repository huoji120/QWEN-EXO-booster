"""Server-owned, bounded DS3 continuation; never deploys or deletes checkpoints.

The admission JSON has schema ``spark-continuation-admission-v1``, boolean
passed/strict_passed, source_manifest_sha256, data_catalog_sha256, and parent
{adapter_sha256, state_sha256, optimizer_step: 7308}. The source manifest has a
``files`` mapping of paths relative to root/source to SHA256 strings, including
this script, the launcher, selection producer and engine. All four source trees
are verified before training. The receipt is independently pinned on the CLI.

The catalog and selection contracts come from prepare_pipeline_continuation.py.
Only its ordered suffix [125:188] is consumed first; one additional [0:188]
pass is permitted. STOP terminates the owned controller; NO_REPLAY suppresses
only the future pass. Neither marker is removed. A capacity failure permanently
excludes that window in this run, including the additional pass. At most two
typed, verified committed-acknowledgment failures may continue the unfinished
suffix at the same window. All other failures stop closed. A restart reconciles
the recorded attempt, not a fresh 7308 launch. Independent supervision continues
without a workstation session.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
       '-o', 'ServerAliveCountMax=3']
WINDOWS = (262144, 131072, 65536)
HEX = re.compile(r'[0-9a-f]{64}')
REQUIRED_SOURCE = ('scripts/qwen_exo/run_spark_continuation.py',
                   'scripts/qwen_exo/launch_spark_pipeline.py',
                   'scripts/qwen_exo/prepare_pipeline_continuation.py',
                   'scripts/qwen_exo/run_native_pipeline.py',
                   'python/qwen_exo_booster/native_pipeline_training.py',
                   'python/qwen_exo_booster/native_pipeline_dataset.py',
                   'python/qwen_exo_booster/native_pipeline_checkpoint.py',
                   'python/qwen_exo_booster/native_context_collectives.py',
                   'python/qwen_exo_booster/native_context_attention.py',
                   'python/qwen_exo_booster/native_context_model.py',
                   'python/qwen_exo_booster/native_context_optimizer.py',
                   'python/qwen_exo_booster/native_long_context_qsa.py',
                   'python/qwen_exo_booster/native_qsa_row_reduce.py',
                   'python/qwen_exo_booster/native_pipeline_kernel_policy.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def identity(pid):
    try:
        # comm may contain spaces and parentheses; fields after the final ')' start at 3.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return None
        return {'host': socket.gethostname(), 'pid': pid, 'start_ticks': int(stat[19]),
                'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(saved):
    return bool(saved and identity(saved['pid']) == saved)


def terminate(saved):
    if alive(saved):
        os.kill(saved['pid'], signal.SIGTERM)


def remote(host, arguments, **kwargs):
    argv = arguments if host == socket.gethostname() else SSH + [host, shlex.join(arguments)]
    return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=kwargs.pop('timeout', 120), **kwargs)


def remote_json(host, code, *arguments):
    response = remote(host, ['python3', '-c', code, *map(str, arguments)])
    require(response.returncode == 0, 'Remote metadata operation failed on ' + host)
    return json.loads(response.stdout)


def container_path(root, path):
    return '/training/' + str(Path(path).resolve().relative_to(root)).replace(os.sep, '/')


def copy_named(host, source, destination, expected_sha, expected_bytes):
    """Stream only an explicitly named file, never rsync a directory or a glob."""
    source, destination = Path(source), Path(destination)
    if host == socket.gethostname() and source == destination:
        require(source.stat().st_size == expected_bytes and sha(source) == expected_sha,
                'Local committed file hash/size mismatch')
        return
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if destination.exists():
        require(destination.stat().st_size == expected_bytes and sha(destination) == expected_sha,
                'Existing collected file is corrupt; refusing replacement')
        return
    partial = destination.with_name(destination.name + '.incoming-' + uuid.uuid4().hex)
    argv = ['cat', '--', str(source)]
    if host != socket.gethostname():
        argv = SSH + [host, shlex.join(argv)]
    with partial.open('xb') as stream:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.DEVNULL)
        try:
            require(child.wait(timeout=1800) == 0, 'Named checkpoint transfer failed')
        except BaseException:
            child.kill()
            child.wait()
            raise
        stream.flush()
        os.fsync(stream.fileno())
    require(partial.stat().st_size == expected_bytes and sha(partial) == expected_sha,
            'Transferred committed file hash/size mismatch')
    partial.replace(destination)


def push_named(host, path):
    """Use SSH stdin with an exclusive temporary file and verify before rename."""
    if host == socket.gethostname():
        return
    path = Path(path)
    code = '''import hashlib,os,pathlib,sys,uuid
p=pathlib.Path(sys.argv[1]); expected=sys.argv[2]; size=int(sys.argv[3])
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
p.parent.mkdir(parents=True,exist_ok=True)
if p.exists():
 if p.stat().st_size!=size or digest(p)!=expected: raise RuntimeError('existing owned file mismatch')
 # Drain stdin to avoid a broken pipe when the caller sends an already present file.
 while sys.stdin.buffer.read(8388608): pass
else:
 t=p.with_name(p.name+'.incoming-'+uuid.uuid4().hex)
 with t.open('xb') as f:
  for b in iter(lambda:sys.stdin.buffer.read(8388608),b''): f.write(b)
  f.flush();os.fsync(f.fileno())
 if t.stat().st_size!=size or digest(t)!=expected: raise RuntimeError('transfer digest mismatch')
 t.replace(p)
 fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
'''
    with path.open('rb') as stream:
        result = subprocess.run(SSH + [host, shlex.join(['python3', '-c', code,
            str(path), sha(path), str(path.stat().st_size)])], stdin=stream,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
    require(result.returncode == 0, 'Owned file distribution failed on ' + host)


def cleanup_owned(state):
    """Reuse the launcher's label guard, never act on global Docker/services."""
    import importlib.util
    path = Path(state['root']) / 'source/scripts/qwen_exo/launch_spark_pipeline.py'
    spec = importlib.util.spec_from_file_location('owned_pipeline_launcher', path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    outcomes = []
    if state.get('attempts'):
        attempt = state['attempts'][-1]
        run_id = attempt['run_id']
        for rank, host in enumerate(attempt.get('hosts', state['hosts'])):
            try:
                outcomes.append(launcher.stop_owned(host, f'qwen250k-{run_id}-r{rank}', run_id))
            except Exception as exc:
                outcomes.append({'host': host, 'error_type': type(exc).__name__, 'error': str(exc)})
    return outcomes


def require_stopped(state):
    outcomes = cleanup_owned(state)
    require(not state.get('attempts') or (len(outcomes) == 4
            and all(item.get('status') in ('absent', 'stopped') for item in outcomes)),
            'Previous owned containers are not confirmed stopped/absent')
    return outcomes


def watchdog(directory, owner):
    directory = Path(directory)
    signalled_controller, stopping_at = None, None
    while True:
        state = load(directory / 'phase.json')
        if state.get('owner') != owner:
            return  # An old watchdog must never terminate a replacement owner.
        controller = state.get('controller')
        owner_alive = alive(owner)
        stopping = (directory / 'STOP').exists() or not owner_alive or state['status'] in ('failed', 'stopped')
        record = {'time': time.time(), 'supervisor': identity(os.getpid()),
                  'owner': owner, 'owner_alive': owner_alive, 'controller': controller,
                  'controller_alive': alive(controller), 'phase': state['phase'],
                  'status': state['status'], 'stop_requested': (directory / 'STOP').exists()}
        if stopping:
            if controller != signalled_controller:
                if state.get('termination_requested') != controller:
                    terminate(controller)
                signalled_controller = controller
                stopping_at = time.monotonic()
            if not alive(controller) or (stopping_at is not None and time.monotonic() - stopping_at >= 45):
                record['cleanup'] = cleanup_owned(state)
                atomic(directory / 'heartbeat.json', record)
                confirmed = not state.get('attempts') or (len(record['cleanup']) == 4 and all(
                    item.get('status') in ('absent', 'stopped') for item in record['cleanup']))
                if confirmed and (not owner_alive or state['status'] in ('failed', 'stopped', 'completed')):
                    return
        atomic(directory / 'heartbeat.json', record)
        if state['status'] == 'completed':
            return
        time.sleep(5)


def verify_admission(args, root, directory):
    require(sha(args.admission) == args.admission_sha256, 'Admission receipt hash mismatch')
    receipt = load(args.admission)
    require(receipt.get('schema') == 'spark-continuation-admission-v1'
            and receipt.get('passed') is True and receipt.get('strict_passed') is True,
            'Strict numerical admission is required')
    parent = {'adapter_sha256': args.adapter_sha256, 'state_sha256': args.state_sha256,
              'optimizer_step': 7308}
    require(receipt.get('parent') == parent, 'Numerical admission parent identity mismatch')
    source_hash, data_hash = sha(args.source_manifest), sha(args.catalog)
    require(receipt.get('source_manifest_sha256') == source_hash
            and receipt.get('data_catalog_sha256') == data_hash,
            'Numerical admission source/data identity mismatch')
    files = load(args.source_manifest)['files']
    require(isinstance(files, dict) and all(name in files for name in REQUIRED_SOURCE),
            'Source manifest omits required orchestration/engine files')
    for name, digest in files.items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts
                and HEX.fullmatch(digest), 'Unsafe source manifest entry')
    code = '''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]);files=json.loads(sys.argv[2]);out={}
for name,expected in files.items():
 p=(root/name).resolve()
 if not p.is_relative_to(root.resolve()): raise RuntimeError('source path escape')
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 out[name]=h.hexdigest()
print(json.dumps(out))
'''
    for host in args.hosts:
        require(remote_json(host, code, root / 'source', json.dumps(files)) == files,
                'Source identity mismatch on ' + host)
    require(sha(__file__) == files['scripts/qwen_exo/run_spark_continuation.py'],
            'Executing supervisor differs from admitted source')
    catalog = load(args.catalog)
    identities = catalog.get('ordered_target_identities')
    require(catalog.get('schema') == 'native-pipeline-continuation-catalog-v1'
            and catalog.get('initial_cursor') == 125 and isinstance(identities, list)
            and len(identities) == 188 and len(set(identities)) == 188
            and all(isinstance(x, str) and x for x in identities), 'Invalid DS3 ordered catalog')
    require(all(str(window) in catalog.get('windows', {}) for window in WINDOWS),
            'Missing prepared fallback window')
    proof_path = Path(catalog['continuation_proof'])
    if proof_path.is_relative_to('/training'):
        proof_path = root / proof_path.relative_to('/training')
    private_proof = directory / 'admitted-continuation-proof.json'
    proof_bytes = (private_proof if private_proof.exists() else proof_path).read_bytes()
    require(hashlib.sha256(proof_bytes).hexdigest() == catalog['continuation_proof_sha256'],
            'Catalog continuation proof hash mismatch')
    proof = json.loads(proof_bytes)
    for pair in (catalog.get('parent_pair', {}), proof.get('parent_pair', {})):
        require(pair.get('adapter_sha256') == args.adapter_sha256
                and pair.get('training_state_sha256') == args.state_sha256,
                'Catalog/proof parent pair mismatch')
    require(proof.get('training_state_sha256') == args.state_sha256
            and proof.get('optimizer_step') == 7308 and proof.get('logical_old_cursor') == 125
            and proof.get('completed_target_identities') == identities[:125]
            and proof.get('remaining_target_identities') == identities[125:],
            'Catalog continuation cursor/order/state proof mismatch')
    if not private_proof.exists():
        with private_proof.open('xb') as stream:
            stream.write(proof_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        private_proof.chmod(0o400)
    return catalog, {'admission_sha256': args.admission_sha256,
                     'source_manifest_sha256': source_hash, 'data_catalog_sha256': data_hash,
                     'parent': parent, 'profile': args.profile,
                     'weight_manifest_sha256': args.weight_manifest_sha256}


def prepare_selection(args, root, directory, attempt, identities):
    selected = directory / ('selection-' + attempt['run_id'])
    selected.mkdir(mode=0o700)
    target_file = selected / 'requested-target-identities.json'
    atomic(target_file, identities)
    command = [sys.executable, str(root / 'source/scripts/qwen_exo/prepare_pipeline_continuation.py'),
               'select', '--catalog', args.catalog, '--ordered-target-identities', str(target_file),
               '--window', str(attempt['window']), '--output-dir', str(selected / 'prepared'),
               '--training-root', str(root)]
    environment = dict(os.environ, PYTHONPATH=str(root / 'source/python'))
    with (selected / 'producer.log').open('xb') as log:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, env=environment)
    require(result.returncode == 0, 'Selection producer failed; see private producer.log')
    selection = load(selected / 'prepared/selection.json')
    require(selection.get('catalog_sha256') == attempt['catalog_sha256']
            and sha(args.catalog) == attempt['catalog_sha256'], 'Selection catalog admission changed')
    require(selection['ordered_target_identities'] == identities
            and selection['target_count'] == len(identities)
            and type(selection['max_actual_tokens']) is int
            and 2 <= selection['max_actual_tokens'] <= attempt['window'],
            'Selection target order/count/actual length mismatch')
    for key in ('data', 'precomputed_think', 'sample_order'):
        path = Path(selection[key]).resolve()
        require(path.is_relative_to(selected) and path.is_file()
                and sha(path) == selection[key + '_sha256'], 'Selected file identity mismatch: ' + key)
        selection[key] = str(path)
        for host in args.hosts:
            push_named(host, path)
    order = load(selection['sample_order'])
    require(order.get('schema') == 'native-pipeline-sample-order-v1'
            and order.get('prepared_sha256') == selection['data_sha256']
            and order.get('indices') == list(range(len(identities)))
            and len(order.get('sample_hashes', [])) == len(identities), 'Invalid explicit sample order')
    return selection


def event_summary(path):
    summary = {'committed_step': 0, 'verified_steps': 0, 'loss_sum': 0.0,
               'actual_max_tokens': 0, 'last_loss': None}
    if not path.exists():
        return summary
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                # A live trailing record can be incomplete. Earlier broken rows are rejected below.
                require(stream.read() == '', 'Malformed nonterminal training event')
                break
            if event.get('event') == 'checkpoint_committed':
                summary['committed_step'] = max(summary['committed_step'], event['optimizer_step'])
                summary['checkpoint_receipt'] = {key: event.get(key) for key in
                    ('optimizer_step', 'directory', 'complete_sha256', 'shards')}
            if event.get('event') == 'step_verified':
                loss = event.get('loss')
                require(type(loss) in (float, int) and math.isfinite(loss), 'Nonfinite training loss')
                summary['verified_steps'] += 1
                summary['loss_sum'] += loss
                summary['last_loss'] = loss
                summary['actual_max_tokens'] = max(summary['actual_max_tokens'], event['tokens'])
    if summary['verified_steps']:
        summary['mean_step_loss'] = summary['loss_sum'] / summary['verified_steps']
    return summary


def collect_latest(args, root, attempt):
    run = root / 'runs' / attempt['run_id']
    complete = sorted(run.glob('step-*/COMPLETE.json'), key=lambda p: p.parent.name)
    summaries = []
    for rank, host in enumerate(args.hosts):
        source = run / f'rank-{rank:02d}/events.jsonl'
        if rank == 0:
            summaries.append(event_summary(source))
        else:
            # Metadata only: never fetch trajectory, prompt, reasoning or token bodies.
            info = remote_json(host, '''import json,pathlib,sys
p=pathlib.Path(sys.argv[1]);step=0;receipt=None
if p.exists():
 for line in p.read_text().splitlines():
  try: e=json.loads(line)
  except json.JSONDecodeError: continue
  if e.get('event')=='checkpoint_committed' and e['optimizer_step']>=step:
   step=e['optimizer_step'];receipt={k:e.get(k) for k in ('optimizer_step','directory','complete_sha256','shards')}
print(json.dumps({'committed_step':step,'checkpoint_receipt':receipt}))''', source)
            summaries.append(info)
    failures = [remote_json(host, '''import pathlib,sys
p=pathlib.Path(sys.argv[1]);print(p.read_text() if p.exists() else '{}')''',
        run / f'rank-{rank:02d}/failure.json') for rank, host in enumerate(args.hosts)]
    attempt['failure_reports'] = failures
    publication_receipts = [s.get('checkpoint_receipt') for s in summaries if s.get('checkpoint_receipt')]
    for failure in failures:
        if failure.get('publication_status') == 'committed_acknowledgment_failed':
            require(isinstance(failure.get('checkpoint'), dict), 'Lost acknowledgment lacks typed checkpoint identity')
            publication_receipts.append(failure['checkpoint'])
    reported = max(s['committed_step'] for s in summaries)
    reported = max([reported] + [r['optimizer_step'] for r in publication_receipts])
    if not complete:
        require(reported == 0, 'Reported committed update has no COMPLETE; refusing older resume')
        return None, summaries[0]
    latest = complete[-1]
    manifest = load(latest)  # Never skip a corrupt latest COMPLETE in favour of an older one.
    require(manifest.get('schema') == 'native-pipeline-lora-complete-v1'
            and manifest.get('world_size') == 4, 'Invalid latest COMPLETE schema')
    require(manifest.get('source') == {'adapter_sha256': args.adapter_sha256,
                                      'state_sha256': args.state_sha256}, 'Committed parent hash mismatch')
    progress = manifest['progress']
    cursor, step = progress['next_sample_index'], progress['optimizer_step']
    require(type(cursor) is int and 1 <= cursor <= attempt['selection']['target_count']
            and type(step) is int and step == attempt['base_step'] + cursor
            and latest.parent.name == f'step-{step:06d}' and reported <= step,
            'Committed cursor/step mismatch or a newer reported commit is missing')
    require(manifest['training']['prepared_sha256'] == attempt['selection']['data_sha256'],
            'Committed dataset identity mismatch')
    receipts = manifest['shards']
    require(isinstance(receipts, list) and len(receipts) == 4, 'Incomplete committed shard receipts')
    manifest_sha = sha(latest)
    for receipt in publication_receipts:
        if receipt['optimizer_step'] == step:
            require(receipt.get('complete_sha256') == manifest_sha
                    and receipt.get('directory') in (str(latest.parent), container_path(root, latest.parent)),
                    'Latest COMPLETE differs from published commit identity')
            if receipt.get('shards') is not None:
                require(receipt['shards'] == receipts, 'Published shard receipts differ from latest COMPLETE')
    for rank, (host, receipt) in enumerate(zip(args.hosts, receipts)):
        require(receipt.get('rank') == rank and receipt.get('file') == f'rank-{rank:05d}.pt'
                and type(receipt.get('bytes')) is int and receipt['bytes'] > 0
                and isinstance(receipt.get('sha256'), str) and HEX.fullmatch(receipt['sha256']),
                'Invalid committed rank receipt')
        shard = latest.parent / receipt['file']
        owner = remote_json(host, '''import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]);h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8388608),b''):h.update(b)
print(json.dumps({'bytes':p.stat().st_size,'sha256':h.hexdigest()}))''', shard)
        require(owner == {'bytes': receipt['bytes'], 'sha256': receipt['sha256']},
                'Committed owner shard missing/corrupt; cached coordinator copy cannot substitute')
        copy_named(host, shard, shard, receipt['sha256'], receipt['bytes'])
    # Rank zero now owns all four shards for reassembly. Other ranks retain their
    # original owned shard; ordinary distributed reload broadcasts COMPLETE.
    return {'directory': str(latest.parent), 'complete_sha256': manifest_sha,
            'optimizer_step': step, 'cursor': cursor}, summaries[0]


def _reconcile_checkpoint(args, root, state, attempt):
    checkpoint, summary = collect_latest(args, root, attempt)
    state['progress_summary'] = summary
    consumed = checkpoint['cursor'] if checkpoint else 0
    if checkpoint:
        state['parent_checkpoint'] = checkpoint
        state['optimizer_step'] = checkpoint['optimizer_step']
    state['phase_cursor'] = attempt['start_cursor'] + consumed
    attempt.update(reconciled=True, consumed=consumed, checkpoint=checkpoint,
                   finished_at=time.time())
    return checkpoint, consumed


def capacity_failure(args, root, attempt):
    run = root / 'runs' / attempt['run_id']
    evidence = []
    fatal = re.compile(r'mismatch|corrupt|nonfinite|non-finite|NaN|Inf gradient|'
                       r'invalid.{0,30}(state|schema|Adam|tensor)|'
                       r'(state|schema|Adam|tensor).{0,30}(invalid|missing)|identity.{0,30}changed', re.I)
    capacity = re.compile(r'CUDA out of memory|CUDA error: out of memory|'
                          r'pipeline_sequence_capacity_exceeded|'
                          r'pipeline_context_capacity_exceeded', re.I)
    for rank, host in enumerate(args.hosts):
        result = remote_json(host, '''import json,pathlib,subprocess,sys
p=pathlib.Path(sys.argv[1]); result={}
f=p/'failure.json'
if f.exists(): result['failure']=json.loads(f.read_text())
r=subprocess.run(['docker','inspect','--format','{{json .}}',sys.argv[2]],capture_output=True,text=True)
if r.returncode==0:
 d=json.loads(r.stdout)
 if d.get('Config',{}).get('Labels',{}).get('qwen-exo-pipeline-run')==sys.argv[3]:
  result['oom_killed']=d.get('State',{}).get('OOMKilled') is True
print(json.dumps(result))''', run / f'rank-{rank:02d}',
            f"qwen250k-{attempt['run_id']}-r{rank}", attempt['run_id'])
        failure = result.get('failure', {})
        text = str(failure.get('error_type', '')) + ': ' + str(failure.get('error', ''))
        # Logs can contain a CUDA OOM before a peer's collective reports only a disconnect.
        logfile = run / 'controller-logs' / (host + '.log')
        logtext = logfile.read_text(errors='replace') if logfile.exists() else ''
        if fatal.search(text) or fatal.search(logtext):
            return False, [{'rank': rank, 'classification': 'integrity_or_numeric_failure'}]
        match = capacity.search(text) or capacity.search(logtext)
        observed = attempt.get('host_processes', {}).get(host, {})
        cgroup_oom = observed.get('oom_killed') or observed.get('memory_events', {}).get('oom_kill', 0) > 0
        if match or result.get('oom_killed') or cgroup_oom:
            evidence.append({'rank': rank, 'classification': match.group(0) if match else 'owned_cgroup_oom'})
    return bool(evidence), evidence


def trainer_command(args, root, attempt, parent):
    selection = attempt['selection']
    command = [sys.executable, str(root / 'source/scripts/qwen_exo/launch_spark_pipeline.py'),
               '--root', str(root), '--hosts', *args.hosts, '--run-id', attempt['run_id'],
               '--master-addr', args.master_addr, '--master-port', str(args.master_port), '--',
               '--profile', args.profile, '--initial-adapter', args.initial_adapter,
               '--training-state', args.training_state, '--adapter-sha256', args.adapter_sha256,
               '--state-sha256', args.state_sha256, '--weight-manifest', args.weight_manifest,
               '--weight-manifest-sha256', args.weight_manifest_sha256,
               '--mode', 'train', '--authorize-gpu', '--authorize-training', '--transfer-dataset',
               '--data', container_path(root, selection['data']),
               '--precomputed-think', container_path(root, selection['precomputed_think']),
               '--precomputed-think-sha256', selection['precomputed_think_sha256'],
               '--sample-order', container_path(root, selection['sample_order']),
               '--sample-order-sha256', selection['sample_order_sha256'],
               '--steps', str(selection['target_count']), '--max-context-tokens', str(attempt['window'])]
    if parent:
        require(sha(Path(parent['directory']) / 'COMPLETE.json') == parent['complete_sha256'],
                'Admitted parent COMPLETE changed')
        command += ['--resume-directory', container_path(root, parent['directory'])]
    for name in ('query_chunk_size', 'checkpoint_group_size', 'head_chunk_size',
                 'transfer_chunk_mib', 'collective_timeout_seconds'):
        command += ['--' + name.replace('_', '-'), str(getattr(args, name))]
    command += ['--gpu-memory-fraction', str(args.gpu_memory_fraction)]
    if args.offload_checkpoints:
        command.append('--offload-checkpoints')
    return command


def capture_host_processes(args, attempt):
    code = '''import json,pathlib,subprocess,sys
r=subprocess.run(['docker','inspect','--format','{{json .}}',sys.argv[1]],capture_output=True,text=True)
out={}
if r.returncode==0:
 d=json.loads(r.stdout)
 if d.get('Config',{}).get('Labels',{}).get('qwen-exo-pipeline-run')!=sys.argv[2]:
  raise RuntimeError('container ownership mismatch')
 pid=d.get('State',{}).get('Pid',0)
 out={'container_id':d['Id'],'pid':pid,'oom_killed':d.get('State',{}).get('OOMKilled') is True}
 if pid:
  p=pathlib.Path('/proc')/str(pid)
  try:
   out['start_ticks']=int((p/'stat').read_text().rsplit(')',1)[1].split()[19])
   out['boot_id']=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
   for line in (p/'cgroup').read_text().splitlines():
    if line.startswith('0::'):
     c=pathlib.Path('/sys/fs/cgroup')/line[3:].lstrip('/')/'memory.events'
     if c.exists(): out['memory_events']={k:int(v) for k,v in (row.split() for row in c.read_text().splitlines())}
  except FileNotFoundError: out['exited_during_observation']=True
print(json.dumps(out))
'''
    records = attempt.setdefault('host_processes', {})
    for rank, host in enumerate(args.hosts):
        record = remote_json(host, code, f"qwen250k-{attempt['run_id']}-r{rank}", attempt['run_id'])
        if record:
            old = records.get(host)
            require(not old or old['container_id'] == record['container_id'],
                    'Owned container identity changed')
            if old:
                record['oom_killed'] = record.get('oom_killed') or old.get('oom_killed')
                for key, value in old.get('memory_events', {}).items():
                    record.setdefault('memory_events', {})[key] = max(value, record.get('memory_events', {}).get(key, 0))
            records[host] = record


def supervise(args, root, directory, state, attempt):
    log = directory / (attempt['run_id'] + '.log')
    command = trainer_command(args, root, attempt, state['parent_checkpoint'])
    read_fd, write_fd = os.pipe()
    bootstrap = ('import os,sys;fd=int(sys.argv[1]);go=os.read(fd,1);os.close(fd);'
                 'sys.exit(1) if go!=b"1" else os.execv(sys.argv[2],sys.argv[2:])')
    try:
        with log.open('xb') as stream:
            process = subprocess.Popen([sys.executable, '-c', bootstrap, str(read_fd), *command],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(read_fd,))
        state['controller'] = identity(process.pid)
        require(state['controller'] is not None, 'Controller exited before durable ownership handoff')
        attempt['controller'] = state['controller']
        state['status'] = 'running'
        atomic(directory / 'phase.json', state)
        # The controller cannot start containers until its PID/start identity is
        # durable. Owner death before this byte closes the pipe and aborts launch.
        suppress_replay = (state['phase'] == 'replay' and state['phase_cursor'] == 0
                           and (directory / 'NO_REPLAY').exists())
        cancelled = (directory / 'STOP').exists() or suppress_replay
        if cancelled:
            attempt['launch_cancelled'] = True
            attempt['reconciled'] = True
            state.update(status='stopped' if (directory / 'STOP').exists() else 'completed',
                         replay_suppressed=suppress_replay)
            atomic(directory / 'phase.json', state)
        else:
            os.write(write_fd, b'1')
    finally:
        os.close(read_fd)
        os.close(write_fd)
    if cancelled:
        process.wait(timeout=30)
        state['controller'] = None
        state['shutdown_receipts'] = require_stopped(state)
        atomic(directory / 'phase.json', state)
        return
    while process.poll() is None:
        # The independent watchdog owns marker-driven SIGTERM. Repeating it here
        # could interrupt the launcher's own bounded container cleanup.
        state['updated_at'] = time.time()
        state['progress_summary'] = event_summary(root / 'runs' / attempt['run_id'] / 'rank-00/events.jsonl')
        observed_step = state['progress_summary']['committed_step']
        if observed_step:
            state['observed_progress'] = {
                'optimizer_step': observed_step,
                'phase_cursor': attempt['start_cursor'] + observed_step - attempt['base_step'],
                'checkpoint': str(root / 'runs' / attempt['run_id'] / f'step-{observed_step:06d}'),
                'window': attempt['window'], 'verification': 'awaiting_all_shard_collection'}
        launch = root / 'runs' / attempt['run_id'] / 'launch.json'
        if launch.exists() and 'launch' not in attempt:
            attempt['launch'] = load(launch)
            attempt['local_child_identities'] = [identity(pid) for pid in attempt['launch']['child_pids']]
        if time.monotonic() - attempt.get('last_host_observation', 0) >= 15:
            capture_host_processes(args, attempt)
            attempt['last_host_observation'] = time.monotonic()
        atomic(directory / 'phase.json', state)
        time.sleep(5)
    attempt['controller_exit_code'] = process.returncode
    state['controller'] = None
    state['status'] = 'reconciling'
    atomic(directory / 'phase.json', state)


def run(args):
    root, directory = Path(args.root).resolve(), Path(args.output).resolve()
    require(socket.gethostname() == args.hosts[0] and len(set(args.hosts)) == 4
            and all(re.fullmatch(r'[A-Za-z0-9._-]+', host) for host in args.hosts),
            'Run on coordinator with four strict SSH aliases')
    require(directory.is_relative_to(root) and not directory.is_relative_to(root / 'source')
            and directory != root and directory != root / 'runs', 'Output must be a private subdirectory of root')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / 'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = directory / 'admitted-catalog.json'
        if snapshot.exists():
            args.catalog = str(snapshot)
        catalog, bindings = verify_admission(args, root, directory)
        if not snapshot.exists():
            raw = Path(args.catalog).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == bindings['data_catalog_sha256'],
                    'Catalog changed during admission')
            with snapshot.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            snapshot.chmod(0o400)
        args.catalog = str(snapshot)
        require(sha(snapshot) == bindings['data_catalog_sha256'] and load(snapshot) == catalog,
                'Private catalog snapshot differs from admitted content')
        state_path = directory / 'phase.json'
        if state_path.exists():
            state = load(state_path)
            require(state['bindings'] == bindings, 'Restart source/data/parent admission changed')
            require(not alive(state.get('controller')), 'Owned controller is still running; do not duplicate')
            require(state['hosts'] == args.hosts and state['root'] == str(root), 'Takeover topology changed')
            state['shutdown_receipts'] = require_stopped(state)
            if state['status'] in ('completed', 'stopped', 'failed'):
                if state['attempts']:
                    attempt = state['attempts'][-1]
                    if attempt.get('controller') and not attempt.get('reconciled'):
                        _reconcile_checkpoint(args, root, state, attempt)
                state['controller'] = None
                atomic(state_path, state)
                return 0 if state['status'] == 'completed' else 1
        else:
            state = {'schema': 'spark-continuation-state-v1', 'bindings': bindings,
                     'phase': 'remaining', 'phase_cursor': 125, 'status': 'admitted',
                     'parent_checkpoint': None, 'optimizer_step': 7308,
                     'rejected_windows': [], 'attempts': [], 'controller': None,
                     'created_at': time.time(), 'run_token': uuid.uuid4().hex[:10]}
        state['root'] = str(root)
        state['hosts'] = args.hosts
        state['owner'] = identity(os.getpid())
        atomic(state_path, state)
        watcher = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
            '--watchdog', str(directory), '--owner-json', json.dumps(state['owner'])],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        state['watchdog'] = identity(watcher.pid)
        atomic(state_path, state)
        previous = {}
        def stop(_signal, _frame):
            (directory / 'STOP').touch(exist_ok=True)
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous[sig] = signal.signal(sig, stop)
        try:
            while True:
                if state['attempts'] and not state['attempts'][-1].get('reconciled'):
                    attempt = state['attempts'][-1]
                    require('selection' in attempt, 'Interrupted selection preparation; manual review required')
                    state['shutdown_receipts'] = require_stopped(state)
                    checkpoint, consumed = _reconcile_checkpoint(args, root, state, attempt)
                    if (directory / 'STOP').exists():
                        state['status'] = 'stopped'
                        atomic(state_path, state)
                        return 1
                    is_capacity, evidence = capacity_failure(args, root, attempt)
                    attempt['failure_evidence'] = evidence
                    require(not any(e['classification'] == 'integrity_or_numeric_failure' for e in evidence),
                            'Integrity/numeric failure after COMPLETE; no continuation')
                    ack_failed = checkpoint is not None and any(
                        f.get('publication_status') == 'committed_acknowledgment_failed'
                        and f['checkpoint']['optimizer_step'] == checkpoint['optimizer_step']
                        for f in attempt['failure_reports'])
                    if ack_failed:
                        peer_disconnect = re.compile(r'Connection closed by peer|Connection reset by peer|'
                            r'Connection timed out|Timed out waiting .*(recv|send)|monitoredBarrier', re.I)
                        require(all(not f or f.get('publication_status') in
                            ('committed_acknowledgment_failed', 'indeterminate')
                            or peer_disconnect.search(str(f.get('error', '')))
                            for f in attempt['failure_reports']),
                            'Lost acknowledgment accompanied by unrelated worker failure')
                    if consumed < attempt['selection']['target_count']:
                        if ack_failed and not is_capacity:
                            require(state.get('ack_continuations', 0) < 2,
                                    'Bounded committed-acknowledgment continuation budget exhausted')
                            state['ack_continuations'] = state.get('ack_continuations', 0) + 1
                            state['next_window'] = attempt['window']
                            attempt['continuation_reason'] = 'committed_acknowledgment_failed'
                        else:
                            require(is_capacity, 'Non-capacity failure; latest committed update preserved, no retry')
                            state['rejected_windows'].append(attempt['window'])
                    elif attempt.get('controller_exit_code', 1) != 0:
                        result_path = root / 'runs' / attempt['run_id'] / 'controller-result.json'
                        result = load(result_path) if result_path.exists() else {}
                        require(result.get('passed') is True or ack_failed,
                                'Unexpected failure after final COMPLETE; manual review required')
                    atomic(state_path, state)
                if (directory / 'STOP').exists():
                    state['status'] = 'stopped'
                    atomic(state_path, state)
                    return 1
                if state['phase_cursor'] == 188:
                    if state['phase'] == 'replay' or (directory / 'NO_REPLAY').exists():
                        state['status'] = 'completed'
                        state['replay_suppressed'] = state['phase'] != 'replay'
                        atomic(state_path, state)
                        return 0
                    state.update(phase='replay', phase_cursor=0, status='admitted')
                    atomic(state_path, state)
                windows = [w for w in WINDOWS if w not in state['rejected_windows']]
                require(windows, 'All authorized context windows exhausted; no further retry')
                number = len(state['attempts'])
                require(number < 6, 'Bounded attempt policy exhausted')
                attempt = {'run_id': f"ds3-{state['run_token']}-{number}", 'phase': state['phase'],
                           'start_cursor': state['phase_cursor'], 'base_step': state['optimizer_step'],
                           'window': state.pop('next_window', windows[0]), 'started_at': time.time(),
                           'hosts': list(args.hosts), 'catalog_sha256': bindings['data_catalog_sha256']}
                state['attempts'].append(attempt)
                state['status'] = 'preparing'
                atomic(state_path, state)
                attempt['selection'] = prepare_selection(args, root, directory, attempt,
                    catalog['ordered_target_identities'][state['phase_cursor']:])
                atomic(state_path, state)
                if (directory / 'STOP').exists():
                    state['status'] = 'stopped'
                    atomic(state_path, state)
                    return 1
                if (state['phase'] == 'replay' and state['phase_cursor'] == 0
                        and (directory / 'NO_REPLAY').exists()):
                    state.update(status='completed', replay_suppressed=True)
                    atomic(state_path, state)
                    return 0
                supervise(args, root, directory, state, attempt)
                if state['status'] in ('completed', 'stopped'):
                    return 0 if state['status'] == 'completed' else 1
        except BaseException as exc:
            state.update(status='failed', error_type=type(exc).__name__, error=str(exc), updated_at=time.time(),
                         termination_requested=state.get('controller'))
            atomic(state_path, state)
            terminate(state.get('controller'))
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    if '--watchdog' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('--watchdog', required=True)
        parser.add_argument('--owner-json', required=True)
        args = parser.parse_args()
        watchdog(args.watchdog, json.loads(args.owner_json))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--catalog', required=True)
    parser.add_argument('--admission', required=True)
    parser.add_argument('--admission-sha256', required=True)
    parser.add_argument('--source-manifest', required=True)
    parser.add_argument('--hosts', nargs=4, default=['spark-1', 'spark-2', 'spark-3', 'spark-4'])
    parser.add_argument('--master-addr', default='192.168.200.11')
    parser.add_argument('--master-port', type=int, default=29641)
    for name in ('profile', 'initial-adapter', 'training-state', 'adapter-sha256',
                 'state-sha256', 'weight-manifest', 'weight-manifest-sha256'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--query-chunk-size', type=int, default=128)
    parser.add_argument('--checkpoint-group-size', type=int, default=1)
    parser.add_argument('--head-chunk-size', type=int, default=128)
    parser.add_argument('--transfer-chunk-mib', type=int, default=64)
    parser.add_argument('--collective-timeout-seconds', type=int, default=21600)
    parser.add_argument('--gpu-memory-fraction', type=float, default=.85)
    parser.add_argument('--offload-checkpoints', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        directory = Path(args.output).resolve()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (directory / ('supervisor-' + uuid.uuid4().hex + '.log')).open('xb') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                *[arg for arg in sys.argv[1:] if arg != '--detach']], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({'launched': True, 'owner': identity(child.pid), 'output': str(directory),
                          'training_started': False}), flush=True)
        return
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
