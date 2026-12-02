"""Run the four Spark workers from spark-1 and stop only this run on failure.

The native trainer is launched through each node's isolated run-pipeline.sh.
No image, model, source profile, or serving service is modified by this launcher.
The controller can run in a detached server session; its child stdin is closed.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import time


SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15']


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    temporary = path.with_suffix('.partial')
    with temporary.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def command(host, arguments):
    return arguments if host == socket.gethostname() else SSH + [host, shlex.join(arguments)]


def stop_owned(host, name, run_id):
    def listed(identifier, by_id=False):
        selector = ('id=' + identifier) if by_id else ('name=^/' + identifier + '$')
        response = subprocess.run(command(host, ['docker', 'container', 'ls', '-a', '-q',
            '--no-trunc', '--filter', selector]), capture_output=True, text=True, timeout=30)
        if response.returncode:
            raise RuntimeError('Container inspection transport/daemon failure on ' + host)
        return response.stdout.split()
    def inspect(identifier):
        template = '{"id":{{json .Id}},"state":{{json .State}},"labels":{{json .Config.Labels}}}'
        response = subprocess.run(command(host, ['docker', 'inspect', '--format', template, identifier]),
                                  capture_output=True, text=True, timeout=30)
        if response.returncode:
            if not listed(identifier, True):
                return None
            raise RuntimeError('Owned container could not be inspected on ' + host)
        return json.loads(response.stdout)
    ids = listed(name)
    if not ids:
        return {'host': host, 'container': name, 'status': 'absent', 'confirmed': True}
    if len(ids) != 1 or not re.fullmatch(r'[0-9a-f]{64}', ids[0]):
        raise RuntimeError('Ambiguous container identity on ' + host)
    container = inspect(ids[0])
    if container is None:
        return {'host': host, 'container': name, 'status': 'absent', 'confirmed': True}
    if (container['labels'] or {}).get('qwen-exo-pipeline-run') != run_id:
        raise RuntimeError('Refusing to stop a container not owned by this run')
    immutable_id = container['id']
    stopped = subprocess.run(command(host, ['docker', 'stop', '--time', '15', immutable_id]),
                             capture_output=True, text=True, timeout=40)
    after = inspect(immutable_id)
    if after is None:
        status = 'absent'
    elif not after['state']['Running'] and not after['state']['Restarting']:
        status = 'stopped'
    else:
        raise RuntimeError('Owned container remained active after stop on ' + host)
    return {'host': host, 'container': name, 'container_id': immutable_id,
            'status': status, 'confirmed': True, 'stop_exit_code': stopped.returncode}


def run(args):
    if args.hosts[0] != socket.gethostname():
        raise ValueError('Run this controller on the first listed Spark hostname')
    if len(set(args.hosts)) != 4 or any(not re.fullmatch(r'[A-Za-z0-9._-]+', h) for h in args.hosts):
        raise ValueError('Exactly four distinct SSH host aliases are required')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}', args.run_id):
        raise ValueError('Invalid run ID')
    if not 1024 <= args.master_port <= 65535:
        raise ValueError('Invalid rendezvous port')
    forwarded = args.trainer_arguments
    if forwarded and forwarded[0] == '--':
        forwarded = forwarded[1:]
    if not forwarded or any(x == '--output' or x.startswith('--output=') for x in forwarded):
        raise ValueError('Pass trainer arguments after --; output is owned by the run ID')
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise ValueError('The isolated training environment must already exist')
    source = Path(args.source_directory).resolve() if getattr(args, 'source_directory', None) else None
    if source is not None and (not source.is_relative_to(root) or source == root
                               or not source.is_dir()):
        raise ValueError('Alternate source must be an existing directory below training root')
    entry = ('/workspace/scripts/qwen_exo/run_native_pipeline.py' if source is None else
             '/training/' + str(source.relative_to(root)) + '/scripts/qwen_exo/run_spark_source_entry.py')
    runs = root / 'runs'
    if not runs.exists():
        runs.mkdir(mode=0o700)
        sync_directory(root)
    directory = runs / args.run_id
    directory.mkdir(mode=0o700, exist_ok=False)
    sync_directory(runs)
    logs = directory / 'controller-logs'
    logs.mkdir(mode=0o700)
    sync_directory(directory)
    names = [f'qwen250k-{args.run_id}-r{rank}' for rank in range(4)]
    children, codes, cleanup = [], {}, []
    began = time.monotonic()
    interrupted = False
    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt('owned pipeline controller interrupted')
    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with ExitStack() as stack:
            for rank, host in enumerate(args.hosts):
                argv = ['env', 'TRAINING_CONTAINER_NAME=' + names[rank],
                    'TRAINING_RUN_ID=' + args.run_id, 'bash', str(root / 'run-pipeline.sh'),
                    '-m', 'torch.distributed.run', '--nnodes=4', '--nproc_per_node=1',
                    '--node_rank=' + str(rank), '--master_addr=' + args.master_addr,
                    '--master_port=' + str(args.master_port), '--max_restarts=0',
                    entry,
                    '--output', '/training/runs/' + args.run_id, *forwarded]
                stream = stack.enter_context((logs / (host + '.log')).open('xb'))
                process = subprocess.Popen(command(host, argv), stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                children.append(process)
            save_json(directory / 'launch.json', {'run_id': args.run_id, 'hosts': args.hosts,
                'container_names': names, 'controller_pid': os.getpid(),
                'child_pids': [p.pid for p in children], 'trainer_arguments': forwarded,
                'master_addr': args.master_addr, 'master_port': args.master_port,
                'source_directory': str(source) if source is not None else None})
            pending = {process.pid: rank for rank, process in enumerate(children)}
            while pending:
                pid, status = os.waitpid(-1, 0)
                if pid not in pending:
                    continue
                rank = pending.pop(pid)
                code = os.waitstatus_to_exitcode(status)
                children[rank].returncode = code
                codes[str(rank)] = code
                if code:
                    raise RuntimeError('Pipeline worker failed: ' + args.hosts[rank])
            if any(code != 0 for code in codes.values()) or len(codes) != 4:
                raise RuntimeError('One or more pipeline workers failed')
        results = []
        for rank, host in enumerate(args.hosts):
            path = directory / f'rank-{rank:02d}' / 'result.json'
            code = 'from pathlib import Path; print(Path(' + repr(str(path)) + ').read_text())'
            response = subprocess.run(command(host, ['python3', '-c', code]),
                                      capture_output=True, text=True, timeout=30)
            if response.returncode:
                raise RuntimeError('Missing worker result: ' + host)
            result = json.loads(response.stdout)
            if not result.get('passed') or not result.get('full_sequence_backward'):
                raise RuntimeError('Worker did not verify a complete backward: ' + host)
            results.append(result)
        result = {'passed': True, 'run_id': args.run_id, 'exit_codes': codes,
                  'seconds': time.monotonic() - began, 'ranks': results}
        save_json(directory / 'controller-result.json', result)
        print(json.dumps({'passed': True, 'run_id': args.run_id,
                          'seconds': result['seconds']}), flush=True)
        return 0
    except BaseException as exc:
        for rank, host in enumerate(args.hosts):
            try:
                cleanup.append(stop_owned(host, names[rank], args.run_id))
            except Exception as stop_error:
                cleanup.append({'host': host, 'error': str(stop_error)})
        for rank, process in enumerate(children):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            codes[str(rank)] = process.returncode
        result = {'passed': False, 'run_id': args.run_id, 'error_type': type(exc).__name__,
                  'error': str(exc), 'exit_codes': codes, 'cleanup': cleanup,
                  'interrupted': interrupted, 'seconds': time.monotonic() - began}
        save_json(directory / 'controller-result.json', result)
        print(json.dumps(result), flush=True)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(Path.home() / 'zz/training-env-250k'))
    parser.add_argument('--hosts', nargs=4, default=['spark-1', 'spark-2', 'spark-3', 'spark-4'])
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--master-addr', default='192.168.200.11')
    parser.add_argument('--master-port', type=int, default=29641)
    parser.add_argument('--source-directory', help='Explicit isolated source below root; never replaces root/source')
    parser.add_argument('trainer_arguments', nargs=argparse.REMAINDER)
    raise SystemExit(run(parser.parse_args()))


if __name__ == '__main__':
    main()
