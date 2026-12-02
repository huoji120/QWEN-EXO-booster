"""Terminal supervisor restarts reconcile real durable files without relaunching."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.skipif(sys.platform == 'win32', reason='Supervisor requires POSIX flock/fsync')
@pytest.mark.parametrize('status', ['failed', 'stopped'])
@pytest.mark.parametrize('corrupt_latest', [False, True])
def test_terminal_restart_reconciles_commits_without_launch(tmp_path, monkeypatch, status, corrupt_latest):
    path = Path(__file__).resolve().parents[3] / 'scripts/qwen_exo/run_spark_continuation.py'
    spec = importlib.util.spec_from_file_location('terminal_spark_supervisor', path)
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    root = tmp_path / 'training'
    directory = root / 'continuation'
    directory.mkdir(parents=True)
    hosts = ['spark-1', 'spark-2', 'spark-3', 'spark-4']
    monkeypatch.setattr(supervisor.socket, 'gethostname', lambda: hosts[0])
    catalog = {'ordered_target_identities': ['synthetic-target']}
    snapshot = directory / 'admitted-catalog.json'
    snapshot.write_text(json.dumps(catalog))
    bindings = {'data_catalog_sha256': supervisor.sha(snapshot)}
    monkeypatch.setattr(supervisor, 'verify_admission', lambda *_: (catalog, bindings))
    monkeypatch.setattr(supervisor, 'require_stopped',
                        lambda _: [{'host': host, 'status': 'absent'} for host in hosts])

    def local_metadata(_host, code, *arguments):
        result = subprocess.run([sys.executable, '-c', code, *map(str, arguments)],
                                check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    def forbid_launch(*_args, **_kwargs):
        raise AssertionError('Terminal restart must not start a watchdog or training controller')

    monkeypatch.setattr(supervisor, 'remote_json', local_metadata)
    monkeypatch.setattr(supervisor, 'subprocess', SimpleNamespace(Popen=forbid_launch))
    run = root / 'runs' / 'interrupted'
    committed = run / 'step-007309'
    committed.mkdir(parents=True)
    shards = []
    for rank in range(4):
        shard = committed / f'rank-{rank:05d}.pt'
        shard.write_bytes(f'opaque owner shard {rank} at step 7309'.encode())
        shards.append({'rank': rank, 'file': shard.name, 'bytes': shard.stat().st_size,
                       'sha256': supervisor.sha(shard)})
    source = {'adapter_sha256': 'a' * 64, 'state_sha256': 'b' * 64}
    manifest = {'schema': 'native-pipeline-lora-complete-v1', 'world_size': 4,
                'source': source, 'progress': {'next_sample_index': 1, 'optimizer_step': 7309},
                'training': {'prepared_sha256': 'c' * 64}, 'shards': shards}
    complete = committed / 'COMPLETE.json'
    complete.write_text(json.dumps(manifest))
    receipt = {'event': 'checkpoint_committed', 'optimizer_step': 7309,
               'directory': str(committed), 'complete_sha256': supervisor.sha(complete), 'shards': shards}
    for rank in range(4):
        events = run / f'rank-{rank:02d}' / 'events.jsonl'
        events.parent.mkdir()
        events.write_text(json.dumps(receipt) + '\n')
    if corrupt_latest:
        newer = run / 'step-007310'
        newer.mkdir()
        (newer / 'COMPLETE.json').write_text('{corrupt')
    state = {'bindings': bindings, 'controller': None, 'hosts': hosts, 'root': str(root),
             'status': status, 'optimizer_step': 7308, 'phase_cursor': 125, 'parent_checkpoint': None,
             'attempts': [{'run_id': 'interrupted', 'controller': {'pid': 123}, 'base_step': 7308,
                           'start_cursor': 125, 'selection': {'target_count': 63, 'data_sha256': 'c' * 64}}]}
    phase = directory / 'phase.json'
    phase.write_text(json.dumps(state))
    args = SimpleNamespace(root=str(root), output=str(directory), catalog=str(snapshot), hosts=hosts, **source)
    if corrupt_latest:
        with pytest.raises(json.JSONDecodeError):
            supervisor.run(args)
        saved = json.loads(phase.read_text())
        assert saved['optimizer_step'] == 7308 and saved['parent_checkpoint'] is None
    else:
        assert supervisor.run(args) == 1
        saved = json.loads(phase.read_text())
        assert saved['status'] == status
        assert saved['optimizer_step'] == 7309 and saved['phase_cursor'] == 126
        assert saved['parent_checkpoint']['complete_sha256'] == supervisor.sha(complete)
        assert saved['attempts'][-1]['reconciled'] is True
        assert saved['attempts'][-1]['consumed'] == 1
        assert saved['controller'] is None
