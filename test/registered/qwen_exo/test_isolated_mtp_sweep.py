"""CPU-only safety/measurement contracts; never start an inference process."""
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qwen_exo_booster.fingerprint import _QWEN_EXO_LAYOUTS
from qwen_exo_booster.sm121_dense_profile import SM121_DENSE_PROFILE_KEY, SM121_DENSE_PROFILE_MARKER
from scripts.qwen_exo import run_isolated_mtp_sweep as sweep
from scripts.qwen_exo.prepare_draft_vocab_map import prepare as prepare_map


@pytest.fixture
def prepared_inputs(tmp_path, monkeypatch):
    source = tmp_path / 'isolated-source'
    (source / 'python').mkdir(parents=True)
    (source / 'python' / 'candidate.py').write_text('unchanged = True\n')
    monkeypatch.setattr(sweep, 'ROOT', source)
    profile = tmp_path / 'profile'
    profile.mkdir()
    adapter = profile / 'adapter.safetensors'
    adapter.write_bytes(b'identity fixture, not executable model weights')
    text = copy.deepcopy(_QWEN_EXO_LAYOUTS['Qwen4ExpForConditionalGeneration'][0]['text_structure'])
    text.update(model_type='qwen4_exp_text', tie_word_embeddings=False,
                layer_types=['full_attention' if (i + 1) % 4 == 0 else 'linear_attention' for i in range(48)],
                rope_parameters={'partial_rotary_factor': 0.25, 'rope_theta': 10000000},
                mtp={'hybrid': True, 'num_hidden_layers': 1, 'layer_types': ['full_attention'], 'rope_theta': 10000000})
    config = {'architectures': ['Qwen4ExpForConditionalGeneration'], 'model_type': 'qwen4_exp',
              'text_config': text, SM121_DENSE_PROFILE_KEY: dict(SM121_DENSE_PROFILE_MARKER),
              'quantization_config': {'quant_method': 'modelopt', 'quant_algo': 'MIXED_PRECISION'},
              'qwen_exo_native_mid_lora': {'adapter_path': str(adapter.resolve()), 'adapter_sha256': sweep.digest(adapter)}}
    (profile / 'config.json').write_text(json.dumps(config))
    (profile / 'tokenizer.json').write_text(json.dumps({'added_tokens': [{'id': 7, 'special': True}]}))
    (profile / 'model.safetensors.index.json').write_text('{}')
    prompt = tmp_path / 'prompt.txt'
    prompt.write_text('matched raw model prompt')
    ids = tmp_path / 'supplied-ids.json'
    ids.write_text('[19, 83, 901]')
    mapping = prepare_map(SimpleNamespace(model_path=profile, tokenizer_path=None,
        rebind_map=None, token_ids_json=ids, output=tmp_path / 'map.json', overwrite=False,
        source_url='https://example.org/corpus-frequency-ranking', source_revision='fixture-v1'))
    map_path = tmp_path / 'map.json'
    map_path.write_text(json.dumps(mapping))
    args = sweep.parser().parse_args([
        '--profile', str(profile), '--output', str(tmp_path / 'sweep'),
        '--prompt-file', str(prompt), '--port', '31997', '--gpu-uuid', 'GPU-isolated-fixture',
        '--draft-vocab-map', str(map_path), '--selected-draft-int8',
        '--native-routed-input-reuse', '--ple-raw-cache-mib', '8', '--sm121-breakable-prefill'])
    return args, config, map_path


def test_preparation_never_starts_gpu_and_keeps_real_controls(prepared_inputs):
    args, _, _ = prepared_inputs
    with patch.object(sweep.subprocess, 'run', side_effect=AssertionError('No GPU access')), \
            patch.object(sweep.subprocess, 'Popen', side_effect=AssertionError('No process launch')):
        plan, prompt = sweep.prepare(args)
    assert prompt == 'matched raw model prompt'
    assert len(plan['runs']) == 6
    assert not args.output.exists()
    for run in plan['runs']:
        assert run['verify_width'] == run['steps'] + 1
        command = run['command']
        assert ('--sm121-draft-int8' in command) == (run['map'] is not None)
        assert '--native-routed-input-reuse' in command
        assert '--sm121-breakable-prefill' in command
        assert command[command.index('--ple-raw-cache-mib') + 1] == '8'
    assert {r['map']['selected_tokens'] for r in plan['runs'] if r['map']} == {4}


@pytest.mark.parametrize('port', [80, 30080, 30081, 65536])
def test_live_or_invalid_port_rejected(prepared_inputs, port):
    args, _, _ = prepared_inputs
    args.port = port
    with pytest.raises(ValueError, match='port'):
        sweep.prepare(args)


def test_runtime_overlap_and_existing_directory_rejected(prepared_inputs, tmp_path):
    args, _, _ = prepared_inputs
    for output in (args.profile / 'runtime', sweep.ROOT / 'runtime', tmp_path,
                   sweep.LIVE_DEPLOYMENT / 'runtime', sweep.LIVE_ROOT / 'source' / 'sweep'):
        args.output = output
        with pytest.raises(ValueError):
            sweep.prepare(args)
    args.output = tmp_path / 'new-private'
    args.protected_path = [args.output.parent]
    with pytest.raises(ValueError, match='protected'):
        sweep.prepare(args)


def test_execution_requires_independent_authorization(prepared_inputs):
    args, _, _ = prepared_inputs
    args.execute = True
    with pytest.raises(ValueError, match='authorize-isolated-execution'):
        sweep.prepare(args)


def test_adapter_or_map_identity_change_rejected(prepared_inputs):
    args, config, map_path = prepared_inputs
    plan, _ = sweep.prepare(args)
    mapping = json.loads(map_path.read_text())
    mapping['model_config_sha256'] = '0' * 64
    map_path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match='identity'):
        sweep.prepare(args)
    with pytest.raises(ValueError, match='changed'):
        sweep.unchanged_inputs(plan, plan['runs'][3])
    Path(config['qwen_exo_native_mid_lora']['adapter_path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='adapter identity'):
        sweep.prepare(args)


def test_unproven_small_map_not_silently_admitted(prepared_inputs):
    args, _, map_path = prepared_inputs
    mapping = json.loads(map_path.read_text())
    mapping['provenance'] = {'source_sha256': 'a' * 64}
    map_path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match='provenance'):
        sweep.prepare(args)


def test_busy_gpu_never_killed():
    with patch.object(sweep.subprocess, 'run', side_effect=[
            SimpleNamespace(stdout='GPU-dedicated\n'), SimpleNamespace(stdout='12345\n')]), \
            patch.object(sweep.os, 'killpg', side_effect=AssertionError('Cannot kill another process')):
        with pytest.raises(ValueError, match='occupied'):
            sweep.idle_gpu('GPU-dedicated')


def test_stream_receipt_uses_real_counts_and_iteration_fields(tmp_path):
    meta = {'completion_tokens': 8, 'spec_verify_ct': 3, 'spec_accept_length': 8 / 3,
            'spec_num_correct_drafts': 5, 'finish_reason': {'type': 'length'}}
    events = [{'text': 'a', 'meta_info': {'completion_tokens': 2}},
              {'text': 'abcdef', 'meta_info': meta}]
    stream = b''.join(('data: ' + json.dumps(event) + '\n\n').encode() for event in events)
    stream += b'data: [DONE]\n\n'
    with patch.object(sweep, 'http', return_value=io.BytesIO(stream)), \
            patch.object(sweep.time, 'perf_counter', side_effect=[0, 1, 1.1, 4, 4.1, 5, 6]):
        result = sweep.measure(None, 31997, 'private', 'prompt',
                               SimpleNamespace(max_new_tokens=8, request_timeout=10), tmp_path / 'stream.jsonl')
    assert result['iterations'] == 3
    assert result['accepted_length'] == 8 / 3
    assert result['output_tokens'] == 8
    assert result['first_event_tokens'] == 2
    assert result['ttft_s'] == 1
    assert result['end_to_end_tps'] == 8 / 6
    assert result['post_first_event_tps'] == 6 / 5
    recorded = (tmp_path / 'stream.jsonl').read_text()
    assert 'abcdef' not in recorded
    assert '"text"' not in recorded
    assert '"terminal": true' in recorded


def test_missing_terminal_not_reported_as_success(tmp_path):
    stream = b'data: {"text":"a","meta_info":{"completion_tokens":1}}\n\n'
    with patch.object(sweep, 'http', return_value=io.BytesIO(stream)):
        with pytest.raises(ValueError, match='terminal'):
            sweep.measure(None, 31997, 'private', 'prompt',
                          SimpleNamespace(max_new_tokens=8, request_timeout=10), tmp_path / 'partial.jsonl')


def test_foreign_gpu_process_invalidates_isolation():
    with patch.object(sweep.subprocess, 'run', return_value=SimpleNamespace(stdout='101\n202\n')), \
            patch.object(sweep.os, 'getpgid', side_effect=[99, 88], create=True):
        with pytest.raises(ValueError, match='ownership changed'):
            sweep.owned_gpu_processes('GPU-dedicated', 99)


def test_direct_execution_cannot_bypass_authorization():
    with pytest.raises(ValueError, match='authorize-isolated-execution'):
        sweep.execute(SimpleNamespace(execute=True, authorize_isolated_execution=False), {}, '')


def test_private_compiler_caches_never_reuse_live_directories(tmp_path, monkeypatch):
    variables = ('TRITON_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE',
                 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH',
                 'TORCHINDUCTOR_CACHE_DIR', 'XDG_CACHE_HOME')
    for variable in variables:
        monkeypatch.setenv(variable, '/live/cache/do-not-touch')
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    first_environment = sweep.private_caches(first)
    second_environment = sweep.private_caches(second)
    assert set(first_environment) == set(variables)
    for variable in variables:
        path = Path(first_environment[variable])
        assert path.is_dir()
        assert list(path.iterdir()) == []
        assert first in path.parents
        assert first_environment[variable] != second_environment[variable]
        assert sweep.os.environ[variable] == '/live/cache/do-not-touch'
    with pytest.raises(FileExistsError):
        sweep.private_caches(first)
