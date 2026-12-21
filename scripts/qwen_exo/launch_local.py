"""Serve Flash-Next IQ3_S locally, optionally with a separately bound native v7 LoRA.

Use the matching adapter engine with --lora, or stock Strata for a merged GGUF.
No downloads, SGLang, or remote configuration.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import uuid

# Direct script entry; keep --plan-only read-only, including in the Strata checkout.
sys.dont_write_bytecode = True
from local_iq3s_pack import GIB, ModelFiles, Pack, expert_profile, inspect_model
from local_lora import Adapter, DENSE_ELEMENTS, base_hashes

REPO = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--model-path', required=True, type=Path, help='Local IQ3_S GGUF (first shard)')
    ap.add_argument('--lora', type=Path, help='QEXOLR01 v7 adapter; requires its exact unmerged IQ3_S base')
    ap.add_argument('--hash-base', action='store_true', help='With --plan-only, hash all GGUFs for adapter publication')
    ap.add_argument('--strata-root', type=Path, default=os.getenv('STRATA_ROOT', str(REPO.parent / 'Strata')),
                    help='Local Strata source checkout; defaults to STRATA_ROOT or sibling Strata')
    ap.add_argument('--engine-path', type=Path, help='Local Strata flash_next executable; required to serve')
    ap.add_argument('--cache-dir', type=Path, help='Private pack cache on a local SSD, outside both repos')
    ap.add_argument('--expert-profile', type=Path, help='Optional full Basalt v1 or Strata STRP expert ranking')
    ap.add_argument('--low-resource', action='store_true',
                    help='Prefer SSD streaming, smaller prompt buffers and 8K default context')
    ap.add_argument('--context-length', type=int, help='Total context; never extended beyond the model')
    ap.add_argument('--ram-budget-gib', type=int, help='CUDA expert RAM cap; 0 streams cold experts from SSD')
    ap.add_argument('--kv-offload', choices=('auto', 'on', 'off'), default='auto',
                    help='CUDA: keep full INT8 KV in pinned host RAM and a bounded GPU window')
    ap.add_argument('--kv-resident', type=int, metavar='TOKENS',
                    help='Force host KV with this many GPU cells per layer (multiple of 4, minimum 4096)')
    ap.add_argument('--contiguous-experts', action='store_true',
                    help='Use extra SSD space to group each expert’s three projections into one read')
    ap.add_argument('--port', type=int, default=30000, help='Local API on 127.0.0.1 only')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true', help='Inspect headers and estimated budgets; no writes or GPU')
    mode.add_argument('--prepare-only', action='store_true', help='Build the local pack only; no GPU or server')
    return ap


def backend() -> str:
    # Do not query WMI on Windows. The process, not just the OS, must be x64.
    machine = (os.environ.get('PROCESSOR_ARCHITECTURE', '') if sys.platform == 'win32'
               else platform.machine()).lower()
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise ValueError('Large GGUF mappings require a 64-bit Python interpreter')
    if sys.platform == 'darwin' and machine == 'arm64':
        if int(platform.mac_ver()[0].split('.')[0]) < 15:
            raise ValueError('Metal requires macOS 15 or later')
        return 'metal'
    if sys.platform in ('win32', 'linux') and machine in ('amd64', 'x86_64'):
        return 'cuda'
    raise ValueError('Only x64 NVIDIA discrete GPU PCs and native Apple Silicon Macs are supported')


def cuda_device() -> tuple[str, int]:
    """Identify the first visible CUDA device without allocating model buffers."""
    driver = (ctypes.WinDLL('nvcuda.dll') if sys.platform == 'win32'
              else ctypes.CDLL('libcuda.so.1'))

    def checked(name, *args):
        code = getattr(driver, name)(*args)
        if code:
            raise RuntimeError(f'{name} returned CUDA error {code}; a discrete NVIDIA GPU is required')

    checked('cuInit', 0)
    gpu = ctypes.c_int()
    checked('cuDeviceGet', ctypes.byref(gpu), 0)

    def attr(key):
        value = ctypes.c_int()
        checked('cuDeviceGetAttribute', ctypes.byref(value), key, gpu)
        return value.value

    # CU_DEVICE_ATTRIBUTE_INTEGRATED and COMPUTE_CAPABILITY_{MAJOR,MINOR}.
    if attr(18) or (attr(75), attr(76)) < (7, 5):
        raise ValueError('Select a discrete NVIDIA GPU (SM75 or newer) with CUDA_VISIBLE_DEVICES')
    size = ctypes.c_size_t()
    checked('cuDeviceTotalMem_v2', ctypes.byref(size), gpu)
    raw = (ctypes.c_ubyte * 16)()
    checked('cuDeviceGetUuid', ctypes.byref(raw), gpu)
    return 'GPU-' + str(uuid.UUID(bytes=bytes(raw))), size.value


def default_cache() -> Path:
    if sys.platform == 'win32':
        parent = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local'))
    elif sys.platform == 'darwin':
        parent = Path.home() / 'Library/Caches'
    else:
        parent = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    return parent / 'QWEN-EXO' / 'local-iq3s'


def _available_ram(memory) -> int:
    """Cap physical RAM by the Windows commit limit or the current Linux cgroup."""
    available = memory.available
    if sys.platform == 'win32':
        # MEMORYSTATUSEX: two DWORDs followed by seven DWORDLONGs.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        ('total_phys', ctypes.c_uint64), ('avail_phys', ctypes.c_uint64),
                        ('total_commit', ctypes.c_uint64), ('avail_commit', ctypes.c_uint64),
                        ('total_virtual', ctypes.c_uint64), ('avail_virtual', ctypes.c_uint64),
                        ('extended', ctypes.c_uint64)]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        available = min(available, status.avail_commit)
    elif sys.platform == 'linux':
        root = Path('/sys/fs/cgroup')
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if not line.startswith('0::'):
                continue
            group = (root / line[3:].lstrip('/')).resolve()
            if not group.is_relative_to(root) or not group.is_dir():
                group = root
            while True:
                limit = group / 'memory.max'
                if limit.is_file():
                    cap = limit.read_text().strip()
                    if cap != 'max':
                        current = int((group / 'memory.current').read_text())
                        available = min(available, max(0, int(cap) - current))
                if group == root:
                    break
                group = group.parent
    return available


def _host_budget(memory) -> tuple[int, int]:
    # Do not reserve an eighth of the physical host on a small cgroup.
    reserve = max(6 * GIB, min(memory.total // 8, 12 * GIB))
    return reserve, _available_ram(memory) - reserve - 4 * GIB


def _kv_plan(opts, ctx: int, metal: bool, available: int, small_card: bool) -> dict:
    """One slot, 48 physical layers, no MTP or Loop. No host-side KV overcommit."""
    requested = opts.kv_resident
    force = opts.kv_offload == 'on' or requested is not None
    if metal:
        if force:
            raise ValueError('Apple Silicon uses unified memory, not a separate CUDA host KV pool')
        return {'mode': 'unified', 'window': 0, 'reserve_bytes': 0}
    if requested is not None and opts.kv_offload == 'off':
        raise ValueError('--kv-resident conflicts with --kv-offload off')
    if requested is not None and (requested < 4096 or requested % 4 or requested >= ctx):
        raise ValueError('--kv-resident must be a multiple of 4, >=4096 and below the total context')
    window = requested if requested is not None else (
        4096 if opts.low_resource else 8192 if small_card else 32768)
    if not force and (opts.kv_offload == 'off' or ctx <= window):
        return {'mode': 'device', 'window': 0, 'reserve_bytes': 0}
    if sys.platform == 'linux' and ('microsoft' in platform.release().lower() or Path('/dev/dxg').exists()):
        raise ValueError('Pinned Host KV is not supported under WSL; use native Windows or --kv-offload off')
    if ctx <= 4096:
        raise ValueError('Host KV needs more than 4096 context tokens to offload a page')
    if window >= ctx:
        window = max(4096, ctx // 8 * 4)
    # Strata kv_plan rounds to four cells. Both K and V store 2 x 256
    # INT8 values with one fp16 scale per 64. The pinned copy holds ALL
    # pages, not merely ctx-window. The indexer and GDN stay on device.
    cells = (ctx + 3) // 4 * 4
    per_layer = 2 * 2 * (256 + 2 * (256 // 64))
    raw = 12 * (cells * per_layer + 4 * 256)
    reserve = max(raw + (64 << 20), cells * 14 * 1024)
    if available < reserve:
        raise ValueError(f'Host KV requires {reserve / GIB:.2f} GiB after host headroom; '
                         f'only {available / GIB:.2f} GiB left. Free RAM or reduce --context-length')
    return {'mode': 'host', 'window': window, 'host_pool_bytes': raw,
            'reserve_bytes': reserve, 'gpu_kv_payload_bytes': window * 12 * per_layer}


def runtime_options(opts, model: ModelFiles, pack: Pack, memory, gpu_bytes: int | None,
                    adapter: Adapter | None = None):
    """Size cold storage separately from the GPU tier. Never skip routed experts."""
    tight = opts.low_resource
    small = memory.total < 48 * GIB or memory.available < 24 * GIB
    ctx = opts.context_length
    if ctx is None:
        ctx = min(model.context, 8192 if tight or small else 32768)
    if not 512 <= ctx <= model.context:
        raise ValueError(f'--context-length must be between 512 and {model.context}')
    args = ['--pack', str(pack.folder), '--native', str(pack.native), '--ple-gguf', str(pack.ple)]
    if model.repack:
        args.extend(['--native-dense-gguf', str(pack.native)])
    # IQ packs require a verify window even without a draft model. No external
    # drafter: its tokenizer or training base may not match the user's merge.
    args += ['--expert-profile', str(pack.folder / 'expert-profile.bin'),
             '--expert-cache', '64' if pack.metal else 'auto', '--spec', '2',
             '--max-context', str(ctx), '--ple-io', 'direct',
             '--ple-row-cache', '131072' if tight or small else '1048576',
             '--prompt-cache', '1' if tight or small else '2']
    reserve, host = _host_budget(memory)
    low_vram = gpu_bytes is not None and gpu_bytes <= 12 * GIB
    kv = _kv_plan(opts, ctx, pack.metal, max(0, host), low_vram)
    if adapter:
        host -= adapter.routed_bytes + 4 * DENSE_ELEMENTS
        if host < kv['reserve_bytes']:
            raise ValueError('Insufficient RAM for the adapter and KV after system headroom')
        args += ['--qexo-lora', str(adapter.path), '--suffix-draft', '0', '--lookup-chain', '0']
    if tight or small or kv['window'] or adapter:
        # Keep the active turn's prefix, not an additional pool of idle sessions.
        args += ['--conversation-cache-mib', '0']
    env = {'STRATA_ROUTE_TAIL_SKIP': '0'}
    if pack.metal:
        from strata_control import mac_fit
        if opts.ram_budget_gib is not None:
            raise ValueError('--ram-budget-gib is for discrete GPUs; Metal owns one shared working set')
        # The native arena uses the lesser of Metal's working set and available
        # unified memory. An explicit STRATA_METAL_ARENA_GB would bypass that cap.
        working = model.trunk_bytes + 12 * GIB
        if adapter:
            working += adapter.routed_bytes + 4 * DENSE_ELEMENTS
            env.update(STRATA_METAL_F16='0', STRATA_KQP_METAL='0')
        stream = (tight or small or working > memory.available
                  or working > mac_fit.gpu_budget_gb(memory.total / GIB) * 1e9)
        args += ['--prefill', 'auto', '--mmap-experts']
        if stream:
            if not adapter:
                args += ['--suffix-draft', '0']
            env['STRATA_METAL_STREAM'] = '1'
        env['STRATA_METAL_CONTIG'] = '1' if pack.contiguous else '0'
        if tight:
            env['STRATA_METAL_PROMPT_CHUNK'] = '512'
        mac_fit.pre26_metal_env(env, platform.mac_ver()[0])
        mode = 'metal-ssd' if stream else 'metal-auto'
    else:
        # Reserve host room for other programs, the native runtime and the
        # pinned KV history. The engine independently caps against free VRAM.
        host -= kv['reserve_bytes']
        args += ['--kv', 'int8', '--kv-resident', str(kv['window']),
                 '--ram-keep-gib', str(reserve // GIB)]
        # The adapter uses the verifier for both prompt and decode. Reserve
        # only the small minimum prompt workspace required by the IQ runtime.
        chunk = 'auto:1024' if tight else 'auto:4096' if low_vram or small else 'auto'
        args += ['--prefill', '256' if adapter else chunk]
        if adapter:
            env.update(STRATA_EXPERT_NIBBLE='0', STRATA_DEC_BATCH='1', STRATA_KQP_CUDA='0')
        budget = opts.ram_budget_gib
        if budget is not None and budget < 0:
            raise ValueError('--ram-budget-gib must be nonnegative')
        if budget is None and not tight and host >= model.expert_bytes + 2 * GIB:
            mode = 'cuda-resident'
            # Elastic KV is incompatible with both streaming KV and an expert
            # complement limited by --resident-budget-gib.
            if not kv['window'] and ctx > 16384:
                args.append('--kv-grow')
        else:
            # Keep spare pages for I/O and prompt staging. An explicit budget
            # is a ceiling, not a request to pin unavailable RAM.
            cap = max(0, host // GIB - 1)
            limit = min(cap, math.ceil(model.expert_bytes / GIB))
            if budget is not None:
                limit = min(limit, budget)
            if limit:
                args += ['--resident-budget-gib', str(limit)]
                mode = 'cuda-tiered'
            else:
                args.append('--ssd-experts')
                mode = 'cuda-ssd'
        # Native adaptive swaps continue during a request. Save only ranking
        # data, scoped to this exact merge, to warm the next process's cache.
        if mode != 'cuda-ssd' and opts.expert_profile is None:
            ranking = pack.folder / (f'learned-{adapter.digest}.bin' if adapter else 'learned.bin')
            if ranking.is_symlink():
                raise ValueError('Refusing a symlinked learned expert profile')
            if ranking.is_file():
                expert_profile(ranking)
                args[args.index('--expert-profile') + 1] = str(ranking)
            args += ['--expert-profile-save', str(ranking)]
        if sys.platform == 'win32':
            env['STRATA_VRAM_FREE'] = 'device'
        if tight or small:
            args += ['--vram-reserve-mib', '768']
    if adapter:
        args += ['--short-read', str(ctx)]
    return args, env, mode, kv


def engine_env() -> dict[str, str]:
    # Don't inherit a different Strata installation's tuning or test toggles.
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_') or k == 'STRATA_API_KEY'}
    env.update(STRATA_NO_PRESET='1', STRATA_OFFLINE='1', HF_HUB_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    return env


def cmake_backend(folder: Path) -> str | None:
    # Direct single-config and Visual Studio builds may not have BUILD.json.
    if folder.name.lower() in ('release', 'relwithdebinfo', 'debug', 'minsizerel'):
        folder = folder.parent
    cache = folder / 'CMakeCache.txt'
    if not cache.is_file():
        return None
    fields = {}
    for line in cache.read_text(encoding='utf-8', errors='replace').splitlines():
        if '=' in line and not line.startswith(('#', '//')):
            key, value = line.split('=', 1)
            fields[key.split(':', 1)[0]] = value
    if fields.get('CMAKE_PROJECT_NAME') == 'strata_metal':
        return 'metal'
    enabled = {k for k, v in fields.items() if v.upper() in ('TRUE', '1', 'YES', 'ON')}
    if (fields.get('CMAKE_PROJECT_NAME') == 'strata' and 'STRATA_ENABLE_CUDA' in enabled
            and not enabled.intersection({'STRATA_ENABLE_HIP', 'STRATA_HIP_GFX906', 'STRATA_ENABLE_SYCL'})):
        return 'cuda'
    return None


def check_engine(exe: Path, kind: str, model: ModelFiles, env: dict[str, str], *, lora=False) -> list[str]:
    from strata_control import engine_component, local_engine
    if not exe.is_file() or exe.name.lower() != ('strata.exe' if sys.platform == 'win32' else 'strata'):
        raise ValueError('--engine-path must name the native Strata executable, not a setup/CLI wrapper')
    component = exe.parent / engine_component.MANIFEST
    build = exe.parent / 'BUILD.json'
    if component.is_file():
        from strata_control.targets import host_platform
        info = engine_component.read_manifest(exe.parent)
        if info.platform != host_platform() or info.backend != kind or not info.exe.samefile(exe):
            raise ValueError(f'Expected the {kind} Strata engine component')
    else:
        declared = local_engine.backend_of(json.loads(build.read_text(encoding='utf-8-sig'))) if build.is_file() else None
        if (declared or cmake_backend(exe.parent)) != kind:
            raise ValueError(f'Expected a {kind} engine with engine-component.json, BUILD.json or its CMake build directory')
    libs = engine_component.package_lib_dirs(exe.parent)
    key = {'win32': 'PATH', 'linux': 'LD_LIBRARY_PATH', 'darwin': 'DYLD_LIBRARY_PATH'}[sys.platform]
    env[key] = os.pathsep.join([*libs, *([env[key]] if env.get(key) else [])])

    def query(*flags):
        result = subprocess.run([str(exe), *flags], cwd=exe.parent, env=env, capture_output=True,
                                timeout=30, text=True, errors='replace')
        if result.returncode:
            raise ValueError(f'Strata rejected {flags}: {result.stderr.strip() or result.stdout.strip()}')
        return result.stdout.strip()

    if lora and query('--qexo-lora-version') != 'QEXOLR01':
        raise ValueError('The selected engine cannot load standalone QEXOLR01 adapters')
    if query('--geometry') != 'flash_next':
        raise ValueError('Expected a Strata engine built for flash_next')
    for gu, down in model.formats:
        if query('--expert-support', f'{gu},{down},2560,640') != 'supported':
            raise ValueError(f'Engine lacks expert kernels for {gu}/{down}')
    return libs


def main() -> int:
    opts = parser().parse_args()
    kind = backend()
    if not 1 <= opts.port <= 65535:
        raise ValueError('Port must be in 1..65535')
    if opts.hash_base and not opts.plan_only:
        raise ValueError('--hash-base requires --plan-only')
    serving = not (opts.prepare_only or opts.plan_only)
    if serving and not opts.engine_path:
        raise ValueError('Serving needs --engine-path; use --plan-only to inspect a model')
    root = opts.strata_root.expanduser().resolve(strict=True)
    terminal = root / 'terminal'
    server = terminal / 'serve/server.py'
    for path in (server, terminal / 'tools/iq_pack.py', terminal / 'strata_control/mac_fit.py'):
        if not path.is_file():
            raise ValueError(f'Missing Strata source file: {path}')
    cache = (opts.cache_dir or default_cache()).expanduser().resolve()
    if cache.is_relative_to(REPO) or cache.is_relative_to(root):
        raise ValueError('Keep the pack cache outside the source checkouts')
    sys.path[:0] = [str(terminal), str(terminal / 'tools')]
    import psutil
    use_adapter = opts.lora is not None or opts.hash_base
    model = inspect_model(opts.model_path, terminal, kind == 'metal', adapter=use_adapter)
    if use_adapter and any(gu not in (18, 21, 22, 23) or down not in (8, 20, 42)
                           for gu, down in model.formats):
        raise ValueError('Unsupported gate/up or down encoding for independent native LoRA')
    adapter = Adapter.inspect(opts.lora, model, headers_only=opts.plan_only) if opts.lora else None
    if opts.hash_base:
        print(json.dumps({'base_sha256': [x.hex() for x in base_hashes(model)]}), flush=True)
    seed = opts.expert_profile or (terminal / 'data/expert-profile.bin')
    pack = Pack.plan(model, root, cache, seed.expanduser(), kind == 'metal', opts.contiguous_experts)
    env = engine_env()
    vram = None
    if serving:
        if not pack.metal:
            env['CUDA_VISIBLE_DEVICES'], vram = cuda_device()
        exe = opts.engine_path.expanduser().resolve(strict=True)
        libs = check_engine(exe, kind, model, env, lora=adapter is not None)
    args, tuning, mode, kv = runtime_options(opts, model, pack, psutil.virtual_memory(), vram, adapter)
    if pack.metal and pack.contiguous and mode == 'metal-auto':
        raise ValueError('Metal expects the model to fit; omit --contiguous-experts or request --low-resource streaming')
    print(json.dumps({'model': str(model.shards[0]), 'quant': 'IQ3_S', 'backend': kind,
                      'mode': mode, 'pack': str(pack.folder), 'shards': len(model.shards),
                      'expert_bytes': model.expert_bytes, 'cache_payload_estimate': pack.extra_bytes,
                      'adapter': None if not adapter else {
                          'id': adapter.digest, 'source_sha256': adapter.source,
                          'verification': 'header only' if opts.plan_only else 'adapter and all base shards',
                          'dense_bytes': 4 * DENSE_ELEMENTS, 'routed_bytes': adapter.routed_bytes,
                          'routed_dtype': 'bf16' if adapter.width == 2 else 'fp32',
                          'prompt': 'verifier windows'},
                      'kv_plan': kv, 'args': args, 'engine_env': tuning}, indent=2), flush=True)
    if opts.plan_only:
        return 0
    pack.prepare(model, root, env)
    if adapter:
        adapter.check_files(model)
    if opts.prepare_only:
        return 0
    # Packing can take minutes. Replan against current RAM before starting,
    # keeping the chosen context and the adapter's host reservation.
    opts.context_length = int(args[args.index('--max-context') + 1])
    args, tuning, mode, kv = runtime_options(opts, model, pack, psutil.virtual_memory(), vram, adapter)
    if pack.metal and pack.contiguous and mode == 'metal-auto':
        raise ValueError('Metal resident mode no longer needs a contiguous cache; use --low-resource')
    if kv['window']:
        print(f"Host KV: reserving {kv['reserve_bytes'] / GIB:.2f} GiB, "
              f"{kv['window']} GPU cells/layer. Check /metrics → engine.kv_resident after startup.",
              file=sys.stderr, flush=True)
    config = {'exe': str(exe), 'args': args, 'backend': kind, 'env': tuning,
              'arch': 'qwen4exp', 'cwd': str(root / 'engine' if pack.metal else terminal),
              'tokenizer': str(pack.folder / 'tokenizer'), 'model_name': 'duckgpt',
              'drafting': 'off', 'mtp': False, 'parallel': 1, 'open_browser': False,
              'lib_dirs': libs, 'engine_ready_s': 1800, 'host': '127.0.0.1', 'port': opts.port}
    if not pack.metal:
        # Strata's fit_start preserves an explicit user window, including zero.
        config['user_args'] = ['--kv-resident', str(kv['window'])]
    with tempfile.TemporaryDirectory(prefix='qwen-exo-iq3s-') as tmp:
        profile = Path(tmp) / 'local.json'
        config['log'] = str(Path(tmp) / 'engine.log')
        profile.write_text(json.dumps(config, indent=2), encoding='utf-8')
        return subprocess.call([sys.executable, str(server), '--engine', 'strata', '--config',
                                str(profile), '--host', '127.0.0.1', '--port', str(opts.port),
                                '--offline', '--max-queue', '1'], cwd=terminal, env=env)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        raise SystemExit(f'Flash-Next IQ3_S: {error}') from error
