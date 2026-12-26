"""Serve Flash-Next IQ3_S locally, optionally with a separately bound native v7 LoRA.

Use --lora for a separate QXL, omit it for an already merged base.
The native engine, pack tools and HTTP server are built into this checkout.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import uuid

# Keep --plan-only read-only, including in the local runtime.
sys.dont_write_bytecode = True
from local_iq3s_pack import GIB, ModelFiles, Pack, expert_profile, inspect_model
from local_lora import Adapter, DENSE_ELEMENTS, base_hashes
from local_draft import METAL_GGUF, draft_args
from local_ple import NativePle

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / 'local'
ENGINE = LOCAL / 'build/bin' / ('qwen-exo-local.exe' if sys.platform == 'win32' else 'qwen-exo-local')


def _ram_budget(value: str) -> int | str:
    if value == 'auto':
        return value
    try:
        budget = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('expected auto or a nonnegative integer') from None
    if budget < 0:
        raise argparse.ArgumentTypeError('expected auto or a nonnegative integer')
    return budget


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--model-path', required=True, type=Path, help='Local IQ3_S GGUF (first shard)')
    ap.add_argument('--model-name', help='Public model ID and persona name (internal API default: duckgpt)')
    ap.add_argument('--lora', type=Path, help='QEXOLR01 v7 adapter; requires its exact unmerged IQ3_S base')
    ap.add_argument('--ple-dir', type=Path,
                    help='Optional native FP8 row-scale PLE directory containing a manifest and table/; default: GGUF')
    ap.add_argument('--drafting', choices=('off', 'mtp', 'dflash2'), default='off',
                    help='Use MTP on Metal/CUDA or DFlash2 on CUDA. With --prepare-only, fetch and verify its weights')
    ap.add_argument('--lora-cache-mib', type=int, help='CUDA memory for the hottest routed adapter rows (0: mapped only)')
    ap.add_argument('--pool-workers', type=int, help='CUDA CPU expert workers (omit for engine default)')
    ap.add_argument('--pcie-frac', type=float, help='GPU share of expert misses, 0..1 (omit for adaptive)')
    ap.add_argument('--prefill', choices=('auto:8192', 'auto:16384'),
                    help='CUDA automatic prefill ceiling. The engine can select a smaller chunk to fit VRAM.')
    ap.add_argument('--hash-base', action='store_true', help='With --plan-only, hash all GGUFs for adapter publication')
    ap.add_argument('--cache-dir', type=Path, help='Private pack cache on a local SSD outside the repository')
    ap.add_argument('--expert-profile', type=Path, help='Optional full Basalt v1 or Strata STRP expert ranking')
    ap.add_argument('--low-resource', action='store_true',
                    help='Prefer SSD streaming, smaller prompt buffers, 8K default context and 16 MiB MTP download chunks')
    ap.add_argument('--context-length', type=int, help='Total context; never extended beyond the model')
    ap.add_argument('--ram-budget-gib', type=_ram_budget, metavar='auto|N',
                    help='CUDA expert RAM: auto sizes the cache from available RAM (default), '
                         '0 streams cold experts from SSD, N caps the cache in GiB')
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


def _linux_cgroup_ram() -> tuple[int | None, int | None]:
    """Read Linux cgroup v1/v2 memory limits with clean file cache credited."""
    terminal = str(LOCAL / 'terminal')
    if terminal not in sys.path:
        sys.path.insert(0, terminal)
    from strata_control import cgroup_memory
    return cgroup_memory.ram_bytes()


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
        _, cg_avail = _linux_cgroup_ram()
        if cg_avail is not None:
            available = min(available, cg_avail)
    return available


def _host_budget(memory) -> tuple[int, int]:
    # Do not reserve an eighth of the physical host on a small cgroup.
    total = memory.total
    if sys.platform == 'linux':
        cg_total, _ = _linux_cgroup_ram()
        if cg_total is not None:
            total = min(total, cg_total)
    reserve = max(6 * GIB, min(total // 8, 12 * GIB))
    return reserve, _available_ram(memory) - reserve - 4 * GIB


def _default_lora_cache_mib(gpu_bytes: int | None, model: ModelFiles, kv: dict, adapter: Adapter,
                            *, tight: bool, small: bool, low_vram: bool) -> int:
    """Size hot QXL LoRA VRAM cache; expand when high-VRAM GPUs hold all experts with headroom."""
    if tight or small or low_vram:
        return 0
    if gpu_bytes is None:
        return 256
    base_vram = model.expert_bytes + model.dense_bytes + kv.get('gpu_kv_payload_bytes', 0) + 8 * GIB
    spare_mib = (gpu_bytes - base_vram) >> 20
    if spare_mib <= 256:
        return 256
    adapter_mib = math.ceil(adapter.routed_bytes / (1 << 20))
    return min(4800, adapter_mib, spare_mib)


def _kv_plan(opts, ctx: int, metal: bool, available: int, small_card: bool) -> dict:
    """One target slot, 48 physical layers. No host-side KV overcommit."""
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
    # The Metal backend selects a window after choosing resident or SSD mode.
    args += ['--expert-profile', str(pack.folder / 'expert-profile.bin'),
             '--expert-cache', '64' if pack.metal else 'auto',
             '--max-context', str(ctx), '--ple-io', 'mmap' if opts.ple_dir else 'direct',
             '--ple-row-cache', '131072' if tight or small else '1048576',
             '--prompt-cache', '1' if tight or small else '2']
    if opts.ple_dir:
        args += ['--ple-rowscale', str(opts.ple_dir / 'table')]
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
        # mac_fit includes the draft weights and a normal 32K KV cache in
        # its 12 GiB headroom. Charge long-context growth separately: each
        # QSA layer keeps int8 K/V, two sets of float scales and pooled keys.
        mtp = opts.drafting == 'mtp'
        adapter_bytes = adapter.routed_bytes + 4 * DENSE_ELEMENTS if adapter else 0
        layers = 12 + int(mtp)
        def kv_bytes(tokens: int) -> int:
            cells = max(4096, (tokens + 64) // 4 * 4 + 64)
            return layers * (cells * (2 * 2 * 256 + 2 * 2 * 2 * 4) + (cells // 4 + 2) * 128 * 4)

        kv_extra = max(0, kv_bytes(ctx) - kv_bytes(mac_fit.TESTED_CONTEXT))
        working = model.trunk_bytes + round(mac_fit.OVERHEAD_GB * 1e9) + adapter_bytes + kv_extra
        budget = min(memory.available, int(mac_fit.gpu_budget_gb(memory.total / GIB) * 1e9))
        kv.update(kv_and_index_bytes=kv_bytes(ctx), long_context_extra_bytes=kv_extra,
                  trunk_bytes=model.trunk_bytes, adapter_bytes=adapter_bytes,
                  estimated_resident_bytes=working, resident_budget_bytes=budget)
        stream = tight or small or working > budget
        if adapter:
            env.update(STRATA_METAL_F16='0', STRATA_KQP_METAL='0')
        if mtp:
            rt = Path(opts.draft_args[opts.draft_args.index('--mtp') + 1])
            env.update(STRATA_METAL_MTP_GGUF=str(rt / METAL_GGUF),
                       STRATA_METAL_DRAFT_VOCAB=str(rt / 'draft_vocab.bin'))
        args += ['--prefill', 'auto', '--mmap-experts', *mac_fit.spec_args('IQ3_S', stream, mtp)]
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
        args += ['--spec', {'off': '2', 'mtp': '4', 'dflash2': '6'}[opts.drafting]]
        host -= kv['reserve_bytes']
        args += ['--kv', 'int8', '--kv-resident', str(kv['window']),
                 '--ram-keep-gib', str(reserve // GIB)]
        # QXL uses the staged grouped path below the stream-all threshold. Size
        # against the available cache loan, including the Host KV workspace.
        chunk = 'auto:1024' if tight else 'auto:4096' if low_vram or small else 'auto'
        if adapter:
            # auto:N has a minimum ceiling of 8192, even for N=1024.
            chunk = '1024' if tight else 'auto:8192'
        args += ['--prefill', opts.prefill or chunk]
        if adapter:
            env.update(STRATA_EXPERT_NIBBLE='0', STRATA_DEC_BATCH='1', STRATA_KQP_CUDA='0',
                       STRATA_EXPERT_I8='1')
        budget = None if opts.ram_budget_gib == 'auto' else opts.ram_budget_gib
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
        # Metal still applies the routed adapter in the verifier only.
        args += ['--short-read', str(ctx) if pack.metal else '64']
    if not pack.metal:
        if opts.pool_workers is not None:
            args += ['--pool-workers', str(opts.pool_workers)]
        if opts.pcie_frac is not None:
            args += ['--pcie-frac', str(opts.pcie_frac)]
        if adapter:
            default = _default_lora_cache_mib(gpu_bytes, model, kv, adapter,
                                              tight=tight, small=small, low_vram=low_vram)
            env['STRATA_QXL_CACHE_MIB'] = str(default if opts.lora_cache_mib is None else opts.lora_cache_mib)
    args += opts.draft_args
    return args, env, mode, kv


def engine_env() -> dict[str, str]:
    # Don't inherit a different Strata installation's tuning or test toggles.
    env = {k: v for k, v in os.environ.items() if not k.startswith('STRATA_') or k == 'STRATA_API_KEY'}
    env.update(STRATA_NO_PRESET='1', STRATA_OFFLINE='1', HF_HUB_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    return env


def check_engine(exe: Path, kind: str, model: ModelFiles, env: dict[str, str], *, lora=False) -> list[str]:
    build = exe.parent / 'BUILD.json'
    if not exe.is_file() or not build.is_file():
        option = ' --prebuilt' if sys.platform == 'win32' else ''
        raise ValueError(f'Install the local engine with python scripts/qwen_exo/build_local.py{option} first')
    info = json.loads(build.read_text(encoding='utf-8'))
    if info.get('backend') != kind or info.get('architecture') != 'flash_next':
        raise ValueError(f'Rebuild the local runtime for {kind} Flash-Next')
    libs = [str(exe.parent)]
    if sys.platform == 'win32':
        if info.get('cuda_compiler'):
            # Prefer the build toolkit over other CUDA versions on PATH.
            libs.append(str(Path(info['cuda_compiler']).parent))
        elif info.get('prebuilt') == 'windows-x64-cu128':
            from importlib.metadata import PackageNotFoundError, distribution

            for package, folder, dlls in (
                ('nvidia-cuda-runtime-cu12', 'cuda_runtime', ('cudart64_12.dll',)),
                ('nvidia-cublas-cu12', 'cublas', ('cublas64_12.dll', 'cublasLt64_12.dll')),
            ):
                try:
                    dist = distribution(package)
                except PackageNotFoundError:
                    raise ValueError(f'Install {package} from local/terminal/requirements-win-cuda.txt') from None
                directory = Path(dist.locate_file(f'nvidia/{folder}/bin'))
                if not dist.version.startswith('12.8.') or not all((directory / lib).is_file() for lib in dlls):
                    raise ValueError(f'Expected the Windows CUDA 12.8 runtime from {package} in {directory}')
                libs.append(str(directory))
        else:
            raise ValueError(f'Unrecognized Windows runtime metadata: {build}')
    elif sys.platform == 'linux' and info.get('cuda_compiler'):
        cuda_lib = Path(info['cuda_compiler']).parents[1] / 'lib64'
        if cuda_lib.is_dir():
            libs.append(str(cuda_lib))
    key = {'win32': 'PATH', 'linux': 'LD_LIBRARY_PATH', 'darwin': 'DYLD_LIBRARY_PATH'}[sys.platform]
    env[key] = os.pathsep.join([*libs, *([env[key]] if env.get(key) else [])])

    def query(*flags):
        result = subprocess.run([str(exe), *flags], cwd=exe.parent, env=env, capture_output=True,
                                timeout=30, text=True, errors='replace')
        if result.returncode:
            raise ValueError(f'Local engine rejected {flags} (exit {result.returncode}): {result.stderr.strip() or result.stdout.strip()}')
        return result.stdout.strip()

    if lora and query('--qexo-lora-version') != 'QEXOLR01':
        raise ValueError('The selected engine cannot load standalone QEXOLR01 adapters')
    if query('--geometry') != 'flash_next':
        raise ValueError('Expected a local engine built for flash_next')
    for gu, down in model.formats:
        if query('--expert-support', f'{gu},{down},2560,640') != 'supported':
            raise ValueError(f'Engine lacks expert kernels for {gu}/{down}')
    return libs


def main() -> int:
    opts = parser().parse_args()
    kind = backend()
    if kind == 'metal' and opts.prefill:
        raise ValueError('--prefill requires CUDA')
    if opts.model_name is not None and not (opts.model_name and all(
            c.isascii() and (c.isalnum() or c in '._-/') for c in opts.model_name)):
        raise ValueError('--model-name must use ASCII letters, numbers, dot, underscore, slash or hyphen')
    if not 1 <= opts.port <= 65535:
        raise ValueError('Port must be in 1..65535')
    if opts.hash_base and not opts.plan_only:
        raise ValueError('--hash-base requires --plan-only')
    serving = not (opts.prepare_only or opts.plan_only)
    root = LOCAL
    terminal = root / 'terminal'
    server = terminal / 'serve/server.py'
    for path in (server, terminal / 'tools/iq_pack.py', terminal / 'strata_control/mac_fit.py'):
        if not path.is_file():
            raise ValueError(f'Missing local runtime file: {path}')
    cache = (opts.cache_dir or default_cache()).expanduser().resolve()
    if cache.is_relative_to(REPO):
        raise ValueError('Keep the pack cache outside the source checkout')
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
    external = None
    if opts.ple_dir:
        if not opts.plan_only:
            print('Checking native PLE: 128 FP8 shards and per-row scales...', file=sys.stderr, flush=True)
        external = NativePle.inspect(opts.ple_dir, verify=not opts.plan_only)
        opts.ple_dir = external.table.parent
    seed = opts.expert_profile or (terminal / 'data/expert-profile.bin')
    pack = Pack.plan(model, root, cache, seed.expanduser(), kind == 'metal', opts.contiguous_experts)
    env = engine_env()
    if pack.metal and (opts.lora_cache_mib is not None or
                       opts.pool_workers is not None or opts.pcie_frac is not None):
        raise ValueError('Adapter cache and CPU/PCIe controls require CUDA')
    if opts.lora_cache_mib is not None and (not adapter or not 0 <= opts.lora_cache_mib <= 4800):
        raise ValueError('--lora-cache-mib requires a QXL adapter and 0..4800 MiB')
    if opts.pool_workers is not None and not 1 <= opts.pool_workers <= (os.cpu_count() or 1):
        raise ValueError('--pool-workers must be between 1 and the number of logical processors')
    if opts.pcie_frac is not None and not 0 <= opts.pcie_frac <= 1:
        raise ValueError('--pcie-frac must be between 0 and 1')
    # Preparing a draft must not create the pack directory before Pack.prepare
    # has atomically installed the base and its receipt.
    opts.draft_args = draft_args(pack.folder, opts.drafting, prepare=False, plan=not serving, metal=pack.metal)
    vram = None
    if serving:
        if not pack.metal:
            env['CUDA_VISIBLE_DEVICES'], vram = cuda_device()
        exe = ENGINE
        libs = check_engine(exe, kind, model, env, lora=adapter is not None)
    args, tuning, mode, kv = runtime_options(opts, model, pack, psutil.virtual_memory(), vram, adapter)
    if pack.metal and pack.contiguous and mode == 'metal-auto':
        raise ValueError('Metal expects the model to fit; omit --contiguous-experts or request --low-resource streaming')
    print(json.dumps({'model': str(model.shards[0]), 'quant': 'IQ3_S', 'backend': kind,
                      'mode': mode, 'pack': str(pack.folder), 'shards': len(model.shards),
                      'expert_bytes': model.expert_bytes, 'cache_payload_estimate': pack.extra_bytes,
                      'ple': {'source': 'gguf'} if external is None else {
                          'source': 'fp8_e4m3_rowscale', 'table': str(external.table),
                          'shard_digest': external.digest, 'bytes': external.size,
                          'verification': 'headers only' if opts.plan_only else 'all shards and scales'},
                      'adapter': None if not adapter else {
                          'id': adapter.digest, 'source_sha256': adapter.source,
                          'verification': 'header only' if opts.plan_only else 'adapter and all base shards',
                          'dense_bytes': 4 * DENSE_ELEMENTS, 'routed_bytes': adapter.routed_bytes,
                          'routed_dtype': 'bf16' if adapter.width == 2 else 'fp32',
                          'prompt': 'verifier windows' if pack.metal else 'grouped prefill + short verifier windows'},
                      'kv_plan': kv, 'args': args, 'engine_env': tuning}, indent=2), flush=True)
    if opts.plan_only:
        return 0
    pack.prepare(model, root, env)
    if adapter:
        adapter.check_files(model)
    if opts.prepare_only:
        draft_args(pack.folder, opts.drafting, prepare=True, plan=False, metal=pack.metal,
                   low_resource=opts.low_resource)
        return 0
    # Packing can take minutes. Replan against current RAM before starting,
    # keeping the chosen context and the adapter's host reservation.
    opts.context_length = int(args[args.index('--max-context') + 1])
    args, tuning, mode, kv = runtime_options(opts, model, pack, psutil.virtual_memory(), vram, adapter)
    if pack.metal and pack.contiguous and mode == 'metal-auto':
        raise ValueError('Metal resident mode no longer needs a contiguous cache; use --low-resource')
    if not pack.metal:
        # Report the final plan after packing. The initial JSON can be stale.
        detail = ''
        if mode == 'cuda-tiered':
            limit = args[args.index('--resident-budget-gib') + 1]
            detail = f' (up to {limit} GiB)'
        print(f'CUDA expert RAM plan: {mode}{detail}', file=sys.stderr, flush=True)
    if kv['window']:
        print(f"Host KV: reserving {kv['reserve_bytes'] / GIB:.2f} GiB, "
              f"{kv['window']} GPU cells/layer. Check /metrics → engine.kv_resident after startup.",
              file=sys.stderr, flush=True)
    config = {'exe': str(exe), 'args': args, 'backend': kind, 'env': tuning,
              'arch': 'qwen4exp', 'cwd': str(root / 'engine' if pack.metal else terminal),
              'tokenizer': str(pack.folder / 'tokenizer'), 'model_name': opts.model_name or 'duckgpt',
              'system_prompt': (f'你是 {opts.model_name or "cyberduck-mini"}，基于 Qwen-Next-Flash 的人工智能助手，主要面向网络安全防御。'
                                '你擅长安全加固、事件分析、风险评估和修复建议。根据用户的实际问题作答，'
                                '区分已验证的事实和推测，不虚构工具执行结果。'),
              'drafting': 'manual' if opts.drafting != 'off' else 'off', 'mtp': opts.drafting == 'mtp',
               'parallel': 1, 'open_browser': False,
              'lib_dirs': libs, 'engine_ready_s': 1800, 'host': '127.0.0.1', 'port': opts.port}
    if not pack.metal:
        # Strata's fit_start preserves an explicit user window, including zero.
        config['user_args'] = ['--kv-resident', str(kv['window'])]
        if opts.prefill:
            config['user_args'].extend(['--prefill', opts.prefill])
        for flag in ('--spec', '--pool-workers', '--pcie-frac'):
            if flag in args:
                i = args.index(flag)
                config['user_args'].extend(args[i:i + 2])
    with tempfile.TemporaryDirectory(prefix='qwen-exo-iq3s-') as tmp:
        profile = Path(tmp) / 'local.json'
        config['log'] = str(Path(tmp) / 'engine.log')
        profile.write_text(json.dumps(config, indent=2), encoding='utf-8')
        proc = subprocess.Popen([sys.executable, str(server), '--engine', 'strata', '--config',
                                 str(profile), '--host', '127.0.0.1', '--port', str(opts.port),
                                 '--offline', '--max-queue', '1'], cwd=terminal, env=env)
        def _forward(signum, _frame):
            if proc.poll() is None:
                proc.terminate()
        prev_term = signal.signal(signal.SIGTERM, _forward) if hasattr(signal, 'SIGTERM') else None
        try:
            return proc.wait()
        except KeyboardInterrupt:
            if proc.poll() is None:
                proc.terminate()
            return proc.wait()
        finally:
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        raise SystemExit(f'Flash-Next IQ3_S: {error}') from error
