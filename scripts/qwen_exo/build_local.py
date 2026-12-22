"""Build the in-tree local Flash-Next runtime; no weights or model server required."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[2] / 'local'
BUILD = SOURCE / 'build'


PREBUILT_URL = ('https://github.com/huoji120/QWEN-EXO-booster/releases/download/'
                'local-win64-cu128-eec21bf3a5/qwen-exo-local-windows-x64-cu128.zip')
PREBUILT_SHA256 = '5cc1a3b84cb0f95252b0b56496c1124ba1da4906096efb15750fb0214b966eef'
PREBUILT_EXE_SHA256 = '9ef131ca4184de642153ea4d8dc3aa9b0bebcb50386f49cd03808ffb5cb712d2'


def install_prebuilt(archive):
    """Install a checksum-pinned Windows engine into a fresh build/bin directory."""
    import hashlib
    import json
    import tempfile
    from urllib.request import urlopen
    from zipfile import BadZipFile, ZipFile

    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64') or sys.maxsize <= 2**32:
        raise ValueError('The prebuilt engine requires Windows x64; build from source on other platforms')
    if sys.version_info < (3, 11):
        raise ValueError('The Windows installer requires Python 3.11+')
    dest = BUILD / 'bin'
    exe = 'qwen-exo-local.exe'
    if dest.exists():
        if (dest / exe).is_file() and (dest / 'BUILD.json').is_file():
            with (dest / exe).open('rb') as file:
                if (hashlib.file_digest(file, 'sha256').hexdigest() == PREBUILT_EXE_SHA256 and
                        json.loads((dest / 'BUILD.json').read_bytes()).get('prebuilt') == 'windows-x64-cu128'):
                    print(f'Already installed: {dest / exe}')
                    return
        raise ValueError(f'Existing engine preserved. Move {dest} aside before installing the release')
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        staged = Path(tmp) / 'bin'
        staged.mkdir()
        if archive is True:
            archive = Path(tmp) / 'engine.zip'
            print(f'Downloading {PREBUILT_URL}', flush=True)
            with urlopen(PREBUILT_URL, timeout=120) as response, archive.open('xb') as out:
                if not response.url.startswith('https://'):
                    raise ValueError('The release requires HTTPS')
                shutil.copyfileobj(response, out, 1 << 20)
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != PREBUILT_SHA256:
                raise ValueError('Prebuilt engine SHA-256 mismatch; download the matching release again')
            stream.seek(0)
            try:
                with ZipFile(stream) as package:
                    for name in (exe, 'BUILD.json'):
                        with package.open(name) as source, (staged / name).open('xb') as out:
                            shutil.copyfileobj(source, out, 1 << 20)
            except (KeyError, BadZipFile) as error:
                raise ValueError('Invalid Windows engine package') from error
        staged.rename(dest)
    print(f'Installed {dest / exe}')


def windows_env(env: dict[str, str]) -> tuple[dict[str, str], Path]:
    installer = Path(env['PROGRAMFILES(X86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not installer.is_file():
        raise FileNotFoundError('Install Visual Studio 2022 with Desktop development with C++')
    vs = subprocess.check_output([str(installer), '-latest', '-products', '*', '-version', '[17,18)',
                                  '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                  '-property', 'installationPath', '-utf8']).decode('utf-8-sig').strip()
    if not vs:
        raise FileNotFoundError('MSVC v143 was not found in Visual Studio 2022')
    vc = Path(vs) / 'VC/Auxiliary/Build/vcvars64.bat'
    env['QEXO_VCVARS'] = str(vc)
    text = subprocess.check_output('cmd.exe /d /u /c call "%QEXO_VCVARS%" >nul && set', env=env).decode('utf-16-le')
    result = {k.upper(): v for k, v in (line.split('=', 1) for line in text.splitlines()
                                       if '=' in line and not line.startswith('='))}
    bundled = Path(vs) / 'Common7/IDE/CommonExtensions/Microsoft/CMake'
    result['PATH'] = os.pathsep.join([str(bundled / 'CMake/bin'), str(bundled / 'Ninja'), result['PATH']])
    return result, Path(result['LOCALAPPDATA']) / 'QWEN-EXO/tools/cuda-12.8'



def _cuda_version_key(path: Path) -> tuple[int, ...]:
    suffix = path.name.removeprefix('cuda-')
    parts = suffix.split('.')
    if parts and all(part.isdigit() for part in parts):
        return tuple(int(part) for part in parts)
    return (0,)


def _default_linux_cuda(env: dict[str, str], root: Path = Path('/usr/local')) -> Path | None:
    """Locate an installed Linux CUDA toolkit when nvcc is not already on PATH."""
    candidates: list[Path] = []
    for var in ('CUDA_PATH', 'CUDA_HOME'):
        raw = env.get(var)
        if raw:
            candidates.append(Path(raw))
    if root.is_dir():
        versioned = sorted(
            (p for p in root.iterdir() if p.name.startswith('cuda-') and p.is_dir()),
            key=_cuda_version_key,
            reverse=True,
        )
        candidates.extend(versioned)
        candidates.append(root / 'cuda')
    for cand in candidates:
        if (cand / 'bin/nvcc').is_file():
            return cand
    return None

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prebuilt', nargs='?', const=True, type=Path, metavar='ZIP',
                    help='Install the pinned Windows x64 CUDA release, optionally from an offline ZIP')
    ap.add_argument('--cuda-root', type=Path, help='CUDA toolkit directory, e.g. v12.8')
    ap.add_argument('--arch', default='native', help='CUDA architecture (e.g. 80 for A100, 89 for RTX 4080)')
    ap.add_argument('--metal-cpp', type=Path, help='Apple metal-cpp headers')
    ap.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    if args.prebuilt:
        if args.cuda_root or args.metal_cpp or args.arch != 'native':
            ap.error('Do not combine --prebuilt with compiler or architecture options')
        install_prebuilt(args.prebuilt)
        return
    if args.jobs < 1:
        ap.error('--jobs must be positive')
    env = os.environ.copy()
    flags = ['-DCMAKE_BUILD_TYPE=Release']
    if sys.platform == 'darwin':
        if platform.machine() != 'arm64' or args.cuda_root:
            ap.error('macOS requires native Apple Silicon and Metal')
        if args.metal_cpp:
            flags.append(f'-DMETAL_CPP_DIR={args.metal_cpp.resolve()}')
    else:
        if args.metal_cpp:
            ap.error('--metal-cpp requires macOS')
        cuda = args.cuda_root
        if sys.platform == 'win32':
            env, private = windows_env(env)
            if cuda is None and private.is_dir():
                cuda = private
        elif cuda is None and not shutil.which('nvcc', path=env.get('PATH', '')):
            cuda = _default_linux_cuda(env)
        if cuda is not None:
            cuda = cuda.resolve(strict=True)
            env['CUDA_PATH'] = str(cuda)
            env['PATH'] = str(cuda / 'bin') + os.pathsep + env['PATH']
        nvcc = shutil.which('nvcc', path=env['PATH'])
        if not nvcc or (cuda and Path(nvcc).parent != cuda / 'bin'):
            ap.error('Specify --cuda-root with a CUDA 12.8 or newer toolkit')
        flags += [f'-DCMAKE_CUDA_COMPILER={Path(nvcc).as_posix()}',
                  f'-DCUDAToolkit_ROOT={Path(nvcc).parents[1].as_posix()}',
                  f'-DCMAKE_CUDA_ARCHITECTURES={args.arch}']
    cmake = shutil.which('cmake', path=env['PATH'])
    ninja = shutil.which('ninja', path=env['PATH'])
    if not cmake or not ninja:
        ap.error('CMake 3.24+ and Ninja are required')
    subprocess.run([cmake, '-S', str(SOURCE), '-B', str(BUILD), '-G', 'Ninja',
                    f'-DCMAKE_MAKE_PROGRAM={Path(ninja).as_posix()}', *flags], env=env, check=True)
    subprocess.run([cmake, '--build', str(BUILD), '--target', 'qwen-exo-local',
                    '--parallel', str(args.jobs)], env=env, check=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
