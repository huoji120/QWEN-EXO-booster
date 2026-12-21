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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cuda-root', type=Path, help='CUDA toolkit directory, e.g. v12.8')
    ap.add_argument('--arch', default='native', help='CUDA architecture (89 for RTX 4080)')
    ap.add_argument('--metal-cpp', type=Path, help='Apple metal-cpp headers')
    ap.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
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
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
