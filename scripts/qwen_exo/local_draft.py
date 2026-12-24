"""Pinned Flash-Next proposers; only explicit preparation can access the network."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

TOOLS = Path(__file__).resolve().parents[2] / 'local/terminal/tools'
VOCAB = TOOLS.parent / 'data/draft_vocab.bin'
VOCAB_ID = 'b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91'
METAL_GGUF = 'mtp-q2_0.gguf'
METAL_MTP = {
    METAL_GGUF: 'a22206a4d74eafbf31063a84610292535fb3b49af9a339963817fd04aed81e4d',
    'draft_vocab.bin': VOCAB_ID,
}
MTP = {
    'dense.bin': 'c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a',
    'dense.txt': '991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd',
    'experts.bin': '09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f',
    'draft_vocab.bin': VOCAB_ID,
}


def check(path: Path, expected: str):
    if not path.is_file():
        raise ValueError(f'Missing {path}; use --prepare-only with the same --drafting choice')
    with path.open('rb') as f:
        digest = hashlib.sha256()
        if path.name == 'dense.txt':
            digest.update(f.read().replace(b'\r\n', b'\n'))
        else:
            while data := f.read(4 << 20):
                digest.update(data)
    if digest.hexdigest() != expected:
        raise ValueError(f'Flash-Next draft checksum mismatch: {path}')


def _prepare_mtp(target: Path, metal: bool, *, low_resource: bool = False):
    folder = target.parent
    def run(tool, *args):
        subprocess.run([sys.executable, '-B', str(TOOLS / tool), *args], check=True)

    # Keep interrupted range downloads resumable. Never publish a partial runtime.
    raw = folder / 'source/mtp'
    raw.mkdir(parents=True, exist_ok=True)
    fetch_options = ['--low-resource'] if low_resource else []
    run('mtp_fetch.py', 'fetch', '--out', raw, *fetch_options)
    run('mtp_fetch.py', 'verify', '--out', raw)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        gguf, out = Path(tmp) / 'mtp.gguf', Path(tmp) / 'runtime'
        run('mtp_pack.py', '--src', raw, '--experts', 'q2_0', '--out', gguf)
        if metal:
            # Metal wraps the packed GGUF itself, not CUDA's split runtime.
            out.mkdir()
            gguf.rename(out / METAL_GGUF)
        else:
            run('mtp_rt.py', '--gguf', gguf, '--out', out)
        shutil.copyfile(VOCAB, out / 'draft_vocab.bin')
        for name, digest in (METAL_MTP if metal else MTP).items():
            check(out / name, digest)
        out.rename(target)


def draft_args(pack: Path, mode: str, *, prepare: bool, plan: bool, metal: bool = False,
               low_resource: bool = False) -> list[str]:
    if mode == 'off':
        return []
    folder = pack / 'draft'
    if mode == 'mtp':
        target = folder / ('mtp-metal' if metal else 'mtp')
        if prepare and not target.exists():
            _prepare_mtp(target, metal, low_resource=low_resource)
        elif not plan:
            for name, digest in (METAL_MTP if metal else MTP).items():
                check(target / name, digest)
        args = ['--mtp', str(target)]
        if not metal:
            args += ['--spec-min-p', '0.5']
        return args
    if metal:
        raise ValueError('Metal QXL supports --drafting mtp or off')

    from strata_control import drafting
    target = drafting.target_path(folder)
    smaller = drafting.converted_path(folder)
    if prepare and not (target.is_file() or smaller.is_file()):
        from strata_control import drafting_fetch
        mirror = None
        if os.environ.get('STRATA_SOURCE', '').lower() in ('modelscope', 'ms'):
            mirror = f'https://www.modelscope.cn/models/{drafting.REPO}/resolve/master/'
        drafting_fetch.ensure(folder, base_url=mirror)
    # The bundled fetcher may convert the selector to Q4 and remove its source.
    if not target.is_file() and smaller.is_file():
        target, expected = smaller, drafting.CONVERTED_SHA256
    else:
        expected = drafting.PACK_SHA256
    if not plan:
        check(target, expected)
        check(VOCAB, VOCAB_ID)
    return ['--draft', 'dflash2', '--draft-model', str(target), '--draft-fallback', 'none',
            '--mtp-draft-vocab', str(VOCAB), '--draft-conf', '0.35']
