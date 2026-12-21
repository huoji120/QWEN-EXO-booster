"""Prepare a separate adapter-capable Strata source tree. No build, model access or downloads."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
from strata_lora import cuda_overlay, metal_overlay

REVISION = '1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2'
ASSETS = Path(__file__).resolve().parent / 'strata_lora'


class SourceTree:
    def __init__(self, engine):
        self.engine = engine
        self.files = {}

    def read(self, name):
        if name not in self.files:
            self.files[name] = (self.engine / name).read_text(encoding='utf-8')
        return self.files[name]

    @staticmethod
    def asset(name):
        return (ASSETS / name).read_text(encoding='utf-8')

    def copy(self, name, target):
        if (self.engine / target).exists() or target in self.files:
            raise ValueError(f'Refusing to replace existing source {target}')
        self.files[target] = self.asset(name)

    def change(self, name, before, after):
        text = self.read(name)
        if text.count(before) != 1:
            raise ValueError(f'{name}: missing or ambiguous source anchor {before!r}')
        self.files[name] = text.replace(before, after, 1)

    def before(self, name, anchor, insertion):
        self.change(name, anchor, insertion + anchor)

    def save(self):
        for name, text in self.files.items():
            (self.engine / name).write_text(text, encoding='utf-8', newline='\n')


def overlay(tree, backend):
    tree.copy('qexo_adapter.hpp', 'include/strata/kernels/qexo_adapter.hpp')
    main = 'src/program/generate.cpp'
    tree.before(main, '#include "strata/program/pipe_probe.hpp"', '#include "strata/kernels/qexo_adapter.hpp"\n')
    tree.before(main, '        if (std::strcmp(argv[i], "--geometry") == 0) {', '''        if (std::strcmp(argv[i], "--qexo-lora-version") == 0) {
            std::puts("QEXOLR01"); return 0;
        }
''')
    tree.before(main, '        else if (a == "--pack") o.pack = next("--pack");', '''        else if (a == "--qexo-lora") {
            if (!qexo::file.empty()) { std::fprintf(stderr, "duplicate --qexo-lora\\n"); return 2; }
            qexo::file = next("--qexo-lora");
        }
''')
    tree.before(main, '    strata::kernels::cpu::expert_set_oracle_q8_0(o.cpu_oracle_q8_0);', '''
    if (qexo::file.empty() || !o.serve || o.batch > 0 || !o.loop_adapter.empty() || o.vision ||
        !o.layer_split.empty() || !o.draft.empty() || !o.mtp.empty() || o.peer_device >= 0 ||
        std::strcmp(strata::core::kGeometryName, "flash_next") != 0) {
        std::fprintf(stderr, "QEXOLR01 needs a single-device, single-slot Flash-Next text server and --qexo-lora, without drafting or Loop\\n");
        return 2;
    }
    o.conversation_cache_mib = 0;
''')
    # Batch prefill kernels have their own expert math. Select the exact same
    # verifier windows used by decoding, including on a long or resumed prefix.
    tree.change(main, '                const bool win = windows_ok(at, to);', '''                const bool win = windows_ok(at, to);
                if (!win) {
                    std::puts("ERR QEXO requires text verifier windows for the full prompt"); return 1;
                }''')
    if backend == 'cuda':
        cuda_overlay.apply(tree)
    else:
        metal_overlay.apply(tree)


def prepare(source, output, backend):
    if output.exists() or output.is_relative_to(source) or output.is_relative_to(ASSETS.parents[2]):
        raise ValueError('Choose an unused build directory outside both repositories')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'src'
        stage.mkdir()
        # Use immutable Git objects only: never copy credentials, private GGUFs,
        # generated files, local edits or stale compiled libraries into the build.
        with subprocess.Popen(['git', '-C', str(source), 'archive', '--format=tar', REVISION],
                              stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    path = stage / member.name
                    if not path.resolve().is_relative_to(stage):
                        raise ValueError('Path escapes Strata archive')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(member) as reader, path.open('xb') as writer:
                        shutil.copyfileobj(reader, writer)
                    if member.mode & 0o111:
                        path.chmod(0o755)
            while proc.stdout.read(65536):
                pass
            if proc.wait():
                raise ValueError(f'The local Strata repo must contain {REVISION}')
        tree = SourceTree(stage / 'engine')
        overlay(tree, backend)
        tree.save()
        stage.rename(output)
    print(f'Prepared {backend} QEXOLR01 sources at {output} (Strata {REVISION}). No build was run.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--strata-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--backend', choices=('cuda', 'metal'), required=True)
    args = ap.parse_args()
    prepare(args.strata_root.expanduser().resolve(strict=True), args.output.expanduser().resolve(), args.backend)
