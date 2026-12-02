#!/usr/bin/env python3
"""Prepare DS3 causal windows or select a fresh explicit-order continuation.

build verifies the original 7308 CPU checkpoint and writes full 128K/256K
catalogs plus original 64K fallback metadata. select consumes an ordered JSON
list of stable source_line:teacher_target_original_index identities, rebinds its
cache to the selected prepared SHA, and emits order.json and selection.json.
attest-existing adds versioned parent/profile/helper receipts to the original
successful build without rerunning its tokenization or changing dataset bytes.
No model generation, training, networking, or accelerator access is performed.
"""
import argparse
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from qwen_exo_booster.native_pipeline_dataset import attest_existing, build, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("build")
    prepare.add_argument("--source-dir", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--profile", required=True)
    prepare.add_argument("--training-state", required=True)
    attestation = commands.add_parser("attest-existing")
    attestation.add_argument("--source-dir", required=True)
    attestation.add_argument("--output-dir", required=True)
    attestation.add_argument("--profile", required=True)
    attestation.add_argument("--training-state", required=True)
    selection = commands.add_parser("select")
    selection.add_argument("--catalog", required=True)
    selection.add_argument("--ordered-target-identities", required=True)
    selection.add_argument("--window", type=int, choices=(65536, 131072, 262144), required=True)
    selection.add_argument("--training-root", help="Map catalog /training paths to this host directory")
    selection.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.source_dir, args.output_dir, args.profile, args.training_state)
    elif args.command == "attest-existing":
        result = attest_existing(args.source_dir, args.output_dir, args.profile, args.training_state)
    else:
        result = select(args.catalog, args.ordered_target_identities, args.window, args.output_dir, args.training_root)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
