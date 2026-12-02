#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated real-weight two-host GB10 head gate; never contacts an inference API.

Run this script on each private host with the same unique rendezvous session,
--rank 0/1 and exact hostnames. Rank zero requires --base-profile (the original
ModelOpt checkpoint), both ranks require distinct --output paths outside it.
Without --authorize-gpu (or with --dry-run), no CUDA or rendezvous is started.
Rank zero then inspects only the original BF16 target head on CPU. Rank one
only records its launch plan. Start both authorized ranks for a real gate.

The BITWISE gate compares vocabulary-sharded INT8 against the ordinary full
single-rank G128 INT8 kernel, not against unquantized BF16 arithmetic. Original
BF16 projection differences are reported separately as a quality proxy. This
is an eager, wall-synchronized component benchmark, not full-model TPS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import statistics
import sys
import time

from verify_sm121_dense_int8 import (
    device_digest, inspect_source, quality_proxy, save_report, source_chunks,
)

ROWS = (1, 4, 16, 32)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--base-profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--address", required=True, help="private rank-zero rendezvous address, never the live API")
    parser.add_argument("--port", type=int, required=True, help="unused dedicated TCPStore port")
    parser.add_argument("--session-id", required=True, help="fresh unique ID shared by these two verifier processes only")
    parser.add_argument("--rank0-node", required=True)
    parser.add_argument("--rank1-node", required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--idle-timeout-s", type=float, default=3600.0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--authorize-gpu", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--timing-iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=121)
    args = parser.parse_args()
    if args.rank == 0 and args.base_profile is None:
        parser.error("rank zero requires --base-profile")
    if not 1 <= args.chunk_rows <= 4096:
        parser.error("--chunk-rows must be in 1..4096")
    if args.timing_repeats < 3 or args.timing_iterations < 1:
        parser.error("timing requires >=3 repeats and >=1 iteration")
    if args.device_index < 0 or not 1 <= args.port <= 65535:
        parser.error("invalid device index or port")
    if args.port == 30080:
        parser.error("port 30080 is reserved for the live service, not a verifier rendezvous")
    if re.fullmatch(r"[A-Za-z0-9_-]{16,128}", args.session_id) is None:
        parser.error("session ID requires 16..128 ASCII letters/digits/_/-")
    if args.rank0_node.casefold() == args.rank1_node.casefold():
        parser.error("two distinct hosts are required")
    if (not math.isfinite(args.timeout_s) or not math.isfinite(args.idle_timeout_s)
            or not 1 <= args.timeout_s <= 3600
            or not args.timeout_s <= args.idle_timeout_s <= 86400):
        parser.error("invalid finite transport timeouts")
    return args


def head_case(source, config):
    text = config.get("text_config", config)
    quantization = config.get("quantization_config", text.get("quantization_config", {}))
    if quantization.get("quant_method") != "modelopt":
        raise ValueError("Expected the original ModelOpt profile, not a rewritten runtime config")
    names = [name for name in source.tensor_names()
             if name.endswith("lm_head.weight") and not any(
                 part in {"mtp", "draft_model", "visual", "vision_tower"}
                 for part in name.split("."))]
    if len(names) != 1:
        raise ValueError("Expected exactly one original MAIN lm_head.weight")
    metadata = source.metadata(names[0])
    if metadata["dtype"] != "BF16" or list(metadata["shape"]) != [248320, 2560]:
        raise ValueError("Head gate requires original BF16 [248320,2560], not dequantized weights")
    if text.get("vocab_size") != 248320 or text.get("hidden_size") != 2560:
        raise ValueError("Checkpoint config and target head dimensions disagree")
    return {"role": "full_lm_head", "names": names, "metadata": [metadata],
            "shape": [248320, 2560]}


def timed(call, args, device):
    import torch

    samples = []
    for _ in range(args.timing_repeats):
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        for _ in range(args.timing_iterations):
            output = call()
            del output
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter_ns() - start) / 1000 / args.timing_iterations)
    return {"median_us": statistics.median(samples), "samples_us": samples,
            "iterations_per_sample": args.timing_iterations,
            "clock": "perf_counter_ns; CUDA synchronized before/after each sample"}


def checked_ack(head, expected):
    evidence = head.evidence()
    if evidence["last_acknowledged_sequence"] != expected:
        raise AssertionError("Remote acknowledgement did not advance by the expected operation count")
    local, peer = evidence["local_identity"], evidence["peer_identity"]
    if (local["rank"] != 0 or peer["rank"] != 1
            or local["node"] == peer["node"] or local["uuid"] == peer["uuid"]):
        raise AssertionError("Missing distinct remote rank/device evidence")
    return evidence


def gpu_gate(source, case, args, config, report):
    import torch
    import torch.nn.functional as F
    from qwen_exo_booster.gb10_head_peer import HeadTP
    from sglang.jit_kernel.sm120_int8 import prepare_sm120_int8, sm120_int8_gemm
    from sglang.srt.layers.quantization.sm120_dense import quantize_sm120_int8

    torch.cuda.set_device(args.device_index)
    device = torch.device("cuda", args.device_index)
    if torch.cuda.get_device_capability(device) != (12, 1):
        raise RuntimeError("This gate requires actual SM121 on both ranks")
    original = torch.empty(case["shape"], device=device, dtype=torch.bfloat16)
    for first, _, value in source_chunks(source, case, args.chunk_rows):
        original[first:first + value.shape[0]].copy_(value)
    original_digest = device_digest(original, args.chunk_rows)
    # Exactly one quantization: both ranks and the reference share these bytes.
    weight, scale = quantize_sm120_int8(original)
    weight_digest = device_digest(weight, args.chunk_rows)
    scale_digest = device_digest(scale, args.chunk_rows)
    report["weights"] = {"original_bf16_sha256": original_digest,
                         "int8_sha256": weight_digest, "bf16_scales_sha256": scale_digest,
                         "group_size": 128, "quantization_calls": 1}
    prepare_sm120_int8(2560)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    head = HeadTP(config, weight, scale)
    sequence = 0
    try:
        report["preload_ack"] = checked_ack(head, sequence)
        report["rows"] = []
        for m in ROWS:
            row = {"m": m, "changed_inputs": []}
            report["rows"].append(row)
            x = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
            previous_input_hash = None
            for change in range(3):
                x.normal_(generator=generator)
                input_hash = device_digest(x, args.chunk_rows)
                if input_hash == previous_input_hash:
                    raise AssertionError("Changed-input case did not change hidden states")
                previous_input_hash = input_hash
                expected = sm120_int8_gemm(x, weight, scale)
                actual = head.project(x)
                sequence += 1
                torch.cuda.synchronize(device)
                # Integer views distinguish +0/-0; NaNs cannot pass the finite gate.
                bitwise = torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                finite = bool(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item())
                row["changed_inputs"].append({
                    "change": change, "input_sha256": input_hash, "bitwise_equal": bitwise,
                    "finite": finite, "actual_sha256": device_digest(actual, args.chunk_rows),
                    "reference_sha256": device_digest(expected, args.chunk_rows),
                    "remote_ack": checked_ack(head, sequence),
                    "vs_original_bf16_quality_proxy": quality_proxy(actual, F.linear(x, original)),
                })
                if not bitwise or not finite:
                    raise AssertionError(f"Two-rank head differs BITWISE from full single-rank head at M={m}, input={change}")
                del actual, expected
            # Changed-input cases warm both kernels before matched B/C/B timing.
            baseline_before = timed(lambda: sm120_int8_gemm(x, weight, scale), args, device)
            candidate = timed(lambda: head.project(x), args, device)
            sequence += args.timing_repeats * args.timing_iterations
            row["timing_remote_ack"] = checked_ack(head, sequence)
            baseline_after = timed(lambda: sm120_int8_gemm(x, weight, scale), args, device)
            row["timing_B_C_B"] = {
                "single_rank_before": baseline_before, "two_rank": candidate,
                "single_rank_after": baseline_after,
                "baseline_mean_median_over_candidate": (
                    (baseline_before["median_us"] + baseline_after["median_us"]) / 2 / candidate["median_us"]),
                "scope": "Eager full-head projection wall time including transport, remote ACK, and ordered concatenation; excludes startup/quantization/JIT. Not model TPS.",
            }
            save_report(args.output, report)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            head.close()
            report["final_transport_evidence"] = head.evidence()
            if not failed:
                report["close_ack"] = checked_ack(head, sequence + 1)
            report["immutable_gpu_weights"] = (
                original_digest == device_digest(original, args.chunk_rows)
                and weight_digest == device_digest(weight, args.chunk_rows)
                and scale_digest == device_digest(scale, args.chunk_rows))
            if not report["immutable_gpu_weights"]:
                raise AssertionError("Verifier changed original or quantized head bytes")
        except Exception as exc:
            report["cleanup_error"] = {"type": type(exc).__name__, "message": str(exc)}
            if not failed:
                raise


def main():
    args = arguments()
    report = {"schema_version": 1, "status": "running", "rank": args.rank,
              "gpu_authorized": args.authorize_gpu, "node": socket.gethostname(),
              "seed": args.seed, "shapes": list(ROWS),
              "scope": "Isolated two-host target-head component only; no live API, model generation, adapters, training, or service lifecycle operations."}
    start = time.monotonic()
    writable = args.base_profile is None or not args.output.resolve().is_relative_to(args.base_profile.resolve())
    try:
        if not writable:
            raise ValueError("--output must be outside the read-only checkpoint")
        if args.rank == 1 and not args.authorize_gpu:
            report["status"] = "dry_run_peer_gpu_not_run"
        else:
            import torch
            from qwen_exo_booster.native_ple_checkpoint import IndexedCheckpoint

            report["torch_version"] = torch.__version__
            config = None
            if args.authorize_gpu:
                from qwen_exo_booster.gb10_head_peer import HeadTPConfig, run_peer

                config = HeadTPConfig(**{key: getattr(args, key) for key in (
                    "address", "port", "session_id", "rank0_node", "rank1_node",
                    "device_index", "timeout_s", "idle_timeout_s")})
            if args.rank == 1:
                run_peer(config)
                report["status"] = "peer_completed_ordered_close"
            else:
                root = args.base_profile.resolve(strict=True)
                config_bytes = (root / "config.json").read_bytes()
                report["base_profile"] = str(root)
                report["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
                with IndexedCheckpoint(root, packed_cache_bytes=0) as source:
                    case = head_case(source, json.loads(config_bytes))
                    report["case"] = case
                    report["source_before"] = inspect_source(source, case, args.chunk_rows)
                    if args.authorize_gpu:
                        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
                        torch.backends.cuda.matmul.allow_tf32 = False
                        try:
                            with torch.no_grad():
                                gpu_gate(source, case, args, config, report)
                        finally:
                            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
                            report["source_after"] = inspect_source(source, case, args.chunk_rows)
                            report["immutable_checkpoint_bytes"] = report["source_before"] == report["source_after"]
                        if not report["immutable_checkpoint_bytes"]:
                            raise AssertionError("Original checkpoint bytes changed")
                    report["status"] = "gpu_bitwise_gate_passed" if args.authorize_gpu else "cpu_inspection_passed_gpu_not_run"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        report["elapsed_seconds"] = time.monotonic() - start
        if writable:
            save_report(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "error": report.get("error")}, allow_nan=False))
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
