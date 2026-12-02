# SPDX-License-Identifier: Apache-2.0
"""Read-only real-weight SM121 INT8 gate; no model, generation, or optimizer.

Without --authorize-gpu this inspects original BF16 checkpoint bytes on CPU.
GPU mode measures isolated base projections, NOT adapter/model/task quality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace


RTOL = ATOL = 0.016  # test/registered/jit/test_sm120_int8.py FP32-accumulation oracle
ROWS = (1, 4, 8, 9)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--timing-repeats", type=int, default=7)
    parser.add_argument("--timing-iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=121)
    args = parser.parse_args()
    if not 1 <= args.chunk_rows <= 4096:
        parser.error("--chunk-rows must be in [1,4096] (bounded FP32 reference scratch)")
    if args.timing_repeats < 3 or args.timing_iterations < 1:
        parser.error("timing requires >=3 repeats and >=1 iteration")
    return args


def digest_tensor(tensor):
    import torch

    # Called on bounded CPU chunks only, including BF16 without NumPy BF16 support.
    return tensor.contiguous().view(dtype=torch.uint8).numpy().tobytes()


def natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def select_cases(source, config):
    names = set(source.tensor_names())
    main = sorted((name for name in names if name.endswith(".weight") and not any(
        part in {"visual", "vision_tower", "mtp", "draft_model", "experts"}
        for part in name.split("."))), key=natural_key)

    def first(suffix):
        found = [name for name in main if name.endswith(suffix)]
        if not found:
            raise ValueError(f"Missing original main projection: {suffix}")
        return found[0]

    def fused(suffix, leaves):
        # Checkpoint row concatenation matches the packed runtime q/k/v and gate/up.
        name = first(suffix)
        prefix = name[:-len(suffix)]
        result = [prefix + leaf for leaf in leaves]
        if not all(item in names for item in result):
            raise ValueError(f"Incomplete fused projection: {result}")
        return result

    head = first("lm_head.weight")
    cases = [
        {"role": "full_lm_head", "names": [head]},
        {"role": "attention_qkv", "names": fused("self_attn.q_proj.weight", (
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"))},
        {"role": "gdn_out", "names": [first("linear_attn.out_proj.weight")]},
        {"role": "shared_gate_up", "names": fused("mlp.shared_expert.gate_proj.weight", (
            "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight"))},
        {"role": "shared_down", "names": [first("mlp.shared_expert.down_proj.weight")]},
    ]
    for case in cases:
        metadata = [source.metadata(name) for name in case["names"]]
        for entry in metadata:
            if entry["dtype"] != "BF16" or len(entry["shape"]) != 2 or min(entry["shape"]) <= 0:
                raise ValueError(f"Only original unquantized BF16 matrices allowed: {case['names']}")
        if len({entry["shape"][1] for entry in metadata}) != 1:
            raise ValueError("Packed projection input widths differ")
        case["metadata"] = metadata
        case["shape"] = [sum(entry["shape"][0] for entry in metadata), metadata[0]["shape"][1]]
    text = config.get("text_config", config)
    vocab = text.get("vocab_size")
    if not isinstance(vocab, int) or cases[0]["shape"][0] != vocab:
        raise ValueError("Full head rows must match original config vocab_size")
    return cases


def source_chunks(source, case, chunk_rows):
    offset = 0
    for name, metadata in zip(case["names"], case["metadata"]):
        for first in range(0, metadata["shape"][0], chunk_rows):
            value = source.read(name, rows=slice(first, first + chunk_rows))
            yield offset + first, name, value
        offset += metadata["shape"][0]


def inspect_source(source, case, chunk_rows):
    import torch

    hashes = {name: hashlib.sha256() for name in case["names"]}
    count, squared_sum, maximum = 0, 0.0, 0.0
    for _, name, value in source_chunks(source, case, chunk_rows):
        hashes[name].update(digest_tensor(value))
        values = value.float()
        if not torch.isfinite(values).all().item():
            raise ValueError(f"Nonfinite original checkpoint weight: {name}")
        count += value.numel()
        squared_sum += values.square().sum(dtype=torch.float64).item()
        maximum = max(maximum, values.abs().max().item())
    return {"sha256": {name: digest.hexdigest() for name, digest in hashes.items()},
            "elements": count, "rms": math.sqrt(squared_sum / count), "max_abs": maximum}


def device_digest(tensor, chunk_rows):
    digest = hashlib.sha256()
    for first in range(0, tensor.shape[0], chunk_rows):
        digest.update(digest_tensor(tensor[first:first + chunk_rows].cpu()))
    return digest.hexdigest()


def errors(actual, expected, *, rtol, atol):
    import torch

    a, b = actual.float(), expected.float()
    difference = a - b
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    return {"finite": finite,
            "max_abs": difference.abs().max().item() if finite else None,
            "relative_l2": (difference.norm() / b.norm().clamp_min(1e-30)).item() if finite else None,
            "failures": int((~torch.isclose(a, b, rtol=rtol, atol=atol)).sum().item()),
            "rtol": rtol, "atol": atol}


def quality_proxy(actual, original):
    import torch

    result = errors(actual, original, rtol=RTOL, atol=ATOL)
    k = min(10, original.shape[-1])
    old = original.float().topk(k, dim=-1).indices
    new = actual.float().topk(k, dim=-1).indices
    overlap = (new.unsqueeze(-1) == old.unsqueeze(-2)).any(-1).float().mean().item()
    result.update(top_k=k, top_k_overlap_fraction=overlap,
                  top1_agreement_fraction=(old[:, 0] == new[:, 0]).float().mean().item(),
                  interpretation="Synthetic BF16 activation/base-projection quality proxy only; not task quality, perplexity, or 7379 LoRA acceptance")
    return result


def references(x, layer, chunk_rows):
    import torch
    import torch.nn.functional as F
    from sglang.srt.layers.quantization.sm120_dense import dequantize_sm120_int8

    oracle = x.new_empty((x.shape[0], layer.weight.shape[0]))
    ordinary = torch.empty_like(oracle)
    # Match production general-path partitioning and out= destination stride.
    for first in range(0, layer.weight.shape[0], 4096):
        last = min(first + 4096, layer.weight.shape[0])
        weight = dequantize_sm120_int8(layer.weight[first:last], layer.sm120_weight_scale[first:last])
        torch.mm(x, weight.T, out=ordinary[:, first:last])
        del weight
    # Only a bounded row chunk is ever promoted to FP32; no full FP32 head.
    for first in range(0, layer.weight.shape[0], chunk_rows):
        last = min(first + chunk_rows, layer.weight.shape[0])
        weight = dequantize_sm120_int8(layer.weight[first:last], layer.sm120_weight_scale[first:last])
        oracle[:, first:last] = F.linear(x.float(), weight.float()).bfloat16()
    return oracle, ordinary


def capture(call, stream):
    import torch

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    torch.cuda.synchronize()
    return graph, output


def timed(graph, repeats, iterations):
    import torch

    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return {"median_us": statistics.median(samples), "samples_us": samples,
            "iterations_per_sample": iterations}


def weight_proxy(original, layer, chunk_rows):
    import torch
    from sglang.srt.layers.quantization.sm120_dense import dequantize_sm120_int8

    squared_error, squared_original = 0.0, 0.0
    for first in range(0, original.shape[0], chunk_rows):
        last = min(first + chunk_rows, original.shape[0])
        a = original[first:last].float()
        b = dequantize_sm120_int8(layer.weight[first:last], layer.sm120_weight_scale[first:last]).float()
        squared_error += (a - b).square().sum(dtype=torch.float64).item()
        squared_original += a.square().sum(dtype=torch.float64).item()
    return {"relative_l2": math.sqrt(squared_error / max(squared_original, 1e-60)),
            "interpretation": "Weight reconstruction only; not task quality"}


def gpu_case(source, case, args, stream, result):
    import torch
    import torch.nn.functional as F
    from sglang.jit_kernel.sm120_int8 import prepare_sm120_int8, sm120_int8_unpack
    from sglang.srt.layers.quantization.sm120_dense import (
        apply_sm120_int8_linear, dequantize_sm120_int8, quantize_sm120_int8,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result["memory_start_allocated_bytes"] = torch.cuda.memory_allocated()
    original = torch.empty(case["shape"], dtype=torch.bfloat16, device=args.device)
    for first, _, value in source_chunks(source, case, args.chunk_rows):
        original[first:first + value.shape[0]].copy_(value)
    before_original = device_digest(original, args.chunk_rows)
    q, scales = quantize_sm120_int8(original)
    layer = SimpleNamespace(weight=q, sm120_weight_scale=scales, sm120_group_size=128)
    before_q = device_digest(q, args.chunk_rows)
    before_scales = device_digest(scales, args.chunk_rows)
    result["weight_quantization_proxy"] = weight_proxy(original, layer, args.chunk_rows)
    result["unpack_exact"] = True
    for first in range(0, q.shape[0], args.chunk_rows):
        last = min(first + args.chunk_rows, q.shape[0])
        if not torch.equal(sm120_int8_unpack(q[first:last], scales[first:last]),
                           dequantize_sm120_int8(q[first:last], scales[first:last])):
            result["unpack_exact"] = False
            raise AssertionError("Production unpack differs from same-quantized BF16 reference")
    k = original.shape[1]
    if k in (640, 2560, 6144):
        prepare_sm120_int8(k)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    result["rows"] = []
    try:
        for m in ROWS:
            row = {"m": m, "path": "production_dispatch", "changed_input_replays": []}
            result["rows"].append(row)
            x = torch.randn(m, k, dtype=torch.bfloat16, device=args.device, generator=generator)
            candidate_graph, output = capture(lambda: apply_sm120_int8_linear(layer, x), stream)
            baseline_graph, baseline_output = capture(lambda: F.linear(x, original), stream)
            for replay in range(3):
                # Same captured pointers, different values: catches stale-input graph bugs.
                x.normal_(generator=generator)
                candidate_graph.replay()
                baseline_graph.replay()
                oracle, ordinary = references(x, layer, args.chunk_rows)
                gate = errors(output, oracle, rtol=RTOL, atol=ATOL)
                row["changed_input_replays"].append({
                    "replay": replay, "gate": gate,
                    "vs_same_quantized_default_bf16": errors(output, ordinary, rtol=RTOL, atol=ATOL),
                    "vs_same_quantized_fp32_accumulation": errors(output, oracle, rtol=RTOL, atol=ATOL),
                    "vs_original_bf16_quality_proxy": quality_proxy(output, baseline_output),
                })
                if not gate["finite"] or gate["failures"]:
                    raise AssertionError(f"{case['role']} M={m} replay={replay} failed numerical gate")
                del oracle, ordinary
            baseline_before = timed(baseline_graph, args.timing_repeats, args.timing_iterations)
            candidate = timed(candidate_graph, args.timing_repeats, args.timing_iterations)
            baseline_after = timed(baseline_graph, args.timing_repeats, args.timing_iterations)
            row["timing_B_C_B"] = {
                "baseline_before": baseline_before, "candidate": candidate, "baseline_after": baseline_after,
                "baseline_mean_median_over_candidate": (
                    (baseline_before["median_us"] + baseline_after["median_us"]) / 2 / candidate["median_us"]),
                "baseline_after_over_before": baseline_after["median_us"] / baseline_before["median_us"],
                "scope": "CUDA-event graph-replay isolated full projection; includes production unpack fallback, excludes quantization/JIT/loading; resident warm weights; not model TPS",
            }
            del candidate_graph, baseline_graph, output, baseline_output, x
    finally:
        torch.cuda.synchronize()
        result["immutable_original_gpu_bf16"] = before_original == device_digest(original, args.chunk_rows)
        result["immutable_quantized_gpu_weights"] = before_q == device_digest(q, args.chunk_rows)
        result["immutable_gpu_scales"] = before_scales == device_digest(scales, args.chunk_rows)
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["original_gpu_sha256"] = before_original
        result["quantized_gpu_sha256"] = before_q
        result["scales_gpu_sha256"] = before_scales
        if not all(result[key] for key in (
            "immutable_original_gpu_bf16", "immutable_quantized_gpu_weights", "immutable_gpu_scales")):
            raise AssertionError("Acceptance operations mutated target weight storage")


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    args = arguments()
    report = {"schema_version": 1, "status": "running", "gpu_authorized": args.authorize_gpu,
              "base_profile": str(args.base_profile.resolve()), "seed": args.seed,
              "chunk_rows": args.chunk_rows, "cases": [],
              "scope": "Original MAIN dense/head weights only. No HC/MoE/vision/draft weights, generation, optimizer, adapters, or trajectories read. CPU inspection is not GPU acceptance; kernel acceptance is not full-model or task-quality acceptance."}
    start = time.monotonic()
    try:
        import torch
        from qwen_exo_booster.native_ple_checkpoint import IndexedCheckpoint

        root = args.base_profile.resolve(strict=True)
        output = args.output.resolve()
        if output.is_relative_to(root):
            raise ValueError("--output must be outside the read-only base profile")
        config_bytes = (root / "config.json").read_bytes()
        config = json.loads(config_bytes)
        report["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
        report["torch_version"] = torch.__version__
        with IndexedCheckpoint(root, packed_cache_bytes=0) as source:
            cases = select_cases(source, config)
            for case in cases:
                result = dict(case)
                report["cases"].append(result)
                result["source_before"] = inspect_source(source, case, args.chunk_rows)
            if args.authorize_gpu:
                if not torch.cuda.is_available():
                    raise RuntimeError("Explicit GPU authorization given but CUDA is unavailable")
                device = torch.device(args.device)
                if device.type != "cuda":
                    raise ValueError("GPU gate requires a CUDA device")
                torch.cuda.set_device(device)
                capability = torch.cuda.get_device_capability(device)
                if capability != (12, 1):
                    raise RuntimeError(f"This acceptance gate requires actual SM121, got {capability}")
                report["device"] = {"name": torch.cuda.get_device_name(device), "capability": capability,
                                    "cuda_version": torch.version.cuda,
                                    "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
                previous_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                stream = torch.cuda.Stream(device=device)
                try:
                    with torch.no_grad():
                        for case, result in zip(cases, report["cases"]):
                            try:
                                gpu_case(source, case, args, stream, result)
                            finally:
                                result["source_after"] = inspect_source(source, case, args.chunk_rows)
                                result["immutable_checkpoint_bytes"] = result["source_before"] == result["source_after"]
                                save_report(args.output, report)
                            if not result["immutable_checkpoint_bytes"]:
                                raise AssertionError("Original checkpoint bytes changed")
                            # One full original/quantized weight case at a time; release cached arenas.
                            torch.cuda.empty_cache()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            report["status"] = "gpu_kernel_gate_passed" if args.authorize_gpu else "cpu_inspection_passed_gpu_not_run"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        report["elapsed_seconds"] = time.monotonic() - start
        # Never write a report into the checkpoint, including on a rejected output path.
        if not args.output.resolve().is_relative_to(args.base_profile.resolve()):
            save_report(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "error": report.get("error")}, allow_nan=False))
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
