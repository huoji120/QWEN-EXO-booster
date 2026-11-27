"""Standalone SM120 native GDN LoRA epilogue gate; never starts a model.

Set PYTHONPATH to the candidate python tree. Example:
  python bench_sm120_gdn_lora.py --output report.json --adapter adapter.safetensors
Optional adapter loading reads only the selected out_proj tensors. Base/norm
weights and activations are synthetic; this is not a model-quality benchmark.
All positive row counts use the original norm/base GEMMs plus a fused epilogue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from qwen_exo_booster import native_attention_lora_serving as serving
from sglang.jit_kernel import sm120_gdn_output as fused
from sglang.jit_kernel import native_gdn_lora as epilogue
from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
from sglang.srt.layers.quantization.sm120_dense import apply_sm120_int8_linear


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_residual(x, base, a, b, scale):
    with torch.autocast(device_type="cuda", enabled=False):
        x32 = x.float()
        first = F.linear(F.linear(x32, a[:8]), b[:, :8].contiguous())
        second = F.linear(F.linear(x32, a[8:]), b[:, 8:].contiguous())
    return base + (first + second).to(torch.bfloat16) * scale


def latency(graph, repeats):
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / repeats)
    return statistics.median(samples)


def run_case(rows, int8, activation, a, b, args, stream):
    core = torch.randn(rows * 48, 128, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(core)
    norm_weight = torch.randn(128, device="cuda", dtype=torch.bfloat16)
    norm = RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16, activation=activation)
    norm.weight.copy_(norm_weight)
    projection = torch.nn.Module()
    projection.bias = None
    if int8:
        weight = torch.randint(-127, 128, (2560, 6144), device="cuda", dtype=torch.int8)
        scale = (torch.rand(2560, 48, device="cuda") * .0003 + .0001).bfloat16()
        projection.sm120_weight_scale, projection.sm120_group_size = scale, 128
    else:
        weight = (torch.randn(2560, 6144, device="cuda") * .02).bfloat16()
        scale = None
    projection.weight = weight
    adapter = serving.ProjectionResidual(a, b, args.scale, args.target, ("benchmark", "0" * 64))
    projection._qwen_exo_native_attention_residual = adapter
    projection.register_forward_hook(serving._linear_hook, with_kwargs=True)

    def normalized_input():
        return norm(core, gate).reshape(rows, 6144)

    def base_projection(x):
        return apply_sm120_int8_linear(projection, x) if int8 else F.linear(x, weight)

    projection.forward = lambda x: (base_projection(x), None)

    def baseline():
        x = normalized_input()
        return projection(x)[0]

    def candidate():
        output = fused.try_fused_gdn_output(
            core, gate, norm, projection, enabled=True, tp_size=1,
            projection_is_unquantized=not int8,
        )
        return baseline() if output is None else output

    supported = rows > 0
    assert (fused.try_fused_gdn_output(core, gate, norm, projection, enabled=True,
            tp_size=1, projection_is_unquantized=not int8) is not None) == supported
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            baseline()
            candidate()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    baseline_graph, candidate_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(baseline_graph, stream=stream):
        baseline_out = baseline()
    with torch.cuda.graph(candidate_graph, stream=stream):
        candidate_out = candidate()

    maximum_error = 0.
    for _ in range(3):
        core.normal_()
        gate.normal_()
        baseline_graph.replay()
        candidate_graph.replay()
        torch.testing.assert_close(candidate_out, baseline_out, atol=0, rtol=0)
        maximum_error = max(maximum_error, float((candidate_out.float() - baseline_out.float()).abs().max()))
        # Independently verify LoRA's ordered FP32 blocks, including real adapters.
        x = normalized_input()
        base = base_projection(x)
        expected = ordered_residual(x, base, a, b, args.scale)
        torch.testing.assert_close(baseline_out, expected, atol=0, rtol=0)
        assert torch.isfinite(candidate_out).all()
    # ABA timing records warm resident weights and full pipeline graph replay.
    before = latency(baseline_graph, args.repeats)
    proposed = latency(candidate_graph, args.repeats)
    after = latency(baseline_graph, args.repeats)
    reference_us = (before + after) / 2
    return dict(rows=rows, weight="int8-g128" if int8 else "bf16", activation=activation,
                fused=supported, fusion="native_lora_epilogue", numerical_pass=True,
                exact_baseline=True, changed_input_replays=3,
                max_abs_error=maximum_error, baseline_before_us=before,
                candidate_us=proposed, baseline_after_us=after,
                speedup=reference_us / proposed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--target", default="model.layers.17.linear_attn.out_proj")
    parser.add_argument("--scale", type=float, default=1.)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8, 9, 128, 1024])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--activation", choices=["sigmoid", "silu", "both"], default="both")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1 or any(row < 1 for row in args.rows):
        parser.error("rows, repeats and warmup must be positive")
    report = dict(passed=False, scope="synthetic base/norm/inputs; component-only warm CUDA graphs",
                  cases=[], torch_version=torch.__version__,
                  sources={str(Path(module.__file__).resolve()): sha256(module.__file__)
                           for module in (serving, fused, epilogue)})
    kernel_path = Path(epilogue.__file__).parent / "csrc/elementwise/native_gdn_lora.cuh"
    report["sources"][str(kernel_path.resolve())] = sha256(kernel_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120 CUDA device required")
        torch.manual_seed(7183)
        report["device"] = torch.cuda.get_device_name()
        report["allow_tf32"] = torch.backends.cuda.matmul.allow_tf32
        report["float32_matmul_precision"] = torch.get_float32_matmul_precision()
        if args.adapter:
            from safetensors import safe_open
            report["adapter_sha256"] = sha256(args.adapter)
            with safe_open(str(args.adapter), framework="pt", device="cpu") as tensors:
                a = tensors.get_tensor(args.target + ".lora_A")
                b = tensors.get_tensor(args.target + ".lora_B")
            if a.dtype != torch.float32 or b.dtype != torch.float32:
                raise ValueError("Expected exact FP32 adapter tensors; no conversion allowed")
            a, b = a.cuda(), b.cuda()
        else:
            a = torch.randn(16, 6144, device="cuda", dtype=torch.float32) * .02
            b = torch.randn(2560, 16, device="cuda", dtype=torch.float32) * .02
        if tuple(a.shape) != (16, 6144) or tuple(b.shape) != (2560, 16):
            raise ValueError("Expected rank16 GDN out_proj adapter [16,6144]/[2560,16]")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all() or not torch.count_nonzero(b):
            raise ValueError("Adapter must be finite and nonzero")
        report["adapter_source"] = "checkpoint" if args.adapter else "synthetic-nonzero"
        report["target"], report["scale"] = args.target, args.scale
        # Reuse one capture stream across all shapes and weight formats.
        stream = torch.cuda.Stream()
        activations = ("sigmoid", "silu") if args.activation == "both" else (args.activation,)
        with torch.inference_mode():
            for activation in activations:
                for int8 in (False, True):
                    for rows in args.rows:
                        case = run_case(rows, int8, activation, a, b, args, stream)
                        report["cases"].append(case)
                        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                        print(json.dumps(case), flush=True)
        report["passed"] = True
    except BaseException as error:
        report["error"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
