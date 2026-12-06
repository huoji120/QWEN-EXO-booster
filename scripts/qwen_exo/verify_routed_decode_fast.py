#!/usr/bin/env python3
"""Explicitly authorized, standalone decode candidate gate on real adapter weights.

Loads selected base/adapter tensors only; never starts a model, touches a service,
or reads trajectory data. Reuses the existing checkpoint loader and event/graph
measurement machinery. The frozen baseline runs current auto dispatch, not BN4.
Reports exact eager/graph numerics and baseline/candidate/baseline timings without
claiming a performance win from launch counts alone.
With --finish-fusion, isolated module copies pin the accepted split finish off and
the candidate on; neither mutates the production startup flag. Includes exact
pre-down activation checks so route reduction cannot hide a finish mismatch.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

import verify_routed_projection_fast as reference
from qwen_exo_booster import native_routed_decode_fast as decode


def require_exact(expected, actual):
    metrics = reference.assert_numerics(expected, actual)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise reference.GateFailure("signed_zero_or_bitpattern_mismatch")
    return metrics


def load_finish_variant(enabled):
    """Separate module-local switches; no environment/cache mutation between calls."""
    name = f"qwen_exo_booster._verify_decode_finish_{int(enabled)}"
    spec = importlib.util.spec_from_file_location(name, decode.__file__)
    if spec is None or spec.loader is None:
        raise reference.GateFailure("decode_import_spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.native_routed_finish_fusion_enabled = lambda: enabled
    return module


def require_split_activation(adapter, hidden, ids, weights):
    """Compare the actual gate/up finish before down can obscure any changed bit."""
    if hidden.shape[0] > 4:
        return {"applicable": False}
    count = hidden.shape[0] * adapter.top_k
    h, i, r, bn = adapter.hidden, adapter.intermediate, adapter.rank, 16
    options = dict(num_warps=4, enable_fp_fusion=False, debug=True)
    z = torch.empty((2, count, r), device=hidden.device, dtype=torch.float32)
    partial = torch.empty((2, count, (h + 255) // 256, i), device=hidden.device,
                          dtype=torch.float32)
    pair = torch.empty((2, count, i), device=hidden.device, dtype=torch.bfloat16)
    expected = torch.empty((count, i), device=hidden.device, dtype=torch.bfloat16)
    actual = torch.empty_like(expected)
    project_a, project_base, finish = decode._gate_up_kernels()
    project_a[(count, 2)](
        hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"], z,
        h, r, adapter.top_k, adapter.experts, count, 256, **options)
    project_base[(2 * ((i + bn - 1) // bn), count, (h + 255) // 256)](
        adapter.w13, adapter.bs13, adapter.gs13, hidden, ids,
        adapter.adapters["gate_b"], adapter.adapters["up_b"], z, None, partial,
        i, h, r, adapter.top_k, count, adapter.gate_half, adapter.gs_width,
        adapter.gate_scale, adapter.scale, bn, True, **options)
    finish[(2 * ((i + bn - 1) // bn), count)](
        partial, ids, adapter.adapters["gate_b"], adapter.adapters["up_b"], z, pair,
        i, h, r, count, adapter.scale, bn, **options)
    decode._activation_kernel()[((count * i + 255) // 256,)](
        pair, expected, count * i, 256, **options)
    decode._finish_split_activation_kernel()[((i + bn - 1) // bn, count)](
        partial, ids, adapter.adapters["gate_b"], adapter.adapters["up_b"], z, actual,
        i, h, r, count, adapter.scale, bn, **options)
    return {"applicable": True, **require_exact(expected, actual)}


def extra_cases(adapter, args, baseline_forward, candidate_forward):
    """Duplicate/highest/padded IDs, all accepted dtypes, unnormalized weights."""
    rows = []
    for m in args.sizes:
        for id_dtype in (torch.int32, torch.int64):
            for weight_dtype in (torch.float32, torch.bfloat16, torch.float16):
                hidden, ids, weights = reference.make_inputs(m, "padding", args.seed + m)
                ids = ids.to(id_dtype)
                ids[:, 0:2] = 511
                weights = weights.to(weight_dtype)
                # All-padded final token remains valid; the other tokens exercise
                # duplicate 511 routes and a non-unit, non-normalized router scale.
                ids[-1, :] = -1
                weights[-1, :] = 0
                weights.mul_(2.5)
                reference.require_routes_cpu(ids, weights)
                metrics = require_exact(baseline_forward(adapter, hidden, ids, weights),
                                        candidate_forward(adapter, hidden, ids, weights))
                if args.finish_fusion:
                    metrics["activation"] = require_split_activation(adapter, hidden, ids, weights)
                rows.append({"rows": m, "ids": str(id_dtype), "weights": str(weight_dtype),
                             "case": "duplicate511_padding_nonunit_router", **metrics})
        # M=1 padding above intentionally tests an entirely masked batch; also
        # force highest expert with a positive weight for every batch size.
        hidden, ids, weights = reference.make_inputs(m, "skewed", args.seed + 19 + m)
        ids.fill_(511)
        weights.mul_(3.25)
        reference.require_routes_cpu(ids, weights)
        rows.append({"rows": m, "case": "all_routes_511_nonunit_router",
                     **require_exact(baseline_forward(adapter, hidden, ids, weights),
                                     candidate_forward(adapter, hidden, ids, weights))})
    return rows


def synthetic_storage_cases(adapter, args, baseline_forward, candidate_forward):
    """Keep every real rank-four A/B block; replace only cloned raw weight storage."""
    synthetic = copy.copy(adapter)
    codes = torch.arange(256, dtype=torch.int32, device=adapter.w13.device).to(torch.uint8)
    for name in ("w13", "w2"):
        value = torch.empty_like(getattr(adapter, name))
        value.view(-1, 256).copy_(codes[None, :])
        setattr(synthetic, name, value)
    synthetic.bs13 = torch.empty_like(adapter.bs13).fill_(448)
    synthetic.bs2 = torch.empty_like(adapter.bs2).fill_(448)
    synthetic.gs13 = torch.empty((512, 2), dtype=torch.float32, device=adapter.w13.device)
    synthetic.gs13[:, 0] = 0.125
    synthetic.gs13[:, 1] = 0.375
    synthetic.gs2 = torch.empty_like(adapter.gs2).fill_(0.25)
    synthetic.scale = 0.375
    rows = []
    for gs_width in (2, 1):
        synthetic.gs_width = gs_width
        if gs_width == 1:
            synthetic.gs13 = synthetic.gs13[:, 0].contiguous()
        for half in (0, 1):
            synthetic.gate_half = half
            synthetic.gate_scale = half if gs_width == 2 else 0
            for m in args.sizes:
                hidden, ids, weights = reference.make_inputs(m, "skewed", args.seed + 31 + m,
                                                            amplitude=0.0001)
                ids[:, 0] = 511
                weights.mul_(1.75)
                reference.require_routes_cpu(ids, weights)
                rows.append({"rows": m, "global_scale_width": gs_width, "gate_half": half,
                             "case": "all_256_packed_bytes_fp8_448_nonunit_scales_real_lora",
                             **require_exact(baseline_forward(synthetic, hidden, ids, weights),
                                             candidate_forward(synthetic, hidden, ids, weights))})
                if args.finish_fusion:
                    rows[-1]["activation"] = require_split_activation(synthetic, hidden, ids, weights)
    return rows


def int64_graph_mutations(adapter, args, baseline_forward, candidate_forward):
    """Mutate graph inputs without recapture, including valid all-padded routes."""
    rows = []
    for m in args.sizes:
        hidden, ids, weights = reference.make_inputs(m, "uniform", args.seed + m)
        ids = ids.to(torch.int64)
        reference.require_routes_cpu(ids, weights)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(args.warmup):
                baseline_forward(adapter, hidden, ids, weights)
                candidate_forward(adapter, hidden, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        baseline_graph, graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(baseline_graph, stream=stream):
            expected = baseline_forward(adapter, hidden, ids, weights)
        with torch.cuda.graph(graph, stream=stream):
            output = candidate_forward(adapter, hidden, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        for number, changed in enumerate(("hidden", "ids", "weights", "all", "padding")):
            next_inputs = reference.make_inputs(m, "padding" if changed == "padding" else "skewed",
                                                args.seed + m + number + 100)
            for name, target, value in zip(("hidden", "ids", "weights"),
                                            (hidden, ids, weights), next_inputs):
                if changed in (name, "all", "padding"):
                    target.copy_(value)
            if changed == "weights":
                weights.mul_(2.5)
            reference.require_routes_cpu(ids, weights)
            baseline_graph.replay()
            graph.replay()
            require_exact(baseline_forward(adapter, hidden, ids, weights), output)
            rows.append({"rows": m, "changed": changed, "ids": "int64",
                         **require_exact(expected, output)})
    return rows


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    capability = tuple(map(int, args.expected_capability.split(".")))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != capability:
        raise reference.GateFailure("expected_gpu_required", expected=list(capability))
    baseline_module, _, sources = reference.load_modules(args.baseline_source)
    report.update(sources)
    baseline_forward = lambda adapter, h, ids, w: adapter.forward_gpu(h, ids, w)
    candidate_forward = decode.forward
    if args.finish_fusion:
        baseline_decode, candidate_decode = load_finish_variant(False), load_finish_variant(True)
        baseline_forward, candidate_forward = baseline_decode.forward, candidate_decode.forward
        report["finish_fusion"] = {"baseline": 0, "candidate": 1, "module_local_switches": True,
                                   "baseline_decode_sha256": reference.sha256_file(baseline_decode.__file__),
                                   "candidate_decode_sha256": reference.sha256_file(candidate_decode.__file__)}
    report.update({"candidate_source": str(Path(decode.__file__).resolve()),
                   "candidate_sha256": reference.sha256_file(decode.__file__),
                   "adapter_sha256": reference.sha256_file(args.adapter),
                   "base_profile": str(Path(args.base_profile).resolve()),
                   "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "gpu_capability": list(capability),
                   "baseline_policy": ("accepted paired decode: finish fusion off" if args.finish_fusion
                                       else "auto: split_k BN16 M<=4, tiled BN8 M>4")})
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        layer, tensors, provenance = reference.load_layer(args.base_profile, args.adapter, layer_id)
        report["layers"].append(provenance)
        baseline = baseline_module.RoutedLoRA(layer, tensors, rank=provenance["routed_rank"],
                                             alpha=provenance["routed_alpha"], layer_id=layer_id,
                                             projection_variant="auto", projection_bn=8)
        baseline.finalize()
        oracle = SimpleNamespace(forward_gpu=lambda h, ids, w: baseline_forward(baseline, h, ids, w))
        candidate = SimpleNamespace(forward_gpu=lambda h, ids, w: candidate_forward(baseline, h, ids, w))
        for m in args.sizes:
            for workload in ("uniform", "skewed"):
                report["stage"] = {"operation": "measure", "layer": layer_id, "rows": m,
                                   "workload": workload}
                row = reference.measure_case(oracle, candidate, args, m, workload)
                if args.finish_fusion:
                    inputs = reference.make_inputs(m, workload, args.seed + m)
                    row["activation"] = require_split_activation(baseline, *inputs)
                report["measurements"].append({"layer": layer_id, **row})
                reference.save_report(args.output, report)
        report["stage"] = {"operation": "boundary_gate", "layer": layer_id}
        report["boundaries"].append({
            "layer": layer_id,
            "dtype_routes": extra_cases(baseline, args, baseline_forward, candidate_forward),
            "synthetic_storage": synthetic_storage_cases(baseline, args, baseline_forward, candidate_forward),
            "int64_graph": int64_graph_mutations(baseline, args, baseline_forward, candidate_forward)})
        reference.save_report(args.output, report)
        del baseline, oracle, candidate, layer, tensors
        gc.collect()
        torch.cuda.empty_cache()
    report.update(passed=True, stage={"operation": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--finish-fusion", action="store_true",
                        help="compare isolated accepted decode (flag=0) against fused finish (flag=1)")
    parser.add_argument("--expected-capability", choices=("12.0", "12.1"), default="12.0")
    parser.add_argument("--baseline-source", required=True)
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[16, 31])
    parser.add_argument("--sizes", nargs="+", type=int, choices=range(1, 41),
                        default=list(range(1, 9)) + [12, 16, 20, 24, 28, 32, 36, 40])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7183)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        parser.error("warmup, iterations and repeats must be positive")
    report = {"passed": False, "layers": [], "measurements": [], "boundaries": []}
    try:
        run(args, report)
    except reference.GateFailure as exc:
        report["failure"] = {"code": exc.code, **exc.metadata}
        raise
    except Exception as exc:
        report["failure"] = {"code": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        reference.save_report(args.output, report)


if __name__ == "__main__":
    main()
