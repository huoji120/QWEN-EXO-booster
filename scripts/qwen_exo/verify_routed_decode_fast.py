#!/usr/bin/env python3
"""Explicitly authorized, standalone decode candidate gate on real 7183 weights.

Loads selected base/adapter tensors only; never starts a model, touches a service,
or reads trajectory data. Reuses the existing checkpoint loader and event/graph
measurement machinery. The frozen baseline runs current auto dispatch, not BN4.
Reports exact eager/graph numerics and baseline/candidate/baseline timings without
claiming a performance win from launch counts alone.
"""
from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path
from types import SimpleNamespace

import torch

import verify_routed_projection_fast as reference
from qwen_exo_booster import native_routed_decode_fast as decode


def require_exact(expected, actual):
    metrics = reference.assert_numerics(expected, actual)
    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
        raise reference.GateFailure("signed_zero_or_bitpattern_mismatch")
    return metrics


def extra_cases(adapter, args):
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
                metrics = require_exact(adapter.forward_gpu(hidden, ids, weights),
                                        decode.forward(adapter, hidden, ids, weights))
                rows.append({"rows": m, "ids": str(id_dtype), "weights": str(weight_dtype),
                             "case": "duplicate511_padding_nonunit_router", **metrics})
        # M=1 padding above intentionally tests an entirely masked batch; also
        # force highest expert with a positive weight for every batch size.
        hidden, ids, weights = reference.make_inputs(m, "skewed", args.seed + 19 + m)
        ids.fill_(511)
        weights.mul_(3.25)
        reference.require_routes_cpu(ids, weights)
        rows.append({"rows": m, "case": "all_routes_511_nonunit_router",
                     **require_exact(adapter.forward_gpu(hidden, ids, weights),
                                     decode.forward(adapter, hidden, ids, weights))})
    return rows


def synthetic_storage_cases(adapter, args):
    """Keep real rank-four A/B; replace only isolated cloned raw weight storage."""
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
                             **require_exact(synthetic.forward_gpu(hidden, ids, weights),
                                             decode.forward(synthetic, hidden, ids, weights))})
    return rows


def int64_graph_mutations(adapter, args):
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
                decode.forward(adapter, hidden, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = decode.forward(adapter, hidden, ids, weights)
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
            graph.replay()
            rows.append({"rows": m, "changed": changed, "ids": "int64",
                         **require_exact(adapter.forward_gpu(hidden, ids, weights), output)})
    return rows


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise reference.GateFailure("sm120_required")
    baseline_module, _, sources = reference.load_modules(args.baseline_source)
    report.update(sources)
    report.update({"candidate_source": str(Path(decode.__file__).resolve()),
                   "candidate_sha256": reference.sha256_file(decode.__file__),
                   "adapter_sha256": reference.sha256_file(args.adapter),
                   "base_profile": str(Path(args.base_profile).resolve()),
                   "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "baseline_policy": "auto: split_k BN16 M<=4, tiled BN8 M>4"})
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        layer, tensors, provenance = reference.load_layer(args.base_profile, args.adapter, layer_id)
        report["layers"].append(provenance)
        baseline = baseline_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=layer_id,
                                             projection_variant="auto", projection_bn=8)
        baseline.finalize()
        candidate = SimpleNamespace(forward_gpu=lambda h, ids, w: decode.forward(baseline, h, ids, w))
        for m in args.sizes:
            for workload in ("uniform", "skewed"):
                report["stage"] = {"operation": "measure", "layer": layer_id, "rows": m,
                                   "workload": workload}
                row = reference.measure_case(baseline, candidate, args, m, workload)
                report["measurements"].append({"layer": layer_id, **row})
                reference.save_report(args.output, report)
        report["stage"] = {"operation": "boundary_gate", "layer": layer_id}
        report["boundaries"].append({"layer": layer_id, "dtype_routes": extra_cases(baseline, args),
                                     "synthetic_storage": synthetic_storage_cases(baseline, args),
                                     "int64_graph": int64_graph_mutations(baseline, args)})
        reference.save_report(args.output, report)
        del baseline, candidate, layer, tensors
        gc.collect()
        torch.cuda.empty_cache()
    report.update(passed=True, stage={"operation": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu", action="store_true")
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
