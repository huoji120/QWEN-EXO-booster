#!/usr/bin/env python3
"""Isolated actual-checkpoint characterization of the SM121 Tensor Core candidate.

Never deploys, changes an environment switch, or assigns an acceptable tolerance.
The oracle is unchanged original AUTO (including decode/prefill dispatch), NOT
BN4. Nonexactness is recorded explicitly; --require-exact retains the existing
zero-difference gate. Exit zero without that option means characterization ran,
not numerical acceptance. Run only in an authorized isolated GPU window.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch

import verify_routed_projection_fast as reference
import verify_routed_decode_fast as decode_gate
from qwen_exo_booster import native_routed_lora_serving as serving
from qwen_exo_booster import native_routed_tensorcore as tensorcore
from qwen_exo_booster import native_routed_decode_fast as decode
from qwen_exo_booster import native_routed_prefill as prefill
from qwen_exo_booster import sm121_candidates as switches


def isolated_serving(enabled):
    name = f"qwen_exo_booster._verify_tensorcore_{int(enabled)}"
    spec = importlib.util.spec_from_file_location(name, serving.__file__)
    if spec is None or spec.loader is None:
        raise reference.GateFailure("tensorcore_import_spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.native_routed_tensorcore_enabled = lambda: enabled
    return module


def immutable_snapshot(adapter):
    """Bound host copying to one expert; retain no full decoded weight cache."""
    tensors = {name: getattr(adapter, name) for name in
               ("w13", "w2", "bs13", "bs2", "gs13", "gs2")}
    tensors.update(adapter.adapters)
    result = {}
    for name, tensor in tensors.items():
        digest = hashlib.sha256()
        for expert in range(tensor.shape[0]):
            raw = tensor[expert].detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            digest.update(raw.numpy().tobytes())
        result[name] = {"sha256": digest.hexdigest(), "pointer": tensor.data_ptr(),
                        "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    return result


def metrics(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise reference.GateFailure("output_layout_mismatch")
    finite = bool(torch.isfinite(expected).all()) and bool(torch.isfinite(actual).all())
    if not finite:
        raise reference.GateFailure("output_nonfinite")
    old, new = expected.double(), actual.double()
    delta = new - old
    norm, error = float(torch.linalg.vector_norm(old)), float(torch.linalg.vector_norm(delta))
    unequal = int(torch.count_nonzero(expected != actual))
    return {"finite": True, "dtype": str(actual.dtype), "elements": actual.numel(),
            "unequal": unequal, "exact": unequal == 0,
            "status": "exact" if unequal == 0 else "nonexact_summation_order_change",
            "max_abs": float(delta.abs().max()), "l2_abs": error,
            "reference_l2": norm, "relative_l2": error / norm if norm else (0.0 if not error else None),
            "max_abs_over_reference_max": float(delta.abs().max()) / float(old.abs().max())
                if bool(old.abs().max()) else (0.0 if not error else None)}


def inputs(size, workload, seed, id_dtype, weight_dtype):
    hidden, ids, weights = reference.make_inputs(
        size, "skewed" if workload in ("highest", "all_padding") else workload, seed)
    ids, weights = ids.to(id_dtype), weights.to(weight_dtype)
    if workload == "highest":
        ids.fill_(511)
        weights.mul_(3.25)
    elif workload == "all_padding":
        ids.fill_(-1)
        weights.zero_()
    reference.require_routes_cpu(ids, weights)
    return hidden, ids, weights


def graph_case(baseline, candidate, args, size, id_dtype, weight_dtype):
    buffers = inputs(size, "uniform", args.seed + size, id_dtype, weight_dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            baseline(*buffers)
            candidate(*buffers)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    old_graph, new_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(old_graph, stream=stream):
        expected = baseline(*buffers)
    with torch.cuda.graph(new_graph, stream=stream):
        actual = candidate(*buffers)
    torch.cuda.current_stream().wait_stream(stream)
    rows = []
    for number, changed in enumerate(("hidden", "ids", "weights", "all", "padding", "all_padding", "restore")):
        workload = changed if changed in ("padding", "all_padding") else "skewed"
        incoming = inputs(size, workload, args.seed + size + 100 + number, id_dtype, weight_dtype)
        for name, target, value in zip(("hidden", "ids", "weights"), buffers, incoming):
            if changed == name or changed in ("all", "padding", "all_padding", "restore"):
                target.copy_(value)
        reference.require_routes_cpu(buffers[1], buffers[2])
        old_graph.replay()
        new_graph.replay()
        # Replay must still be exact to its OWN eager implementation. This is
        # independent of the intentionally changed candidate-vs-oracle sum.
        baseline_replay = decode_gate.require_exact(baseline(*buffers), expected)
        candidate_replay = decode_gate.require_exact(candidate(*buffers), actual)
        rows.append({"changed": changed, "comparison": metrics(expected, actual),
                     "baseline_replay": baseline_replay, "candidate_replay": candidate_replay})
    return {"changes": rows,
            "timing": reference.benchmark(old_graph.replay, new_graph.replay, args)}


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise reference.GateFailure("sm121_required")
    report.update(gpu=torch.cuda.get_device_name(), capability=[12, 1], torch=torch.__version__,
                  adapter_sha256=reference.sha256_file(args.adapter),
                  sources={Path(module.__file__).name: reference.sha256_file(module.__file__)
                           for module in (serving, tensorcore, decode, prefill, switches)},
                  oracle="same-source original auto; only candidate module-local getter enabled",
                  summation_order_changed=True, numerical_acceptance="not_assigned",
                  tf32_used=False)
    old, new = isolated_serving(False), isolated_serving(True)
    all_exact = True
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        layer, tensors, provenance = reference.load_layer(args.base_profile, args.adapter, layer_id,
                                                          rank4_only=True)
        adapter = serving.RoutedLoRA(layer, tensors, rank=provenance["routed_rank"],
                                     alpha=provenance["routed_alpha"], layer_id=layer_id,
                                     projection_variant="auto", projection_bn=8)
        adapter.finalize()
        before = immutable_snapshot(adapter)
        provenance["immutable_before"] = before
        report["layers"].append(provenance)
        baseline = lambda h, ids, w: old.RoutedLoRA.forward_gpu(adapter, h, ids, w)
        candidate = lambda h, ids, w: new.RoutedLoRA.forward_gpu(adapter, h, ids, w)
        for size in args.sizes:
            report["stage"] = {"operation": "characterize", "layer": layer_id, "rows": size}
            row = {"layer": layer_id, "rows": size, "checks": [], "graphs": [], "timings": []}
            report["cases"].append(row)
            for id_dtype in (torch.int32, torch.int64):
                for weight_dtype in (torch.float32, torch.bfloat16, torch.float16):
                    for workload in ("uniform", "skewed", "padding", "highest", "all_padding"):
                        batch = inputs(size, workload, args.seed + size, id_dtype, weight_dtype)
                        if not tensorcore.eligible(adapter, *batch):
                            raise reference.GateFailure("candidate_not_eligible")
                        comparison = metrics(baseline(*batch), candidate(*batch))
                        all_exact = all_exact and comparison["exact"]
                        row["checks"].append({"ids": str(id_dtype), "weights": str(weight_dtype),
                                              "workload": workload, **comparison})
                    graph = graph_case(baseline, candidate, args, size, id_dtype, weight_dtype)
                    all_exact = all_exact and all(item["comparison"]["exact"] for item in graph["changes"])
                    row["graphs"].append({"ids": str(id_dtype), "weights": str(weight_dtype), **graph})
            for workload in ("uniform", "skewed", "padding"):
                batch = inputs(size, workload, args.seed + size, torch.int32, torch.float32)
                row["timings"].append({"workload": workload, "mode": "eager_auto_vs_tensorcore",
                    **reference.benchmark(lambda: baseline(*batch), lambda: candidate(*batch), args)})
            report["all_exact"] = all_exact
            reference.save_report(args.output, report)
        after = immutable_snapshot(adapter)
        provenance.update(immutable_after=after, immutable=before == after)
        if before != after:
            raise reference.GateFailure("weights_or_adapters_mutated", layer=layer_id)
        del adapter, layer, tensors, before, after
        gc.collect()
        torch.cuda.empty_cache()
    report.update(completed=True, all_exact=all_exact, stage={"operation": "complete"},
                  status="exact" if all_exact else "nonexact_requires_parent_error_budget")
    if args.require_exact and not all_exact:
        raise reference.GateFailure("strict_exact_gate_failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", nargs="+", type=int, choices=range(16, 48), default=[16, 31])
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 4, 16, 64, 129, 1024])
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7379)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats, *args.sizes) < 1 or max(args.sizes) > 1024:
        parser.error("sizes must be 1..1024; timing counts must be positive")
    report = {"completed": False, "status": "not_run", "layers": [], "cases": [],
              "require_exact": args.require_exact, "seed": args.seed,
              "timing_config": {key: getattr(args, key) for key in ("warmup", "iterations", "repeats")}}
    code = 0
    try:
        run(args, report)
    except Exception as exc:
        report["failure"] = reference.failure_metadata(exc)
        report["status"] = "failed"
        code = 1
    finally:
        reference.save_report(args.output, report)
    print(json.dumps({"completed": report["completed"], "status": report["status"],
                      "all_exact": report.get("all_exact"), "output": args.output}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
