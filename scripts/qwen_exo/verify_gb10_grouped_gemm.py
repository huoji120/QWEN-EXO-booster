#!/usr/bin/env python3
"""Isolated actual-checkpoint grouped-GEMM characterization; never deploys.

Requires --authorize-gpu in an authorized SM121 window. Uses the original AUTO
full routed forward, not a weakened projection oracle. Synthetic router inputs
are labeled explicitly; base NVFP4 weights and rank4 LoRA come from the supplied
checkpoint. Exit zero means characterization completed, NOT numerical acceptance
or model throughput. No error budget is invented; --require-exact is optional.
Candidate startup use: QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM=1 (default off).
This gate pins isolated serving getters instead of changing that environment.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

import torch

import verify_routed_projection_fast as reference
from verify_routed_decode_fast import require_exact
from verify_routed_tensorcore import immutable_snapshot, metrics
from qwen_exo_booster import native_routed_lora_serving as serving
from qwen_exo_booster import native_routed_grouped_gemm as grouped
from qwen_exo_booster import native_routed_prefill as prefill
from qwen_exo_booster import native_routed_decode_fast as decode
from qwen_exo_booster import sm121_candidates as switches


def isolated_serving(enabled):
    name = f"qwen_exo_booster._verify_grouped_gemm_{int(enabled)}"
    spec = importlib.util.spec_from_file_location(name, serving.__file__)
    if spec is None or spec.loader is None:
        raise reference.GateFailure("grouped_import_spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.native_routed_grouped_gemm_enabled = lambda: enabled
    module.native_routed_tensorcore_enabled = lambda: False
    return module


@contextmanager
def observe_dispatch():
    original, calls = grouped.forward, []

    def observed(adapter, hidden, ids, weights):
        calls.append(hidden.shape[0])
        return original(adapter, hidden, ids, weights)

    grouped.forward = observed
    try:
        yield calls
    finally:
        grouped.forward = original


def fingerprint(tensor):
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def occupancy(ids):
    """Count real routes AND distinct tokens; duplicates never inflate tokens."""
    host = ids.detach().cpu().long()
    valid = host >= 0
    counts = torch.bincount(host[valid], minlength=reference.EXPERTS)
    presence = torch.zeros((host.shape[0], reference.EXPERTS), dtype=torch.bool)
    token = torch.arange(host.shape[0])[:, None].expand_as(host)
    presence[token[valid], host[valid]] = True
    tokens = presence.sum(0)
    return {"valid_routes": int(counts.sum()), "padding_routes": int((~valid).sum()),
            "active_experts": int((counts > 0).sum()),
            "real_routes_per_expert": counts.tolist(),
            "real_tokens_per_expert": tokens.tolist(),
            "duplicate_routes": int(counts.sum() - tokens.sum()),
            "real_tokens_active_median": statistics.median(tokens[tokens > 0].tolist())
                if bool((tokens > 0).any()) else 0,
            "full_16_route_bins": int((counts // grouped.GROUP_M).sum()),
            "tail_route_histogram": torch.bincount(counts % grouped.GROUP_M,
                                                   minlength=grouped.GROUP_M).tolist()}


def inputs(size, workload, seed, id_dtype, weight_dtype, bin_count=None):
    hidden, ids, weights = reference.make_inputs(size, "uniform", seed, device="cpu")
    if workload == "skewed":
        # Unique top10 from a hot set of 16, unlike the explicit duplicate test.
        ids = (ids[:, :1] + torch.arange(reference.TOP_K)) % 16
    elif workload == "duplicate_padding":
        ids[:, :2] = 511
        ids[:, -2:] = -1
        ids[-1] = -1
    elif workload == "all_padding":
        ids.fill_(-1)
    elif workload == "bin_crossing":
        ids.remainder_(511)
        ids.reshape(-1)[:bin_count] = 511
    elif workload != "uniform":
        raise reference.GateFailure("unknown_workload")
    weights.masked_fill_(ids == -1, 0.)
    weights /= weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    if workload == "duplicate_padding":
        weights.mul_(2.5)  # Do not accidentally assume normalized router weights.
    result = hidden.cuda(), ids.to(device="cuda", dtype=id_dtype), weights.to(device="cuda", dtype=weight_dtype)
    validate_inputs(result)
    return result


def validate_inputs(batch):
    reference.require_routes_cpu(batch[1], batch[2])
    if not bool(torch.isfinite(batch[0]).all()):
        raise reference.GateFailure("input_nonfinite")


def check_plan(plan, ids):
    counts, offsets, routes = (tensor.detach().cpu().long().reshape(-1) for tensor in plan)
    host = ids.detach().cpu().long().reshape(-1)
    expected = torch.bincount(host[host >= 0], minlength=reference.EXPERTS)
    if counts.numel() != reference.EXPERTS or not torch.equal(counts, expected):
        raise reference.GateFailure("planner_real_count_mismatch")
    if offsets.numel() < reference.EXPERTS:
        raise reference.GateFailure("planner_offsets_too_short")
    cursor, seen = 0, []
    for expert, count in enumerate(expected.tolist()):
        if offsets[expert] != cursor:
            raise reference.GateFailure("planner_offset_mismatch", expert=expert)
        padded = ((count + grouped.GROUP_M - 1) // grouped.GROUP_M) * grouped.GROUP_M
        if cursor + padded > routes.numel():
            raise reference.GateFailure("planner_capacity_overflow", expert=expert)
        segment = routes[cursor:cursor + count]
        expected_slots = torch.nonzero(host == expert).reshape(-1)
        if not torch.equal(segment.sort().values, expected_slots):
            raise reference.GateFailure("planner_scatter_slots_mismatch", expert=expert)
        if not bool((routes[cursor + count:cursor + padded] == -1).all()):
            raise reference.GateFailure("planner_padding_not_minus_one", expert=expert)
        seen.extend(segment.tolist())
        cursor += padded
    if sorted(seen) != torch.nonzero(host >= 0).reshape(-1).tolist():
        raise reference.GateFailure("planner_route_loss_or_duplication")
    return {"counts_exact": True, "scatter_original_slots_exact": True,
            "padding_exact": True, "used_padded_rows": cursor,
            "allocated_route_slots": routes.numel()}


def check_padding(output, ids):
    masked = (ids == -1).all(-1)
    if bool(masked.any()) and bool(torch.count_nonzero(output[masked])):
        raise reference.GateFailure("padding_output_nonzero")


def comparison(baseline, candidate, batch):
    expected, actual = baseline(*batch), candidate(*batch)
    result = metrics(expected, actual)
    check_padding(expected, batch[1])
    check_padding(actual, batch[1])
    return result


def timing(baseline, candidate, args):
    result = reference.benchmark(baseline, candidate, args)
    samples = result["baseline_before_us"] + result["candidate_us"] + result["baseline_after_us"]
    if not all(math.isfinite(value) and value > 0 for value in samples):
        raise reference.GateFailure("nonfinite_or_nonpositive_event_timing")
    result.update(baseline_before_median_us=statistics.median(result["baseline_before_us"]),
                  baseline_after_median_us=statistics.median(result["baseline_after_us"]),
                  includes_route_planning=True, unit="microseconds_per_full_forward")
    return result


def graph_case(adapter, baseline, candidate, args, size, id_dtype, weight_dtype):
    buffers = inputs(size, "uniform", args.seed + size, id_dtype, weight_dtype)
    eligible = grouped.eligible(adapter, *buffers)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            baseline(*buffers)
            candidate(*buffers)
            if eligible:
                grouped.plan_routes(adapter, *buffers)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    old_graph, new_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(old_graph, stream=stream):
        expected = baseline(*buffers)
    with observe_dispatch() as calls:
        with torch.cuda.graph(new_graph, stream=stream):
            actual = candidate(*buffers)
    if len(calls) != int(eligible):
        raise reference.GateFailure("graph_candidate_dispatch_mismatch")
    plan_graph = torch.cuda.CUDAGraph() if eligible else None
    if eligible:
        with torch.cuda.graph(plan_graph, stream=stream):
            plan = grouped.plan_routes(adapter, *buffers)
    torch.cuda.current_stream().wait_stream(stream)
    rows = []
    changes = [("hidden", None), ("weights", None), ("ids", None)]
    changes += [("bin_crossing", n) for n in (7, 8, 15, 16, 17, 31, 32, 33)]
    changes += [(name, None) for name in ("duplicate_padding", "slot_reverse", "token_reverse",
                                        "all_padding", "skewed", "uniform")]
    for number, (changed, count) in enumerate(changes):
        if changed == "slot_reverse":
            source = buffers[0], buffers[1].flip(1), buffers[2].flip(1)
        elif changed == "token_reverse":
            source = tuple(value.flip(0) for value in buffers)
        else:
            source = inputs(size, "uniform" if changed in ("hidden", "weights", "ids") else changed,
                            args.seed + size + number + 101, id_dtype, weight_dtype, count)
        for name, target, value in zip(("hidden", "ids", "weights"), buffers, source):
            if changed not in ("hidden", "weights", "ids") or changed == name:
                target.copy_(value)
        validate_inputs(buffers)
        old_graph.replay()
        new_graph.replay()
        row = {"changed": changed, "expert511_real_route_count": count,
               "baseline_own_eager_exact": require_exact(baseline(*buffers), expected),
               "candidate_own_eager_exact": require_exact(candidate(*buffers), actual),
               "comparison": metrics(expected, actual), "occupancy": occupancy(buffers[1]),
               "ids_sha256": fingerprint(buffers[1]), "weights_sha256": fingerprint(buffers[2])}
        check_padding(expected, buffers[1])
        check_padding(actual, buffers[1])
        if eligible:
            plan_graph.replay()
            row["plan"] = check_plan(plan, buffers[1])
            if count is not None and row["occupancy"]["real_routes_per_expert"][511] != count:
                raise reference.GateFailure("bin_crossing_fixture_mismatch")
        rows.append(row)
    timings = []
    for workload in ("uniform", "skewed"):
        for target, value in zip(buffers, inputs(size, workload, args.seed + size, id_dtype, weight_dtype)):
            target.copy_(value)
        old_graph.replay()
        new_graph.replay()
        require_exact(baseline(*buffers), expected)
        require_exact(candidate(*buffers), actual)
        timings.append({"workload": workload, "occupancy": occupancy(buffers[1]),
                        **timing(old_graph.replay, new_graph.replay, args)})
    return {"capture_dispatch_calls": len(calls), "eligible": eligible,
            "python_hook_observes_capture_not_replay": True, "changes": rows, "timings": timings}


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise reference.GateFailure("sm121_required")
    report.update(gpu=torch.cuda.get_device_name(), capability=[12, 1], torch=torch.__version__,
                  adapter_sha256=reference.sha256_file(args.adapter),
                  sources={Path(module.__file__).name: reference.sha256_file(module.__file__)
                           for module in (serving, grouped, prefill, decode, switches)},
                  oracle="same-source full AUTO, grouped-GEMM and per-route tensorcore disabled",
                  candidate="same-source full AUTO, only grouped-GEMM getter enabled",
                  router_inputs="synthetic uniform/hot16; not captured model routing",
                  numerical_acceptance="not_assigned", summation_order_changed=True,
                  startup_flag="QWEN_EXO_NATIVE_ROUTED_GROUPED_GEMM=1",
                  default_off=True, tf32_used=False)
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
                    for workload in ("uniform", "skewed", "duplicate_padding", "all_padding"):
                        batch = inputs(size, workload, args.seed + size, id_dtype, weight_dtype)
                        eligible = grouped.eligible(adapter, *batch)
                        if eligible != (64 <= size <= 1024):
                            raise reference.GateFailure("candidate_eligibility_mismatch", rows=size)
                        with observe_dispatch() as calls:
                            result = comparison(baseline, candidate, batch)
                        if len(calls) != int(eligible):
                            raise reference.GateFailure("eager_candidate_dispatch_mismatch")
                        check = {"ids": str(id_dtype), "weights": str(weight_dtype),
                                 "workload": workload, "eligible": eligible,
                                 "tested_use": bool(calls), "fallback_tested": not eligible,
                                 "comparison": result, "occupancy": occupancy(batch[1])}
                        if eligible:
                            check["plan"] = check_plan(grouped.plan_routes(adapter, *batch), batch[1])
                        all_exact &= result["exact"]
                        row["checks"].append(check)
                    graph = graph_case(adapter, baseline, candidate, args, size, id_dtype, weight_dtype)
                    all_exact &= all(change["comparison"]["exact"] for change in graph["changes"])
                    row["graphs"].append({"ids": str(id_dtype), "weights": str(weight_dtype), **graph})
            for workload in ("uniform", "skewed"):
                batch = inputs(size, workload, args.seed + size, torch.int32, torch.float32)
                row["timings"].append({"workload": workload, "mode": "eager_full_forward",
                    "occupancy": occupancy(batch[1]),
                    **timing(lambda: baseline(*batch), lambda: candidate(*batch), args)})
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
    parser.add_argument("--sizes", nargs="+", type=int, default=[4, 16, 64, 256, 1024])
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7379)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1 or any(n < 4 or n > 1024 for n in args.sizes):
        parser.error("sizes must be 4..1024; timing counts must be positive")
    report = {"completed": False, "status": "not_run", "layers": [], "cases": [],
              "require_exact": args.require_exact, "seed": args.seed,
              "timing_config": {key: getattr(args, key) for key in ("warmup", "iterations", "repeats")}}
    code = 0
    try:
        run(args, report)
    except Exception as exc:
        report.update(failure=reference.failure_metadata(exc), status="failed")
        code = 1
    finally:
        reference.save_report(args.output, report)
    print(json.dumps({"completed": report["completed"], "status": report["status"],
                      "all_exact": report.get("all_exact"), "output": args.output}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
