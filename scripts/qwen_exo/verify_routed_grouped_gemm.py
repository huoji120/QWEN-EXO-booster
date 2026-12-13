#!/usr/bin/env python3
"""Authorized SM120/SM121 actual-weight grouped-prefill component acceptance.

Fixed numerical limits are relative L2 <= .003 and max error/reference max <=
.02, with finite outputs and bitwise own-eager/changed-input CUDA-graph replay.
This is NOT full-model quality or deployment acceptance. No environment, service,
weights or adapter files are modified. Timings include the entire routed forward
(planning, A/B LoRA, gate/up, SiLU, down and ordered reduction), with B/C/B runs.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path

import torch

import verify_gb10_grouped_gemm as support
import verify_routed_projection_fast as reference
from verify_routed_decode_fast import require_exact
from verify_routed_tensorcore import immutable_snapshot, metrics
from qwen_exo_booster import native_routed_grouped_gemm as grouped
from qwen_exo_booster import native_routed_lora_serving as serving
from qwen_exo_booster import native_routed_prefill as prefill
from qwen_exo_booster import native_routed_decode_fast as decode
from qwen_exo_booster import sm121_candidates as switches

RELATIVE_L2_LIMIT = .003
MAX_NORMALIZED_LIMIT = .02
BOUNDARY_COUNTS = (7, 8, 9, 15, 16, 17, 31, 32, 33)


def require_budget(expected, actual, *, require_bitwise=False):
    result = metrics(expected, actual)
    relative, maximum = result["relative_l2"], result["max_abs_over_reference_max"]
    if (relative is None or maximum is None or relative > RELATIVE_L2_LIMIT
            or maximum > MAX_NORMALIZED_LIMIT):
        raise reference.GateFailure("grouped_numerical_budget_failed", **result)
    if require_bitwise:
        require_exact(expected, actual)
    return result


def inputs(size, workload, seed, id_dtype, weight_dtype, bin_count=None):
    base_workload = "uniform" if workload in ("highest", "scaled") else workload
    hidden, ids, weights = support.inputs(size, base_workload, seed, id_dtype, weight_dtype, bin_count)
    if workload == "highest":
        ids.fill_(511)
        weights.mul_(3.25)
    elif workload == "scaled":
        hidden.mul_(.125)
        weights.mul_(8.)
    support.validate_inputs((hidden, ids, weights))
    return hidden, ids, weights


def check_plan(plan, ids):
    result = support.check_plan(plan, ids)
    counts, offsets, routes = (tensor.detach().cpu().long() for tensor in plan)
    flat = ids.detach().cpu().long().reshape(-1)
    for expert in range(reference.EXPERTS):
        start, count = int(offsets[expert]), int(counts[expert])
        if not torch.equal(routes[start:start + count], torch.nonzero(flat == expert).reshape(-1)):
            raise reference.GateFailure("planner_original_slot_order_changed", expert=expert)
    result["original_slot_order_exact"] = True
    return result


def comparison(baseline, candidate, batch, args, eligible):
    expected, actual = baseline(*batch), candidate(*batch)
    result = require_budget(expected, actual, require_bitwise=args.require_exact or not eligible)
    support.check_padding(expected, batch[1])
    support.check_padding(actual, batch[1])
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
    with support.observe_dispatch() as calls:
        with torch.cuda.graph(new_graph, stream=stream):
            actual = candidate(*buffers)
    if len(calls) != int(eligible):
        raise reference.GateFailure("graph_candidate_dispatch_mismatch")
    plan_graph = torch.cuda.CUDAGraph() if eligible else None
    if eligible:
        with torch.cuda.graph(plan_graph, stream=stream):
            plan = grouped.plan_routes(adapter, *buffers)
    torch.cuda.current_stream().wait_stream(stream)
    changes = [(name, None) for name in ("hidden", "ids", "weights")]
    changes += [("bin_crossing", count) for count in BOUNDARY_COUNTS]
    changes += [(name, None) for name in ("duplicate_padding", "highest", "slot_reverse",
                                         "token_reverse", "all_padding", "scaled", "skewed", "uniform")]
    rows = []
    for number, (changed, count) in enumerate(changes):
        if changed == "slot_reverse":
            source = buffers[0], buffers[1].flip(1), buffers[2].flip(1)
        elif changed == "token_reverse":
            source = tuple(value.flip(0) for value in buffers)
        else:
            workload = "uniform" if changed in ("hidden", "ids", "weights") else changed
            source = inputs(size, workload, args.seed + size + 101 + number,
                            id_dtype, weight_dtype, count)
        for name, target, value in zip(("hidden", "ids", "weights"), buffers, source):
            if changed not in ("hidden", "ids", "weights") or changed == name:
                target.copy_(value)
        support.validate_inputs(buffers)
        old_graph.replay()
        new_graph.replay()
        row = {"changed": changed, "expert511_real_route_count": count,
               "baseline_own_eager_exact": require_exact(baseline(*buffers), expected),
               "candidate_own_eager_exact": require_exact(candidate(*buffers), actual),
               "comparison": require_budget(expected, actual,
                   require_bitwise=args.require_exact or not eligible),
               "occupancy": support.occupancy(buffers[1])}
        support.check_padding(expected, buffers[1])
        support.check_padding(actual, buffers[1])
        if eligible:
            plan_graph.replay()
            row["plan"] = check_plan(plan, buffers[1])
        if count is not None and row["occupancy"]["real_routes_per_expert"][511] != count:
            raise reference.GateFailure("boundary_fixture_invalid")
        rows.append(row)
    timings = []
    for workload in ("uniform", "skewed"):
        for target, value in zip(buffers, inputs(size, workload, args.seed + size, id_dtype, weight_dtype)):
            target.copy_(value)
        old_graph.replay()
        new_graph.replay()
        require_exact(baseline(*buffers), expected)
        require_exact(candidate(*buffers), actual)
        require_budget(expected, actual, require_bitwise=args.require_exact or not eligible)
        timings.append({"workload": workload, "occupancy": support.occupancy(buffers[1]),
                        **support.timing(old_graph.replay, new_graph.replay, args)})
    return {"eligible": eligible, "capture_dispatch_calls": len(calls), "changes": rows,
            "timings": timings}


def scale_case(adapter, old, new, args):
    """Exercise independent globals on private copies, never mutate loaded weights."""
    altered = copy.copy(adapter)
    altered.gs13 = adapter.gs13.clone()
    altered.gs2 = adapter.gs2.clone()
    if adapter.gs_width != 2:
        raise reference.GateFailure("actual_checkpoint_independent_gate_up_scales_required")
    altered.gs13[:, adapter.gate_scale].mul_(.75)
    altered.gs13[:, 1 - adapter.gate_scale].mul_(1.25)
    altered.gs2.mul_(.875)
    baseline = lambda h, ids, w: old.RoutedLoRA.forward_gpu(altered, h, ids, w)
    candidate = lambda h, ids, w: new.RoutedLoRA.forward_gpu(altered, h, ids, w)
    batch = inputs(64, "highest", args.seed, torch.int32, torch.float32)
    return {"synthetic_global_scale_multipliers": {"gate": .75, "up": 1.25, "down": .875},
            "comparison": comparison(baseline, candidate, batch, args, True),
            "graph": graph_case(altered, baseline, candidate, args, 64, torch.int32, torch.float32)}


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    if not torch.cuda.is_available():
        raise reference.GateFailure("cuda_required")
    capability = torch.cuda.get_device_capability()
    if capability not in ((12, 0), (12, 1)):
        raise reference.GateFailure("sm120_or_sm121_required")
    # Freeze the oracle independently of ambient startup flags, without altering
    # os.environ or production. Input-reuse is a separate, unaccepted experiment.
    switches.native_routed_input_reuse_enabled = lambda: False
    prefill.native_routed_input_reuse_enabled = lambda: False
    decode.native_routed_input_reuse_enabled = lambda: False
    decode.native_routed_finish_fusion_enabled = lambda: False
    report.update(gpu=torch.cuda.get_device_name(), capability=list(capability), torch=torch.__version__,
        adapter_sha256=reference.sha256_file(args.adapter),
        sources={Path(module.__file__).name: reference.sha256_file(module.__file__)
                 for module in (serving, grouped, prefill, decode, switches, support, reference)},
        verifier_sha256=reference.sha256_file(__file__),
        oracle="same-source original AUTO; grouped, tensorcore, input-reuse and finish-fusion disabled",
        router_inputs="synthetic; actual raw NVFP4 and full metadata-validated LoRA",
        numerical_limits={"relative_l2": RELATIVE_L2_LIMIT, "max_abs_over_reference_max": MAX_NORMALIZED_LIMIT},
        summation_order_changed=True, default_off=True, tf32_used=False,
        full_model_acceptance=False)
    old, new = support.isolated_serving(False), support.isolated_serving(True)
    all_exact = True
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        reference.save_report(args.output, report)
        layer, tensors, provenance = reference.load_layer(args.base_profile, args.adapter, layer_id)
        adapter = serving.RoutedLoRA(layer, tensors, rank=provenance["routed_rank"],
            alpha=provenance["routed_alpha"], layer_id=layer_id, projection_variant="auto", projection_bn=8)
        adapter.finalize()
        before = immutable_snapshot(adapter)
        provenance["immutable_before"] = before
        report["layers"].append(provenance)
        baseline = lambda h, ids, w: old.RoutedLoRA.forward_gpu(adapter, h, ids, w)
        candidate = lambda h, ids, w: new.RoutedLoRA.forward_gpu(adapter, h, ids, w)
        for size in args.sizes:
            report["stage"] = {"operation": "component_gate", "layer": layer_id, "rows": size}
            row = {"layer": layer_id, "rows": size, "checks": [], "graphs": [], "timings": []}
            report["cases"].append(row)
            for id_dtype in (torch.int32, torch.int64):
                for weight_dtype in (torch.float32, torch.bfloat16, torch.float16):
                    for workload in ("uniform", "skewed", "duplicate_padding", "highest", "all_padding", "scaled"):
                        batch = inputs(size, workload, args.seed + size, id_dtype, weight_dtype)
                        eligible = grouped.eligible(adapter, *batch)
                        if eligible != (64 <= size <= 1024):
                            raise reference.GateFailure("candidate_eligibility_mismatch", rows=size)
                        with support.observe_dispatch() as calls:
                            result = comparison(baseline, candidate, batch, args, eligible)
                        if len(calls) != int(eligible):
                            raise reference.GateFailure("eager_candidate_dispatch_mismatch")
                        check = {"ids": str(id_dtype), "weights": str(weight_dtype), "workload": workload,
                                 "eligible": eligible, "comparison": result, "occupancy": support.occupancy(batch[1])}
                        if eligible:
                            check["plan"] = check_plan(grouped.plan_routes(adapter, *batch), batch[1])
                        all_exact &= result["exact"]
                        row["checks"].append(check)
                    graph = graph_case(adapter, baseline, candidate, args, size, id_dtype, weight_dtype)
                    all_exact &= all(change["comparison"]["exact"] for change in graph["changes"])
                    row["graphs"].append({"ids": str(id_dtype), "weights": str(weight_dtype), **graph})
                    reference.save_report(args.output, report)
            for workload in ("uniform", "skewed"):
                batch = inputs(size, workload, args.seed + size, torch.int32, torch.float32)
                row["timings"].append({"workload": workload, "mode": "eager_full_forward",
                    "occupancy": support.occupancy(batch[1]),
                    **support.timing(lambda: baseline(*batch), lambda: candidate(*batch), args)})
        provenance["independent_scale_case"] = scale_case(adapter, old, new, args)
        scale = provenance["independent_scale_case"]
        all_exact &= scale["comparison"]["exact"] and all(
            change["comparison"]["exact"] for change in scale["graph"]["changes"])
        after = immutable_snapshot(adapter)
        provenance.update(immutable_after=after, immutable=before == after)
        if before != after:
            raise reference.GateFailure("weights_or_adapters_mutated", layer=layer_id)
        report["all_exact"] = all_exact
        reference.save_report(args.output, report)
        del adapter, layer, tensors, before, after
        gc.collect()
        torch.cuda.empty_cache()
    report.update(completed=True, status="component_gate_passed", all_exact=all_exact,
                  stage={"operation": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", nargs="+", type=int, choices=range(16, 48), default=[16, 31, 47])
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256, 512, 1024])
    parser.add_argument("--require-exact", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7379)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1 or any(n < 4 or n > 1025 for n in args.sizes):
        parser.error("sizes must be 4..1025; timing counts must be positive")
    report = {"completed": False, "status": "not_run", "layers": [], "cases": [],
              "require_exact": args.require_exact, "seed": args.seed,
              "requested_layers": args.layers, "requested_sizes": args.sizes,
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
