#!/usr/bin/env python3
"""Authorized isolated exact/Graph gate for routed immutable-input reuse.

Loads selected real base and adapter tensors, never a model or service. Module-
local switches compare unchanged flag-off implementations with the candidate;
startup environment and live source are never modified. No GPU work without
--authorize-gpu. Timings are optional (--measure), not acceptance evidence alone.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import verify_routed_projection_fast as reference
import verify_routed_decode_fast as decode_gate
from qwen_exo_booster import native_routed_decode_fast as decode
from qwen_exo_booster import native_routed_prefill as prefill
from qwen_exo_booster import native_routed_lora_serving as serving
from qwen_exo_booster import native_routed_input_reuse as reuse


def isolated_variant(source, enabled, finish):
    name = f"qwen_exo_booster._verify_reuse_{Path(source.__file__).stem}_{int(enabled)}_{int(finish)}"
    spec = importlib.util.spec_from_file_location(name, source.__file__)
    if spec is None or spec.loader is None:
        raise reference.GateFailure("reuse_import_spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.native_routed_input_reuse_enabled = lambda: enabled
    if source is decode:
        module.native_routed_finish_fusion_enabled = lambda: finish
    return module


def intermediate_gate(adapter, hidden, ids, weights, grouped):
    """Observe FP32 A, BF16 activation and ordered reduction before cancellation."""
    count, rank = ids.numel(), adapter.rank
    options = dict(num_warps=4, enable_fp_fusion=False, debug=True)
    expected = torch.empty((2, count, rank), dtype=torch.float32, device=hidden.device)
    actual = torch.empty_like(expected)
    pad = torch.full((2, count, adapter.intermediate), float("nan"),
                     dtype=torch.bfloat16, device=hidden.device)
    oracle_pad = torch.full_like(pad, float("nan"))
    if grouped:
        project_a = prefill._grouped_kernels()[4]
        for index, part in enumerate(("gate", "up")):
            project_a[(count,)](
                hidden, ids, adapter.adapters[part + "_a"], expected[index], oracle_pad[index],
                adapter.hidden, rank, adapter.top_k, adapter.experts, True,
                adapter.intermediate, 1 << (adapter.intermediate - 1).bit_length(), **options)
    else:
        decode._gate_up_kernels()[0][(count, 2)](
            hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"],
            expected, adapter.hidden, rank, adapter.top_k, adapter.experts, count, 256, **options)
    reuse._reuse_kernels()[0][(count,)](
        hidden, ids, weights, adapter.adapters["gate_a"], adapter.adapters["up_a"],
        actual, pad, adapter.hidden, rank, adapter.top_k, adapter.experts, count,
        adapter.intermediate, grouped, 1 << (adapter.intermediate - 1).bit_length(), **options)
    result = {"fp32_a": decode_gate.require_exact(expected, actual)}
    if grouped:
        expected_counts = torch.zeros(adapter.experts, dtype=torch.int32, device=hidden.device)
        actual_counts = torch.zeros_like(expected_counts)
        prefill._grouped_kernels()[0][((count + 255) // 256,)](
            ids, expected_counts, count, adapter.experts, num_warps=4)
        reuse._reuse_kernels()[3][((count + 255) // 256,)](
            ids, weights, actual_counts, count, adapter.experts, num_warps=4, debug=True)
        result["route_histogram"] = decode_gate.require_exact(expected_counts, actual_counts)
    if grouped and bool((ids == -1).any()):
        mask = (ids.reshape(-1) == -1)
        result["padding_projection"] = decode_gate.require_exact(oracle_pad[:, mask], pad[:, mask])
    generator = torch.Generator(device="cpu").manual_seed(9187 + hidden.shape[0])
    pair = torch.randn((2, count, adapter.intermediate), generator=generator).bfloat16().to(hidden.device)
    activated = torch.empty_like(pair[0])
    decode._activation_kernel()[((count * adapter.intermediate + 255) // 256,)](
        pair, activated, count * adapter.intermediate, 256, **options)
    result["activation"] = decode_gate.require_exact(F.silu(pair[0]) * pair[1], activated)
    down = torch.randn((count, adapter.hidden), generator=generator).bfloat16().to(hidden.device)
    expected_down, actual_down = torch.empty_like(hidden), torch.empty_like(hidden)
    serving._kernels()[2][((adapter.hidden + 255) // 256, hidden.shape[0])](
        down, ids, weights, expected_down, adapter.hidden, adapter.top_k,
        1 << (adapter.top_k - 1).bit_length(), 256, num_warps=4, enable_fp_fusion=False)
    reuse.reduce_routes_reusing_order(adapter, down, ids, weights, actual_down)
    result["ordered_reduction"] = decode_gate.require_exact(expected_down, actual_down)
    return result


def graph_gate(adapter, args, size, baseline, candidate, id_dtype, weight_dtype):
    hidden, ids, weights = reference.make_inputs(size, "uniform", args.seed + size)
    ids, weights = ids.to(id_dtype), weights.to(weight_dtype)
    reference.require_routes_cpu(ids, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            baseline.forward(adapter, hidden, ids, weights)
            candidate.forward(adapter, hidden, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    old_graph, new_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(old_graph, stream=stream):
        expected = baseline.forward(adapter, hidden, ids, weights)
    with torch.cuda.graph(new_graph, stream=stream):
        actual = candidate.forward(adapter, hidden, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    rows = []
    for number, changed in enumerate(("hidden", "ids", "weights", "all", "padding", "all_padding", "restore")):
        incoming = reference.make_inputs(size, "padding" if changed == "padding" else "skewed",
                                         args.seed + size + number + 100)
        for name, target, value in zip(("hidden", "ids", "weights"), (hidden, ids, weights), incoming):
            if changed in (name, "all", "padding", "restore"):
                target.copy_(value)
        if changed == "weights":
            weights.mul_(2.5)
        if changed == "all_padding":
            ids.fill_(-1)
            weights.zero_()
        reference.require_routes_cpu(ids, weights)
        old_graph.replay()
        new_graph.replay()
        metrics = decode_gate.require_exact(expected, actual)
        decode_gate.require_exact(baseline.forward(adapter, hidden, ids, weights), actual)
        rows.append({"changed": changed, **metrics})
    return rows


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise reference.GateFailure("gpu_not_authorized")
    capability = tuple(map(int, args.expected_capability.split(".")))
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != capability:
        raise reference.GateFailure("expected_gpu_required", expected=list(capability))
    report.update(gpu=torch.cuda.get_device_name(), capability=list(capability), torch=torch.__version__,
                  adapter_sha256=reference.sha256_file(args.adapter),
                  sources={Path(module.__file__).name: reference.sha256_file(module.__file__)
                           for module in (serving, decode, prefill, reuse)},
                  oracle="same-source unchanged flag-off kernels; module-local switches")
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        layer, tensors, provenance = reference.load_layer(args.base_profile, args.adapter, layer_id)
        report["layers"].append(provenance)
        adapter = serving.RoutedLoRA(layer, tensors, rank=provenance["routed_rank"],
                                     alpha=provenance["routed_alpha"], layer_id=layer_id,
                                     projection_variant="auto", projection_bn=8)
        adapter.finalize()
        for size in args.sizes:
            grouped = size >= 64
            source = prefill if grouped else decode
            for finish in ((False,) if grouped else (False, True)):
                baseline, candidate = isolated_variant(source, False, finish), isolated_variant(source, True, finish)
                report["stage"] = {"operation": "exact_gate", "layer": layer_id, "rows": size,
                                   "finish_fusion": finish}
                checks = []
                for id_dtype in (torch.int32, torch.int64):
                    for weight_dtype in (torch.float32, torch.bfloat16, torch.float16):
                        for workload in ("uniform", "skewed", "padding", "highest", "all_padding"):
                            hidden, ids, weights = reference.make_inputs(
                                size, "skewed" if workload in ("highest", "all_padding") else workload,
                                args.seed + size)
                            ids, weights = ids.to(id_dtype), weights.to(weight_dtype)
                            if workload == "highest":
                                ids.fill_(511)
                                weights.mul_(3.25)
                            elif workload == "all_padding":
                                ids.fill_(-1)
                                weights.zero_()
                            reference.require_routes_cpu(ids, weights)
                            metrics = decode_gate.require_exact(baseline.forward(adapter, hidden, ids, weights),
                                                                candidate.forward(adapter, hidden, ids, weights))
                            checks.append({"ids": str(id_dtype), "weights": str(weight_dtype),
                                           "workload": workload, **metrics,
                                           "intermediate": intermediate_gate(adapter, hidden, ids, weights, grouped)})
                        checks.append({"ids": str(id_dtype), "weights": str(weight_dtype),
                                       "graph": graph_gate(adapter, args, size, baseline, candidate,
                                                           id_dtype, weight_dtype)})
                row = {"layer": layer_id, "rows": size, "finish_fusion": finish, "checks": checks}
                if args.measure:
                    oracle = SimpleNamespace(forward_gpu=lambda h, ids, w: baseline.forward(adapter, h, ids, w))
                    target = SimpleNamespace(forward_gpu=lambda h, ids, w: candidate.forward(adapter, h, ids, w))
                    row["measurements"] = [reference.measure_case(oracle, target, args, size, workload)
                                           for workload in ("uniform", "skewed")]
                report["cases"].append(row)
                reference.save_report(args.output, report)
        del adapter, layer, tensors
        gc.collect()
        torch.cuda.empty_cache()
    report.update(passed=True, stage={"operation": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-gpu", action="store_true")
    parser.add_argument("--expected-capability", choices=("12.0", "12.1"), default="12.1")
    parser.add_argument("--base-profile", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[16, 31])
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[1, 4, 5, 8, 16, 32, 40, 64, 65, 128, 129, 1024])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7379)
    args = parser.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        parser.error("warmup, iterations and repeats must be positive")
    if any(not (1 <= size <= 40 or 64 <= size <= 1024) for size in args.sizes):
        parser.error("sizes must belong to the existing decode or grouped-prefill ranges")
    report = {"passed": False, "layers": [], "cases": []}
    try:
        run(args, report)
    except reference.GateFailure as exc:
        report["failure"] = {"code": exc.code, **exc.metadata}
        raise
    except Exception as exc:
        report["failure"] = reference.failure_metadata(exc)
        raise
    finally:
        reference.save_report(args.output, report)


if __name__ == "__main__":
    main()
