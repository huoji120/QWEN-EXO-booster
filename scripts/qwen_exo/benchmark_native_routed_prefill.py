#!/usr/bin/env python3
"""Full-forward grouped-prefill gate against a frozen 095b routed module.

Run only in an explicitly authorized GPU window. No service operations, model
startup, dataset access, or training. Actual base/7183 adapter paths are explicit;
--synthetic instead constructs all 512 resident experts with nonzero adapters.
Every candidate result must match the frozen full forward with zero tolerance.
The report separates first-use compilation, eager CUDA-event timing, captured
replay timing, and changed-input/route graph checks. Timing includes planning,
all three LoRA projections, activation and ordered route reduction, not a kernel
microbenchmark. Example (paths supplied by the integration owner):

  PYTHONPATH=python python scripts/qwen_exo/benchmark_native_routed_prefill.py \
    --baseline-source /frozen/native_routed_lora_serving.py \
    --base-profile /model --adapter /checkpoint/adapter.safetensors \
    --layers 16 31 --sizes 64 128 512 1024 --output /bench/prefill.json

Small M eligibility is correctness eligibility, not a speedup claim. Compiled
Triton layout changes can fail exactness even with identical source trees.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch

import verify_routed_projection_fast as support
from qwen_exo_booster import native_routed_prefill as candidate
from qwen_exo_booster import native_routed_lora_serving as shared


BASELINE_SHA = "095b6e4a46d56151dca4baea6868acc81aea80a45f0a51948ae43f809881e0bb"
SIZES = (9, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025)


def frozen_module(path, expected_hash):
    path = Path(path).resolve(strict=True)
    actual = support.sha256_file(path)
    if actual != expected_hash:
        raise support.GateFailure("frozen_baseline_hash_mismatch", actual=actual)
    if path == Path(shared.__file__).resolve():
        raise support.GateFailure("baseline_is_live_module")
    spec = importlib.util.spec_from_file_location("_grouped_prefill_frozen_baseline", path)
    if spec is None or spec.loader is None:
        raise support.GateFailure("baseline_import_spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_layer(seed):
    """Same production dimensions and all experts; no weight-format shortcut."""
    e, h, i, r = support.EXPERTS, support.HIDDEN, support.INTERMEDIATE, 4
    generator = torch.Generator(device="cuda").manual_seed(seed)
    layer = torch.nn.Module()
    layer.moe_tp_size = layer.moe_ep_size = 1
    layer.num_experts = layer.num_local_experts = e
    layer.top_k = support.TOP_K
    layer.quant_method = SimpleNamespace(load_up_proj_weight_first=False)
    layer.use_flashinfer_trtllm_moe = False
    layer.moe_runner_config = SimpleNamespace(is_gated=True, activation="silu",
        apply_router_weight_on_input=False, num_fused_shared_experts=0)
    layer.w13_weight = torch.randint(256, (e, 2*i, h//2), dtype=torch.uint8,
                                    device="cuda", generator=generator)
    layer.w2_weight = torch.randint(256, (e, h, i//2), dtype=torch.uint8,
                                   device="cuda", generator=generator)
    layer.w13_weight_scale = torch.full((e, 2*i, h//16), 0.5, device="cuda").to(torch.float8_e4m3fn)
    layer.w2_weight_scale = torch.full((e, h, i//16), 0.5, device="cuda").to(torch.float8_e4m3fn)
    layer.w13_weight_scale_2 = torch.full((e, 2), 0.03125, device="cuda")
    layer.w2_weight_scale_2 = torch.full((e,), 0.03125, device="cuda")
    tensors = {}
    for expert in range(e):
        tensors[expert] = {}
        for part, n, k in (("gate", i, h), ("up", i, h), ("down", h, i)):
            tensors[expert][part + "_a"] = torch.randn((r, k), device="cuda", generator=generator) * 0.002
            tensors[expert][part + "_b"] = torch.randn((n, r), device="cuda", generator=generator) * 0.002
    return layer, tensors, {"synthetic": True, "seed": seed, "experts": e,
                            "routed_rank": r, "routed_alpha": 2. * r, "routed_blocks": 1}


def inputs(size, workload, seed, id_dtype, weight_dtype):
    base_workload = workload if workload in ("uniform", "skewed", "padding") else "uniform"
    hidden, ids, weights = support.make_inputs(size, base_workload, seed)
    ids = ids.to(id_dtype)
    weights = weights.to(weight_dtype)
    if workload == "all_padding":
        ids.fill_(-1)
        weights.zero_()
    elif workload == "expert511":
        ids.fill_(support.EXPERTS - 1)
    support.require_routes_cpu(ids, weights)
    return hidden, ids, weights


def timed(function, repeats, iterations):
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def capture(function):
    # Both baseline and candidate get equivalent warmup and capture treatment.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        function()
        function()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = function()
    return graph, output


def compare(expected, actual):
    return support.assert_numerics(expected, actual)


def run_case(adapter, size, workload, seed, id_dtype, weight_dtype, args):
    static = inputs(size, workload, seed, id_dtype, weight_dtype)
    oracle = lambda: adapter.forward_gpu(*static)
    grouped = lambda: candidate.forward(adapter, *static)
    if not candidate.eligible(adapter, *static):
        raise support.GateFailure("unexpected_prefill_ineligible", size=size)
    row = {"size": size, "workload": workload, "id_dtype": str(id_dtype),
           "weight_dtype": str(weight_dtype)}
    torch.cuda.synchronize()
    started = time.perf_counter()
    expected = oracle()
    torch.cuda.synchronize()
    row["baseline_first_use_seconds"] = time.perf_counter() - started
    started = time.perf_counter()
    actual = grouped()
    torch.cuda.synchronize()
    row["candidate_first_use_seconds"] = time.perf_counter() - started
    row["eager_exact"] = compare(expected, actual)
    # Warmup is outside CUDA-event samples. First-use may include compilation.
    oracle()
    grouped()
    torch.cuda.synchronize()
    row["eager_baseline_before"] = timed(oracle, args.repeats, args.iterations)
    row["eager_candidate"] = timed(grouped, args.repeats, args.iterations)
    row["eager_baseline_after"] = timed(oracle, args.repeats, args.iterations)
    baseline_graph, baseline_output = capture(oracle)
    grouped_graph, grouped_output = capture(grouped)
    baseline_graph.replay()
    grouped_graph.replay()
    row["graph_exact"] = compare(baseline_output, grouped_output)
    row["graph_baseline_before"] = timed(baseline_graph.replay, args.repeats, args.iterations)
    row["graph_candidate"] = timed(grouped_graph.replay, args.repeats, args.iterations)
    row["graph_baseline_after"] = timed(baseline_graph.replay, args.repeats, args.iterations)
    row["mutations"] = []
    # Mutate the actual captured buffers, including route occupancy and the
    # number of nonempty tiles. No recapture and no cached Python route plan.
    for number, changed_workload in enumerate(("skewed", "padding", "all_padding", "expert511", "uniform")):
        changed = inputs(size, changed_workload, seed + 101 + number, id_dtype, weight_dtype)
        for target, source in zip(static, changed):
            target.copy_(source)
        support.require_routes_cpu(static[1], static[2])
        baseline_graph.replay()
        grouped_graph.replay()
        row["mutations"].append({"workload": changed_workload,
                                 **compare(baseline_output, grouped_output)})
    for mode in ("eager", "graph"):
        baseline_ms = statistics.median((row[f"{mode}_baseline_before"]["median_ms"],
                                         row[f"{mode}_baseline_after"]["median_ms"]))
        row[f"{mode}_speedup"] = baseline_ms / row[f"{mode}_candidate"]["median_ms"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-source", required=True)
    parser.add_argument("--baseline-sha256", default=BASELINE_SHA)
    parser.add_argument("--base-profile")
    parser.add_argument("--adapter")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--layers", type=int, nargs="+", default=[16, 31])
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--workloads", nargs="+", choices=("uniform", "skewed", "padding"),
                        default=["uniform", "skewed", "padding"])
    parser.add_argument("--id-dtypes", nargs="+", choices=("int32", "int64"), default=["int32", "int64"])
    parser.add_argument("--weight-dtypes", nargs="+", choices=("float32", "bfloat16", "float16"), default=["float32"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7183)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.synthetic:
        if args.base_profile or args.adapter:
            parser.error("--synthetic cannot be combined with checkpoint paths")
    elif not (args.base_profile and args.adapter):
        parser.error("provide both --base-profile and --adapter, or --synthetic")
    if min(args.sizes) < 9 or args.repeats < 1 or args.iterations < 1:
        parser.error("sizes must be >=9 and timing counts positive")
    report = {"status": "running", "cases": [], "source": {
        "baseline": str(Path(args.baseline_source).resolve()),
        "baseline_sha256": support.sha256_file(args.baseline_source),
        "candidate": str(Path(candidate.__file__).resolve()),
        "candidate_sha256": support.sha256_file(candidate.__file__),
        "shared_sha256": support.sha256_file(shared.__file__),
        "loader_sha256": support.sha256_file(support.__file__),
    }, "configuration": vars(args), "precision": "raw NVFP4 / BF16 boundaries / FP32 BK256 / no MMA"}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        baseline = frozen_module(args.baseline_source, args.baseline_sha256)
        report["gpu"] = torch.cuda.get_device_name()
        report["torch"] = torch.__version__
        if args.adapter:
            report["adapter_sha256"] = support.sha256_file(args.adapter)
        with torch.inference_mode():
            for layer_id in args.layers:
                if args.synthetic:
                    layer, tensors, provenance = synthetic_layer(args.seed + layer_id)
                else:
                    layer, tensors, provenance = support.load_layer(args.base_profile, args.adapter, layer_id)
                adapter = baseline.RoutedLoRA(layer, tensors, rank=provenance["routed_rank"],
                    alpha=provenance["routed_alpha"], layer_id=layer_id, projection_variant="auto")
                adapter.finalize()
                del tensors
                for size in args.sizes:
                    for workload in args.workloads:
                        for id_name in args.id_dtypes:
                            for weight_name in args.weight_dtypes:
                                report["active_case"] = {"layer": layer_id, "size": size,
                                    "workload": workload, "id_dtype": id_name, "weight_dtype": weight_name}
                                row = run_case(adapter, size, workload, args.seed,
                                               getattr(torch, id_name), getattr(torch, weight_name), args)
                                row["layer"] = layer_id
                                row["provenance"] = provenance
                                report["cases"].append(row)
                                destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
                                print(json.dumps({"layer": layer_id, "size": size, "workload": workload,
                                    "id_dtype": id_name, "weight_dtype": weight_name,
                                    "graph_speedup": row["graph_speedup"], "exact": True}), flush=True)
                del adapter, layer
                gc.collect()
                torch.cuda.empty_cache()
        report.pop("active_case", None)
        report["status"] = "passed_exactness"
        report["performance_pass"] = all(row["graph_speedup"] > 1 for row in report["cases"])
        # Exactness passing never silently asserts every workload accelerated.
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error),
                           "metadata": getattr(error, "metadata", {})}
        raise
    finally:
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
