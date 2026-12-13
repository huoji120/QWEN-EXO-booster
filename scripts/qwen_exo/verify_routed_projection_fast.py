#!/usr/bin/env python3
"""Isolated real-checkpoint routed projection gate; no model or dataset loading.

Requires explicit GPU authorization. Baseline source is a frozen standalone
native_routed_lora_serving.py; candidate resolves only through PYTHONPATH.
The strict zero-error gate preserves all existing BF16/FP32 boundaries.
V5/v6 rank4 and v7 independent-block rank8/16 adapters are read from their
validated full canonical inventory. Frozen baselines must support the supplied
schema; expanded adapters are never projected down to block zero.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys
import struct
from types import SimpleNamespace

import torch

SIZES = (1, 4, 8, 9, 64, 65, 128, 129, 1024)
EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 512, 2560, 640, 10
VARIANTS = ("auto:8:4",) + tuple(f"{kind}:{bn}:4" for kind in ("tiled", "split_k")
                              for bn in (8, 16, 32))


class GateFailure(RuntimeError):
    """Only bounded numerical metadata, never source/tensor contents."""

    def __init__(self, code, **metadata):
        super().__init__(code)
        self.code, self.metadata = code, metadata


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_variant(value):
    try:
        kind, bn, warps = value.split(":")
        bn, warps = int(bn), int(warps)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError("variant must be kind:BN:warps") from None
    if kind not in ("baseline", "tiled", "split_k", "auto") or bn not in (4, 8, 16, 32) or warps != 4:
        raise argparse.ArgumentTypeError("unsupported projection variant; exact reduction requires four warps")
    return {"projection_variant": kind, "projection_bn": bn, "projection_warps": warps}


def load_modules(baseline_source):
    path = Path(baseline_source).resolve(strict=True)
    candidate = importlib.import_module("qwen_exo_booster.native_routed_lora_serving")
    candidate_path = Path(candidate.__file__).resolve(strict=True)
    if path == candidate_path:
        raise GateFailure("baseline_is_candidate")
    spec = importlib.util.spec_from_file_location("_frozen_routed_projection_baseline", path)
    if spec is None or spec.loader is None:
        raise GateFailure("baseline_import_spec")
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    if not hasattr(baseline, "RoutedLoRA") or not hasattr(candidate, "RoutedLoRA"):
        raise GateFailure("missing_routed_interface")
    return baseline, candidate, {
        "baseline_source": str(path), "baseline_sha256": sha256_file(path),
        "candidate_source": str(candidate_path), "candidate_sha256": sha256_file(candidate_path),
    }


def require_tensor(tensor, shape, dtype, *, nonzero=False, positive=False):
    if tuple(tensor.shape) != tuple(shape) or tensor.dtype != dtype or not tensor.is_contiguous():
        raise GateFailure("checkpoint_tensor_layout", shape=list(tensor.shape), dtype=str(tensor.dtype))
    values = tensor.float()
    if not bool(torch.isfinite(values).all()):
        raise GateFailure("checkpoint_nonfinite")
    if nonzero and not bool(torch.count_nonzero(values)):
        raise GateFailure("checkpoint_zero_adapter")
    if positive and not bool((values > 0).all()):
        raise GateFailure("checkpoint_nonpositive_scale")
    return tensor


def read_adapter_metadata(base_profile, adapter_path):
    """Validate all canonical leaf headers without loading a multi-GB adapter."""
    from qwen_exo_booster import native_mid_lora_serving as serving
    from qwen_exo_booster.native_ple_knowledge import NativePLEIdentity

    root = Path(base_profile).resolve(strict=True)
    config = serving._json((root / "config.json").read_bytes())
    text = config.get("text_config", config)
    if (not isinstance(text, dict)
            or (text.get("hidden_size"), text.get("moe_intermediate_size"), text.get("num_experts"))
            != (HIDDEN, INTERMEDIATE, EXPERTS)):
        raise GateFailure("checkpoint_base_geometry")
    identity = NativePLEIdentity.from_profile(root).to_dict()
    with Path(adapter_path).open("rb") as source:
        source.seek(0, 2)
        size = source.tell()
        source.seek(0)
        if not 10 <= size <= serving._MAX_ADAPTER_BYTES:
            raise GateFailure("checkpoint_adapter_size")
        header_size = struct.unpack("<Q", source.read(8))[0]
        if not 2 <= header_size <= min(serving._MAX_HEADER_BYTES, size - 8):
            raise GateFailure("checkpoint_adapter_header_size")
        header = serving._json(source.read(header_size))
    metadata, _, _ = serving._adapter_header(header, identity, text, size - 8 - header_size)
    if metadata["config"].get("routed_rank") not in (4, 8, 16):
        raise GateFailure("checkpoint_routed_adapter_required")
    return metadata


def load_adapter_leaves(adapter, layer_id, rank):
    """Read every independent rank-four leaf; an untrained expert may have zero B."""
    from qwen_exo_booster.native_routed_lora_geometry import expand_routed_targets

    adapters = {}
    for expert in range(EXPERTS):
        projections = {}
        for projection, n, k in (("gate", INTERMEDIATE, HIDDEN),
                                  ("up", INTERMEDIATE, HIDDEN), ("down", HIDDEN, INTERMEDIATE)):
            base = f"model.layers.{layer_id}.mlp.experts.{expert}.{projection}_proj"
            targets = expand_routed_targets(base, rank)
            for suffix, shape in (("A", (4, k)), ("B", (n, 4))):
                leaves = []
                for block, target in enumerate(targets):
                    tensor = adapter.get_tensor(target + ".lora_" + suffix)
                    require_tensor(tensor, shape, torch.float32, nonzero=block == 0 and suffix == "A")
                    leaves.append(tensor)
                projections[projection + "_" + suffix.lower()] = leaves[0] if rank == 4 else tuple(leaves)
        adapters[expert] = projections
    return adapters


def load_layer(base_profile, adapter_path, layer_id, *, rank4_only=False):
    """Validate the full adapter, then load one complete routed layer and raw base."""
    from safetensors import safe_open

    root = Path(base_profile).resolve(strict=True)
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    metadata = read_adapter_metadata(root, adapter_path)
    adapter_config = metadata["config"]
    rank, alpha = adapter_config["routed_rank"], adapter_config["routed_alpha"]
    if rank4_only and rank != 4:
        raise GateFailure("experimental_kernel_requires_rank4", routed_rank=rank)
    if type(layer_id) is not int or not adapter_config["first_layer"] <= layer_id <= adapter_config["last_layer"]:
        raise GateFailure("checkpoint_layer_outside_adapter", layer=layer_id)
    layer = torch.nn.Module()
    layer.moe_tp_size = layer.moe_ep_size = 1
    layer.num_experts = layer.num_local_experts = EXPERTS
    layer.top_k = TOP_K
    layer.quant_method = SimpleNamespace(load_up_proj_weight_first=False)
    layer.use_flashinfer_trtllm_moe = False
    layer.moe_runner_config = SimpleNamespace(is_gated=True, activation="silu",
        apply_router_weight_on_input=False, num_fused_shared_experts=0)
    # Canonical gate/up order, no SGLang postload transforms or global-scale collapse.
    layer.w13_weight = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2), dtype=torch.uint8, device="cuda")
    layer.w2_weight = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE // 2), dtype=torch.uint8, device="cuda")
    layer.w13_weight_scale = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16), dtype=torch.float8_e4m3fn, device="cuda")
    layer.w2_weight_scale = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE // 16), dtype=torch.float8_e4m3fn, device="cuda")
    layer.w13_weight_scale_2 = torch.empty((EXPERTS, 2), dtype=torch.float32, device="cuda")
    layer.w2_weight_scale_2 = torch.empty(EXPERTS, dtype=torch.float32, device="cuda")
    adapters, shards = {}, {}
    selected_digest = hashlib.sha256()
    with ExitStack() as stack:
        adapter = stack.enter_context(safe_open(adapter_path, framework="pt", device="cpu"))
        if set(adapter.keys()) != set(metadata["shapes"]):
            raise GateFailure("checkpoint_adapter_inventory_changed")
        adapters = load_adapter_leaves(adapter, layer_id, rank)
        for expert in range(EXPERTS):
            for projection, n, k, half in (("gate", INTERMEDIATE, HIDDEN, 0),
                                          ("up", INTERMEDIATE, HIDDEN, 1),
                                          ("down", HIDDEN, INTERMEDIATE, None)):
                prefix = f"model.language_model.layers.{layer_id}.mlp.experts.{expert}.{projection}_proj"
                loaded = {}
                for suffix, shape, dtype in (("weight", (n, k // 2), torch.uint8),
                                             ("weight_scale", (n, k // 16), torch.float8_e4m3fn),
                                             ("weight_scale_2", (), torch.float32)):
                    key = prefix + "." + suffix
                    shard = (root / index[key]).resolve(strict=True)
                    if not shard.is_relative_to(root):
                        raise GateFailure("checkpoint_shard_outside_profile")
                    if shard not in shards:
                        shards[shard] = stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
                    tensor = shards[shard].get_tensor(key)
                    # ModelOpt stores scalar globals either as [] or [1].
                    if suffix == "weight_scale_2" and tensor.shape == (1,):
                        tensor = tensor.reshape(())
                    require_tensor(tensor, shape, dtype, positive=suffix != "weight")
                    selected_digest.update(key.encode())
                    selected_digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
                    loaded[suffix] = tensor
                for suffix in ("weight", "weight_scale"):
                    target = getattr(layer, ("w2_" if half is None else "w13_") + suffix)[expert]
                    if half is not None:
                        target = target[half * INTERMEDIATE:(half + 1) * INTERMEDIATE]
                    target.copy_(loaded[suffix])
                global_target = layer.w2_weight_scale_2[expert] if half is None else layer.w13_weight_scale_2[expert, half]
                global_target.copy_(loaded["weight_scale_2"])
    return layer, adapters, {"layer": layer_id, "selected_base_sha256": selected_digest.hexdigest(),
                             "index_sha256": sha256_file(index_path), "shard_count": len(shards),
                             "adapter_schema": metadata["schema"], "routed_rank": rank,
                             "routed_alpha": alpha, "routed_blocks": rank // 4,
                             "selected_adapter_tensors": EXPERTS * 6 * (rank // 4)}


def make_inputs(size, workload, seed, *, device="cuda", amplitude=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    hidden = (torch.randn(size, HIDDEN, generator=generator) * amplitude).bfloat16()
    if workload == "uniform":
        # Unique routes per token; span all experts across the token sweep.
        starts = torch.randint(EXPERTS, (size, 1), generator=generator)
        ids = (starts + torch.arange(TOP_K) * 53) % EXPERTS
    elif workload == "skewed":
        ids = torch.randint(16, (size, TOP_K), generator=generator)
        ids[:, 1] = ids[:, 0]  # Explicit repeated expert, not just probabilistic overlap.
    elif workload == "padding":
        ids = torch.randint(EXPERTS, (size, TOP_K), generator=generator)
        ids[:, 1] = ids[:, 0]
        ids[:, -2:] = -1
        ids[-1, :] = -1
    else:
        raise GateFailure("unknown_workload")
    weights = torch.rand(size, TOP_K, generator=generator)
    weights.masked_fill_(ids == -1, 0.)
    weights /= weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    require_routes_cpu(ids, weights)
    return hidden.to(device), ids.to(device=device, dtype=torch.int32), weights.to(device)


def require_routes_cpu(ids, weights, experts=EXPERTS):
    """Check actual static buffers outside capture, before any device assertions."""
    host_ids, host_weights = ids.detach().cpu(), weights.detach().float().cpu()
    if host_ids.shape != host_weights.shape or host_ids.dtype not in (torch.int32, torch.int64):
        raise GateFailure("route_layout_invalid")
    valid = ((host_ids >= 0) & (host_ids < experts)) | ((host_ids == -1) & (host_weights == 0))
    if not bool(valid.all()):
        raise GateFailure("route_ids_or_padding_invalid", invalid_count=int(torch.count_nonzero(~valid)))
    if not bool(torch.isfinite(host_weights).all()) or not bool((host_weights >= 0).all()):
        raise GateFailure("route_weights_invalid")


def assert_numerics(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise GateFailure("output_layout_mismatch")
    if not bool(torch.isfinite(expected).all()) or not bool(torch.isfinite(actual).all()):
        raise GateFailure("output_nonfinite")
    difference = (actual.float() - expected.float()).abs()
    metrics = {"max_abs": float(difference.max()) if difference.numel() else 0.0,
               "unequal": int(torch.count_nonzero(actual != expected)), "elements": actual.numel()}
    if metrics["unequal"]:
        raise GateFailure("numerical_mismatch", **metrics)
    return metrics


def elapsed(fn, iterations):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


def benchmark(baseline, candidate, args):
    for _ in range(args.warmup):
        baseline()
        candidate()
    torch.cuda.synchronize()
    before, middle, after = [], [], []
    for _ in range(args.repeats):
        before.append(elapsed(baseline, args.iterations))
        middle.append(elapsed(candidate, args.iterations))
        after.append(elapsed(baseline, args.iterations))
    base_us, candidate_us = statistics.median(before + after), statistics.median(middle)
    if min(base_us, candidate_us) <= 0:
        raise GateFailure("invalid_event_timing")
    return {"baseline_before_us": before, "candidate_us": middle, "baseline_after_us": after,
            "baseline_median_us": base_us, "candidate_median_us": candidate_us,
            "speedup": base_us / candidate_us,
            "baseline_drift_ratio": statistics.median(after) / statistics.median(before)}


def measure_case(baseline, candidate, args, size, workload):
    torch.cuda.reset_peak_memory_stats()
    resident_bytes = torch.cuda.memory_allocated()
    hidden, ids, weights = make_inputs(size, workload, args.seed + size)
    require_routes_cpu(ids, weights)
    before = baseline.forward_gpu(hidden, ids, weights)
    actual = candidate.forward_gpu(hidden, ids, weights)
    eager = assert_numerics(before, actual)
    assert_numerics(before, baseline.forward_gpu(hidden, ids, weights))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(args.warmup):
            baseline.forward_gpu(hidden, ids, weights)
            candidate.forward_gpu(hidden, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    require_routes_cpu(ids, weights)
    baseline_graph, candidate_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(baseline_graph, stream=stream):
        baseline_output = baseline.forward_gpu(hidden, ids, weights)
    with torch.cuda.graph(candidate_graph, stream=stream):
        candidate_output = candidate.forward_gpu(hidden, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    graph_checks = []
    # Each buffer changes separately, then together; padding includes an all-masked token.
    for number, (changed, amplitude) in enumerate((("hidden", .1), ("ids", 1.),
                                                   ("weights", 1.), ("all", 10.), ("padding", 1.))):
        next_inputs = make_inputs(size, "padding" if changed == "padding" else workload,
                                 args.seed + size + 101 + number, amplitude=amplitude)
        for name, target, value in zip(("hidden", "ids", "weights"), (hidden, ids, weights), next_inputs):
            if changed in (name, "all", "padding"):
                target.copy_(value)
        require_routes_cpu(ids, weights)
        baseline_graph.replay()
        candidate_graph.replay()
        metrics = assert_numerics(baseline_output, candidate_output)
        assert_numerics(baseline.forward_gpu(hidden, ids, weights), candidate_output)
        if changed == "padding" and bool(torch.count_nonzero(candidate_output[-1])):
            raise GateFailure("padding_output_nonzero")
        graph_checks.append({"changed": changed, **metrics})
    # Restore intended workload before timings, rather than timing the padding case.
    for target, value in zip((hidden, ids, weights), make_inputs(size, workload, args.seed + size)):
        target.copy_(value)
    require_routes_cpu(ids, weights)
    timings = {}
    for mode, base_fn, candidate_fn in (
            ("eager", lambda: baseline.forward_gpu(hidden, ids, weights),
             lambda: candidate.forward_gpu(hidden, ids, weights)),
            ("graph", baseline_graph.replay, candidate_graph.replay)):
        timings[mode] = benchmark(base_fn, candidate_fn, args)
    return {"rows": size, "workload": workload, "eager": eager, "graph_replay": graph_checks,
            "timing": timings, "gpu_resident_bytes": resident_bytes,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def save_report(path, report):
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.no_grad()
def run(args, report):
    if not args.authorize_gpu:
        raise GateFailure("gpu_not_authorized")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise GateFailure("sm120_required")
    baseline_module, candidate_module, sources = load_modules(args.baseline_source)
    report.update(sources)
    report.update({"adapter_sha256": sha256_file(args.adapter), "base_profile": str(Path(args.base_profile).resolve()),
                   "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "tf32": torch.backends.cuda.matmul.allow_tf32,
                   "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction})
    for layer_id in args.layers:
        report["stage"] = {"operation": "load_layer", "layer": layer_id}
        layer, adapters, provenance = load_layer(args.base_profile, args.adapter, layer_id)
        report["layers"].append(provenance)
        baseline = baseline_module.RoutedLoRA(layer, adapters, rank=provenance["routed_rank"],
                                             alpha=provenance["routed_alpha"], layer_id=layer_id)
        baseline.finalize()
        for variant in args.variants:
            report["stage"] = {"operation": "construct_candidate", "layer": layer_id, "variant": variant}
            candidate = candidate_module.RoutedLoRA(layer, adapters, rank=provenance["routed_rank"],
                                                    alpha=provenance["routed_alpha"], layer_id=layer_id,
                                                    **parse_variant(variant))
            candidate.finalize()
            for size in args.sizes:
                for workload in args.workloads:
                    report["stage"] = {"operation": "measure", "layer": layer_id, "variant": variant,
                                       "rows": size, "workload": workload}
                    row = measure_case(baseline, candidate, args, size, workload)
                    report["measurements"].append({"layer": layer_id, "variant": variant, **row})
                    save_report(args.output, report)
            del candidate
            gc.collect()
            torch.cuda.empty_cache()
        del baseline, layer, adapters
        gc.collect()
        torch.cuda.empty_cache()
    report.update(passed=True, stage={"operation": "complete"})


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--authorize-gpu", action="store_true")
    result.add_argument("--baseline-source", required=True)
    result.add_argument("--base-profile", required=True)
    result.add_argument("--adapter", required=True)
    result.add_argument("--output", required=True)
    result.add_argument("--layers", nargs="+", type=int, choices=range(16, 48), default=[16])
    result.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    result.add_argument("--variants", nargs="+", default=list(VARIANTS))
    result.add_argument("--workloads", nargs="+", choices=("uniform", "skewed", "padding"), default=["uniform", "skewed"])
    result.add_argument("--warmup", type=int, default=3)
    result.add_argument("--iterations", type=int, default=20)
    result.add_argument("--repeats", type=int, default=5)
    result.add_argument("--seed", type=int, default=7183)
    return result


def failure_metadata(exc):
    """Keep diagnostic wording and frame locations, never frame/source contents."""
    first_line = str(exc).splitlines()[0] if str(exc).splitlines() else ""
    first_line = re.sub(r"(?i)\b(?:tensor|array)\s*\(.*", "[tensor contents redacted]", first_line)
    first_line = re.sub(r"(?i)\b(?:https?://|bearer\s+)\S+", "[redacted]", first_line)
    first_line = re.sub(r"[A-Z][A-Z0-9_]{23,}", "[redacted identifier]", first_line)
    first_line = re.sub(r"(['\"])(.*?)\1", lambda match:
                        match.group(0) if re.fullmatch(r"[\d\s,\[\]().:-]+", match.group(2))
                        else "[quoted text redacted]", first_line)
    if re.match(r"\s*(?:def |class |return |import |from |@|tl\.|torch\.)", first_line):
        first_line = "[source-like first line redacted]"
    first_line = "".join(char if char.isprintable() else " " for char in first_line)[:320]
    frames = []
    trace = exc.__traceback__
    while trace is not None:
        frames.append({"file": Path(trace.tb_frame.f_code.co_filename).name,
                       "function": trace.tb_frame.f_code.co_name, "line": trace.tb_lineno})
        trace = trace.tb_next
    result = {"type": type(exc).__name__, "first_line": first_line, "frames": frames[-16:]}
    if isinstance(exc, GateFailure):
        result.update(code=exc.code, **exc.metadata)
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    if min(args.sizes + [args.warmup, args.iterations, args.repeats]) <= 0:
        cli.error("sizes, warmup, iterations and repeats must be positive")
    for variant in args.variants:
        try:
            parse_variant(variant)
        except argparse.ArgumentTypeError as exc:
            cli.error(str(exc))
    report = {"passed": False, "scope": "whole routed gate/up/down with actual nonzero adapter and packed base",
              "geometry": {"experts": EXPERTS, "hidden": HIDDEN, "intermediate": INTERMEDIATE, "top_k": TOP_K},
              "atol": 0, "rtol": 0, "seed": args.seed, "layers": [], "measurements": [],
              "timing_config": {"warmup": args.warmup, "iterations": args.iterations, "repeats": args.repeats},
              "stage": {"operation": "preflight"}}
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = failure_metadata(exc)
        save_report(args.output, report)
        print(json.dumps({"passed": False, "stage": report["stage"], "error": report["error"]}))
        return 1
    save_report(args.output, report)
    print(json.dumps({"passed": True, "measurements": len(report["measurements"]), "output": args.output}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
