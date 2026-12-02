"""Bounded CUDA acceptance; --pair-only benchmarks two ordered calls vs one.

Pair cases use deterministic algorithms and bitwise FP32 comparisons, not
scatter or tolerance-based admission. Timings exclude plan construction/reset;
cache-pressure timings scrub 64 MiB but do not claim guaranteed cold DRAM.
No model, checkpoint, optimizer or live service is loaded or changed.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import statistics
import time
from pathlib import Path

import torch


def errors(actual, expected):
    difference = actual.double() - expected.double()
    return {"max_abs": difference.abs().max().item(),
            "relative_l2": (difference.norm() / expected.double().norm().clamp_min(1e-30)).item(),
            "finite": bool(torch.isfinite(actual).all())}


def measure(fn, repeats=3):
    fn()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return {"milliseconds": begin.elapsed_time(end) / repeats,
            "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline,
            "baseline_bytes": baseline}


def scatter(dest, source, ids, valid, deterministic):
    torch.use_deterministic_algorithms(deterministic)
    dest.scatter_add_(1, ids.flatten(1).clamp(0, dest.shape[1] - 1)[..., None].expand_as(source),
                      source * valid.flatten(1)[..., None])


def check_small(module, name, batch, queries, selected, length, dim, pattern):
    ids = torch.arange(queries * selected, device="cuda").reshape(1, queries, selected)
    ids = ids.expand(batch, -1, -1).clone() % length
    valid = torch.ones_like(ids, dtype=torch.bool)
    if pattern == "skew":
        ids[:] = torch.arange(selected, device="cuda") % length
    elif pattern == "invalid":
        valid[:, :, 2:] = False
        ids[:, :, 2:] = length - 1
    elif pattern == "empty":
        valid[:] = False
    source = torch.randn(batch, queries * selected, dim, device="cuda")
    backing = torch.randn(batch, 3, length, dim * 2, device="cuda")
    dest = backing[:, 1, :, ::2]
    before = backing.clone()
    initial = dest.clone()
    plan = module.build_row_plan(ids, valid, length)
    module.add_rows_(dest, source, plan)
    torch.cuda.synchronize()
    expected = initial.cpu().double()
    cpu_ids, cpu_valid, cpu_source = ids.cpu(), valid.cpu(), source.cpu().double()
    summed = torch.zeros_like(expected)
    for b in range(batch):
        for q in range(queries):
            for s in range(selected):
                if cpu_valid[b, q, s]:
                    summed[b, cpu_ids[b, q, s]] += cpu_source[b, q * selected + s]
    expected += summed
    mathematical = errors(dest.cpu(), expected)
    assert mathematical["finite"] and mathematical["max_abs"] < 1e-4, mathematical
    assert torch.equal(backing[:, 0], before[:, 0]) and torch.equal(backing[:, 2], before[:, 2])
    assert torch.equal(backing[:, 1, :, 1::2], before[:, 1, :, 1::2])
    repeat = torch.empty_like(dest)
    repeat.copy_(initial)
    module.add_rows_(repeat, source, plan)
    assert torch.equal(dest, repeat), "repeat launch changed bits"
    reference = initial.clone()
    scatter(reference, source, ids, valid, True)
    deterministic = errors(dest, reference)
    graph_dest = initial.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        module.add_rows_(graph_dest, source, plan)
    for _ in range(3):
        graph_dest.copy_(initial)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_dest, repeat), "CUDA graph replay changed bits"
    return {"name": name, "shape": [batch, queries, selected, length, dim],
            "cpu_float64": mathematical, "torch_deterministic": deterministic,
            "repeat_bitwise": True, "cuda_graph_bitwise": True, "strided_guard": True}


def check_full(module, pattern):
    batch, queries, selected, length, dim = 1, 128, 2051, 124093, 256
    rows = queries * selected
    flat = torch.arange(rows, device="cuda")
    ids = (flat % length).reshape(batch, queries, selected)
    valid = torch.ones_like(ids, dtype=torch.bool)
    if pattern == "all_unique":
        valid = (flat < length).reshape_as(ids)
    elif pattern == "skew":
        ids = torch.arange(selected, device="cuda").repeat(queries).reshape_as(ids)
    elif pattern == "invalid_tail":
        valid[:, :, 2:] = False
        ids[:, :, 2:] = length - 1
    source = torch.randn(batch, rows, dim, device="cuda")
    source.mul_(valid.flatten(1)[..., None])
    initial = torch.randn(batch, length, dim, device="cuda")
    dest = initial.clone()
    plan = module.build_row_plan(ids, valid, length)
    module.add_rows_(dest, source, plan)
    ref_false, ref_true = initial.clone(), initial.clone()
    scatter(ref_false, source, ids, valid, False)
    scatter(ref_true, source, ids, valid, True)
    false_error, true_error = errors(dest, ref_false), errors(dest, ref_true)
    assert false_error["finite"] and true_error["finite"]
    assert false_error["max_abs"] < 1e-3 and true_error["max_abs"] < 1e-3
    repeat = initial.clone()
    module.add_rows_(repeat, source, plan)
    assert torch.equal(dest, repeat), "full-shape repeat changed bits"
    # Float64 mathematical oracle on selected rows, not a second enormous CPU tensor.
    sample_rows = torch.tensor([0, 1, 2, 127, 1023, 2050, length - 1], device="cuda")
    cpu_oracles = []
    for row in sample_rows:
        positions = ((ids.flatten() == row) & valid.flatten()).nonzero().flatten()
        expected = initial[0, row].cpu().double() + source[0, positions].cpu().double().sum(0)
        cpu_oracles.append(errors(dest[0, row].cpu(), expected))
    plan_timing = measure(lambda: module.build_row_plan(ids, valid, length))
    add_timing = measure(lambda: module.add_rows_(repeat, source, plan))
    # Measure raw old scatter, not validity masking allocation (source already masked).
    expanded = ids.flatten(1)[..., None].expand_as(source)
    torch.use_deterministic_algorithms(False)
    false_timing = measure(lambda: ref_false.scatter_add_(1, expanded, source))
    torch.use_deterministic_algorithms(True)
    true_timing = measure(lambda: ref_true.scatter_add_(1, expanded, source))
    amortized = add_timing["milliseconds"] + plan_timing["milliseconds"] / 48
    return {"pattern": pattern, "shape": [batch, queries, selected, length, dim],
            "torch_nondeterministic": false_error, "torch_deterministic": true_error,
            "cpu_float64_sampled_rows": cpu_oracles, "repeat_bitwise": True,
            "plan": plan_timing, "add": add_timing, "scatter_false": false_timing,
            "scatter_true": true_timing, "plan_resident_bytes": sum(t.numel() * t.element_size() for t in (plan.order, plan.pointers)),
            "amortized_ms_per_add_48_adds": amortized,
            "speedup_including_plan_48_adds": true_timing["milliseconds"] / amortized}


def assert_bits_equal(actual, expected):
    assert torch.equal(actual.contiguous().view(torch.int32),
                       expected.contiguous().view(torch.int32)), "ordered FP32 bits differ"


def measure_pair(single, paired, reset, repeats, cache_pressure):
    """Alternate measurement order; buffer reset/cache scrub stay outside events."""
    scrub = torch.zeros(64 * 1024 * 1024 // 4, device="cuda") if cache_pressure else None
    functions = {"two_calls": single, "paired": paired}
    samples = {name: [] for name in functions}
    peaks = {name: [] for name in functions}
    for fn in functions.values():
        reset()
        fn()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for repeat in range(repeats):
        reset()
        names = ("two_calls", "paired") if repeat % 2 == 0 else ("paired", "two_calls")
        for name in names:
            if scrub is not None:
                scrub.add_(1)
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            begin.record()
            functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            peaks[name].append(torch.cuda.max_memory_allocated() - baseline)
    result = {name: {"median_ms": statistics.median(values), "samples_ms": values,
                     "incremental_peak_bytes": max(peaks[name])}
              for name, values in samples.items()}
    result["speedup"] = result["two_calls"]["median_ms"] / result["paired"]["median_ms"]
    result["cache_scrub_bytes"] = 0 if scrub is None else scrub.numel() * scrub.element_size()
    return result


def check_pair(module, length, queries, selected, dim, pattern, repeats):
    # S=2051 models a 2048-token budget + three partial-block slots; C=47
    # covers the final chunk of the actual 176175-token input, not a padded C128.
    batch = 1
    slots = torch.arange(selected, device="cuda")[None, None, :]
    query = torch.arange(queries, device="cuda")[None, :, None]
    flat = slots + query * selected
    ids = (flat % length).contiguous()
    valid = torch.ones_like(ids, dtype=torch.bool)
    if pattern == "hot":
        ids = slots.expand(batch, queries, selected).clone()
    elif pattern == "cold":
        # Unique, dispersed rows; discard overflow instead of creating repeats.
        valid = flat < length
        ids = ((flat * (length - 1)) % length).contiguous()
    elif pattern == "duplicates":
        # Cross-query duplicates with varied counts, no within-query duplicate.
        ids = ((slots + query * 17) % length).contiguous()
    elif pattern == "invalid":
        valid[:, :, 2:] = False
        valid[:, ::3, :] = False
    ids[~valid] = -17
    plan = module.build_row_plan(ids, valid.contiguous(), length)
    operands = []
    for _ in range(2):
        scalars = torch.randn(batch, queries, selected * 2, device="cuda")[:, :, ::2]
        vectors = torch.randn(batch, queries, dim * 2, device="cuda")[:, :, ::2]
        scalars[~valid] = float("nan")
        operands.append((scalars, vectors))
    initial = [torch.randn(batch, length, dim * 2, device="cuda") for _ in range(2)]
    # Preserve the sign bit on inactive rows and guard columns as well.
    if pattern == "invalid":
        for value in initial:
            value.fill_(-0.)
    expected_storage = [x.clone() for x in initial]
    actual_storage = [x.clone() for x in initial]
    expected = [x[:, :, ::2] for x in expected_storage]
    actual = [x[:, :, ::2] for x in actual_storage]

    def reset():
        for reference, candidate, start in zip(expected_storage, actual_storage, initial):
            reference.copy_(start)
            candidate.copy_(start)

    def single():
        for destination, (scalars, vectors) in zip(expected, operands):
            module.add_outer_rows_(destination, scalars, vectors, plan)

    def paired():
        module.add_outer_rows_pair_(actual[0], *operands[0], actual[1], *operands[1], plan)

    for _ in range(3):
        single()
        paired()
        for got, want in zip(actual_storage, expected_storage):
            assert_bits_equal(got, want)
    reset()
    single()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paired()
    for _ in range(3):
        for candidate, start in zip(actual_storage, initial):
            candidate.copy_(start)
        graph.replay()
        for got, want in zip(actual_storage, expected_storage):
            assert_bits_equal(got, want)
    timings = {mode: measure_pair(single, paired, reset, repeats, pressure)
               for mode, pressure in (("warm", False), ("cache_pressure", True))}
    # Timing also must leave exactly one equal update from identical starts.
    for got, want in zip(actual_storage, expected_storage):
        assert_bits_equal(got, want)
    return {"shape_b_c_s_n_d": [batch, queries, selected, length, dim],
            "pattern": pattern, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "ordered_two_call_bitwise": True, "repeat_bitwise": True,
            "cuda_graph_bitwise": True, "strided_guard": True, "timings": timings,
            "plan_resident_bytes": sum(t.numel() * t.element_size() for t in (plan.order, plan.pointers))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair-only", action="store_true",
                        help="run only strict ordered dual-output checks/benchmarks")
    parser.add_argument("--pair-repeats", type=int, default=7)
    args = parser.parse_args()
    if args.pair_repeats < 1:
        parser.error("--pair-repeats must be positive")
    spec = importlib.util.spec_from_file_location("qsa_row_gate_module", args.module)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    torch.manual_seed(7297308)
    torch.set_num_threads(2)
    started = time.monotonic()
    result = {"module_sha256": hashlib.sha256(args.module.read_bytes()).hexdigest(),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "small": [], "full": [], "pair": []}
    previous = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        if args.pair_only:
            torch.use_deterministic_algorithms(True)
            for length, queries, selected, dim in [(4096, 32, 131, 128),
                                                   (65536, 128, 2051, 256),
                                                   (176175, 128, 2051, 256),
                                                   (176175, 47, 2051, 256)]:
                for pattern in ("hot", "cold", "duplicates", "invalid"):
                    result["pair"].append(check_pair(module, length, queries, selected, dim,
                                                     pattern, args.pair_repeats))
        else:
            for case in [("unique_tail", 2, 3, 5, 19, 7, "unique"),
                         ("skew_128", 1, 128, 5, 31, 129, "skew"),
                         ("invalid_tail", 3, 8, 7, 67, 256, "invalid"),
                         ("all_invalid", 1, 2, 3, 11, 1, "empty")]:
                result["small"].append(check_small(module, *case))
            for pattern in ["balanced", "all_unique", "skew", "invalid_tail"]:
                result["full"].append(check_full(module, pattern))
        result["passed"] = True
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
        result["elapsed_seconds"] = time.monotonic() - started
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
