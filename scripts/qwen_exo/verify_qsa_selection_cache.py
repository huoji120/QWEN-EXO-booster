"""Isolated CUDA QSA selector/checkpoint gate; synthetic data, never loads a model.

Run only on an explicitly reserved GPU. Full-key efficient SDPA and the existing
ordered backward are retained. Long selector cases cover the complete sequence;
full attention cases compare output, loss, every Q/K/V gradient and one synthetic
Adam update exactly. This is not the full CP/LoRA admission gate.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from qwen_exo_booster import native_long_context_qsa as qsa


def exact(actual, expected, label):
    if not torch.equal(actual, expected):
        raise AssertionError(f"{label}: exact equality failed")


def timed(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    wall = time.perf_counter()
    start.record()
    value = fn()
    end.record()
    end.synchronize()
    return value, {"cuda_ms": start.elapsed_time(end),
                   "wall_seconds": time.perf_counter() - wall,
                   "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline}


def selector_case(args, length, ties):
    iq = torch.randn(1, length, args.index_heads, args.index_dim, device="cuda", dtype=torch.bfloat16)
    bk = torch.randn(1, length // args.ratio, args.index_dim, device="cuda", dtype=torch.bfloat16)
    if ties:
        iq.zero_()
    cache = qsa.QSASelectionCache(args.cache_mib * 1024 ** 2)
    cache.begin(iq, bk, args.ratio, args.topk, args.chunk, False)
    baseline_report, candidate_report = {}, {"selection_topk": True}
    # Compare all tokens, including causal boundary, incomplete tail and padding
    # slots. Never materialize a full-sequence attention mask for this gate.
    for start in range(0, length, args.chunk):
        stop = min(length, start + args.chunk)
        inputs = (iq, bk, start, stop, args.ratio, args.topk)
        expected = qsa._selected_indices(*inputs, baseline_report)
        actual = qsa._selected_indices(*inputs, candidate_report, cache)
        for got, want in zip(actual, expected):
            exact(got, want, "selected tokens/validity")
    cache._state = "ready"
    cache.begin(iq, bk, args.ratio, args.topk, args.chunk, True)
    def sweep(report, selected_cache=None):
        for start in range(0, length, args.chunk):
            qsa._selected_indices(iq, bk, start, min(length, start + args.chunk),
                                  args.ratio, args.topk, report, selected_cache)
    # Warm both paths outside timing; do not count first-use kernel work as gain.
    sweep(baseline_report)
    sweep(candidate_report)
    times = {}
    for label, report, selected_cache in (
        ("stable_sort", baseline_report, None),
        ("integer_topk", candidate_report, None),
        ("cached_replay", candidate_report, cache),
    ):
        measurements = []
        for _ in range(args.repeats):
            _, timing = timed(lambda: sweep(report, selected_cache))
            measurements.append(timing)
        times[label] = measurements
    return {"length": length, "ties": ties, "selected_tokens_exact": True,
            "cache_enabled": cache.enabled, "cache_bytes": cache.bytes,
            "timings": times, "report": candidate_report}


def attention_case(args, length):
    qkv = [torch.randn(1, heads, length, args.head_dim, device="cuda", dtype=torch.bfloat16)
           for heads in (args.query_heads, args.kv_heads, args.kv_heads)]
    iq = torch.randn(1, length, args.index_heads, args.index_dim, device="cuda", dtype=torch.bfloat16)
    bk = torch.randn(1, length // args.ratio, args.index_dim, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn_like(qkv[0])
    results, evidence = {}, {}
    for mode in ("stable_sort", "integer_topk", "cached_checkpoint", "cached_trimmed_checkpoint"):
        measurements = []
        for repeat in range(args.repeats + 1):
            leaves = [v.clone().requires_grad_() for v in qkv]
            optimizer = torch.optim.Adam(leaves, lr=1.5e-5, foreach=False)
            cached = mode in ("cached_checkpoint", "cached_trimmed_checkpoint")
            report = {"deterministic_row_reduce": True, "selection_topk": mode != "stable_sort",
                      "trim_future_keys": mode == "cached_trimmed_checkpoint"}
            cache = qsa.QSASelectionCache(args.cache_mib * 1024 ** 2)
            def run(*values):
                return qsa._ChunkedSDPAAttention.apply(
                    *values, iq, bk, args.ratio, args.topk, args.chunk,
                    args.head_dim ** -.5, report)
            def contexts():
                return qsa.qsa_selection_context(cache), qsa.qsa_selection_context(cache, replay=True)
            def step():
                kwargs = {"context_fn": contexts} if cached else {}
                with set_checkpoint_early_stop(False):
                    output = checkpoint(run, *leaves, use_reentrant=False, **kwargs)
                loss = (output.float() * upstream.float()).sum()
                gradients = torch.autograd.grad(loss, leaves)
                for parameter, gradient in zip(leaves, gradients):
                    parameter.grad = gradient
                optimizer.step()
                states = [optimizer.state[p][name] for p in leaves
                          for name in ("step", "exp_avg", "exp_avg_sq")]
                return [output, loss, *gradients, *leaves, *states]
            tensors, timing = timed(step)
            if not all(bool(torch.isfinite(t).all()) for t in tensors):
                raise AssertionError("nonfinite synthetic output/gradient/Adam state")
            snapshot = [v.detach().cpu().clone() for v in tensors]
            if "stable_sort" not in results:
                results["stable_sort"] = snapshot
            for index, (got, want) in enumerate(zip(snapshot, results["stable_sort"])):
                exact(got, want, f"{mode} output/loss/grad/Adam tensor {index}")
            if cached and cache.enabled:
                if report["selection_score_calls"] != math.ceil(length / args.chunk):
                    raise AssertionError("checkpoint replay repeated selector scoring")
            if repeat:
                measurements.append(timing)
            del tensors, snapshot, optimizer, leaves
        evidence[mode] = {"timings": measurements, "report": report}
    return {"length": length, "output_loss_all_qkv_gradients_next_adam_exact": True,
            "checkpoint_early_stop": False, "modes": evidence}


def lengths(value):
    result = [int(part) for part in value.split(",") if part]
    if any(length < 2 for length in result):
        raise argparse.ArgumentTypeError("lengths must be >=2")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selector-lengths", type=lengths, default=[32768, 65536, 124093])
    parser.add_argument("--attention-lengths", type=lengths, default=[32768, 65537])
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--ratio", type=int, default=4)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--index-heads", type=int, default=4)
    parser.add_argument("--index-dim", type=int, default=128)
    parser.add_argument("--query-heads", type=int, default=2)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--cache-mib", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (min(args.chunk, args.ratio, args.index_heads, args.index_dim, args.query_heads,
            args.kv_heads, args.head_dim, args.repeats) <= 0
            or args.topk < 0 or args.cache_mib < 0 or args.chunk > 128
            or args.query_heads % args.kv_heads):
        parser.error("unsupported geometry/budget; chunk must be <=128")
    if not torch.cuda.is_available():
        raise RuntimeError("explicitly reserved CUDA device required")
    torch.manual_seed(20261201)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = {"source_sha256": hashlib.sha256(Path(qsa.__file__).read_bytes()).hexdigest(),
              "torch": torch.__version__, "device": torch.cuda.get_device_name(),
              "arguments": {key: str(value) if isinstance(value, Path) else value
                            for key, value in vars(args).items()},
              "selectors": [], "attention": [], "status": "running"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for length in args.selector_lengths:
            for ties in (False, True):
                result["selectors"].append(selector_case(args, length, ties))
        for length in args.attention_lengths:
            result["attention"].append(attention_case(args, length))
        result["status"] = "passed"
    except Exception as exc:
        result["status"], result["error"] = "failed", repr(exc)
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
