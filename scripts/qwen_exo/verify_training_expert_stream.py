#!/usr/bin/env python3
"""Independent exact expert-stream admission; requires explicit execution approval.

CPU fixtures exercise every nibble, signed zero, FP32/BF16 underflow and invalid
scale rejection. CUDA mode uses immutable real checkpoint projections, a frozen
checkpoint implementation, exact forward/dX/router/LoRA/Adam comparisons, and
warm B/C/B wall plus CUDA timing. No dataset, launcher or running service is used.
Materialized and streamed dX intentionally retain different reference shapes:
materialized chunk128 versus streamed unchunked. No tolerance or TF32 admission.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import struct
import sys
import tempfile
import time
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.nn import functional as F

from qwen_exo_booster import native_ple_checkpoint as candidate
from qwen_exo_booster.native_training_expert_stream import (
    active_experts, decode_bf16_fp32, prefetched_tensors,
)
from qwen_exo_booster.native_mid_lora_precision import frozen_linear_fp32


def exact(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name}: layout/dtype mismatch")
    if not torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                       expected.contiguous().reshape(-1).view(torch.uint8)):
        raise AssertionError(f"{name}: bitwise mismatch (including signed zero/NaN payload)")


def fixture(root, block, scale, *, code=None):
    weight = torch.tensor([[i | ((i + 1) << 4) for i in range(0, 16, 2)]], dtype=torch.uint8)
    if code is not None:
        weight.fill_(code)
    tensors = {
        "test.weight": ("U8", weight),
        "test.weight_scale": ("F8_E4M3", torch.tensor([[block]]).to(torch.float8_e4m3fn)),
        "test.weight_scale_2": ("F32", torch.tensor(scale, dtype=torch.float32)),
        "test.input_scale": ("F32", torch.tensor(1.0)),
    }
    header, payload, cursor = {}, [], 0
    for name, (dtype, tensor) in tensors.items():
        data = bytes(tensor.reshape(-1).view(torch.uint8).tolist())
        header[name] = {"dtype": dtype, "shape": list(tensor.shape),
                        "data_offsets": [cursor, cursor + len(data)]}
        payload.append(data)
        cursor += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    (root / "part.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(payload))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "part.safetensors" for name in tensors}}))


def cpu_gate():
    count = 0
    # Smallest FP32 subnormal, BF16 subnormal/ties, normal and large finite cases.
    for block in (2 ** -9, 1.0, 448.0):
        for scale in (2 ** -149, 2 ** -140, 2 ** -134, 2 ** -133,
                      2 ** -126, 1.0, 1.00390625, 1e30):
            with tempfile.TemporaryDirectory(prefix="expert-stream-cpu-") as folder:
                root = Path(folder)
                fixture(root, block, scale)
                with candidate.IndexedCheckpoint(root) as checkpoint:
                    checkpoint.validate_linear("test")
                    expected = checkpoint._decode_linear_cpu("test", "cpu", torch.bfloat16).float()
                    args = [checkpoint.read("test." + name) for name in
                            ("weight", "weight_scale", "weight_scale_2")]
                    actual = decode_bf16_fp32(*args, (1, 16))
                    exact(actual, expected, "cpu_codec")
                    assert bool(torch.isfinite(actual).all())
                    assert actual.stride() == expected.stride()
                    count += 1
    for block, scale in ((0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0),
                         (1.0, 0.0), (1.0, -1.0), (1.0, float("inf")),
                         (448.0, torch.finfo(torch.float32).max)):
        with tempfile.TemporaryDirectory(prefix="expert-stream-invalid-") as folder:
            root = Path(folder)
            fixture(root, block, scale, code=0x77)
            with candidate.IndexedCheckpoint(root) as checkpoint:
                try:
                    checkpoint.validate_linear("test")
                except ValueError:
                    count += 1
                else:
                    raise AssertionError("invalid_scale_accepted")
    with tempfile.TemporaryDirectory(prefix="expert-stream-immutable-") as folder:
        root = Path(folder)
        fixture(root, 1.0, 1.0)
        with candidate.IndexedCheckpoint(root) as checkpoint:
            checkpoint.validate_linear("test")
            shard = root / "part.safetensors"
            stamp = shard.stat()
            os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
            for operation in (lambda: checkpoint.validate_linear("test"),
                              lambda: checkpoint.read("test.weight")):
                try:
                    operation()
                except ValueError:
                    count += 1
                else:
                    raise AssertionError("mutated_shard_accepted")
    return {"cases": count, "signed_zero": "bitwise", "underflow": "bitwise"}


def load_baseline(path, expected_sha):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha or path == Path(candidate.__file__).resolve():
        raise ValueError("Frozen baseline source/hash required")
    name = "qwen_exo_booster._frozen_expert_stream_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, digest


def cpu_random(shape, generator, device, *, dtype=torch.bfloat16):
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def reference_projection(x, weight, gradient, *, materialized):
    flat = x.reshape(-1, x.shape[-1])
    output = torch.empty((*x.shape[:-1], weight.shape[0]), device=x.device, dtype=x.dtype)
    out_flat = output.reshape(-1, weight.shape[0])
    w = weight.float()
    for start in range(0, flat.shape[0], 128):
        out_flat[start:start + 128] = F.linear(flat[start:start + 128].float(), w).to(x.dtype)
    if materialized:
        g = gradient.reshape(-1, weight.shape[0])
        dx = torch.empty_like(flat)
        for start in range(0, g.shape[0], 128):
            dx[start:start + 128] = g[start:start + 128].float().matmul(w).to(x.dtype)
        dx = dx.reshape_as(x)
    else:
        dx = gradient.float().matmul(w).to(x.dtype)
    return output, dx


def projection_gate(checkpoint, prefix, sizes, generator, device):
    weight = checkpoint._decode_linear_cpu(prefix, "cpu", torch.bfloat16).to(device)
    actual = checkpoint.decode_accumulation_linear(prefix, device, torch.bfloat16, expert_stream=True)
    exact(actual, weight.float(), "actual_projection_codec")
    assert actual.stride() == weight.float().stride()
    cases = 0
    for rows in sizes:
        # Both contiguous and strided input/upstream; original GEMM shapes stay.
        for strided in (False, True):
            x = cpu_random((rows, weight.shape[1] * (2 if strided else 1)), generator, device)
            gradient = cpu_random((rows, weight.shape[0] * (2 if strided else 1)), generator, device)
            if strided:
                x, gradient = x[:, ::2], gradient[:, ::2]
            for materialized in (False, True):
                inputs = x.detach().requires_grad_()
                expected, dx = reference_projection(x, weight, gradient, materialized=materialized)
                saved = []
                with torch.autograd.graph.saved_tensors_hooks(
                        lambda tensor: saved.append(tensor) or tensor, lambda tensor: tensor):
                    output = (frozen_linear_fp32(inputs, weight) if materialized else
                              candidate.frozen_linear(inputs, checkpoint, prefix))
                if not materialized:
                    assert not saved, "streamed projection retained a dense weight"
                output.backward(gradient)
                exact(output, expected, "projection_forward")
                exact(inputs.grad, dx, "projection_dx")
                with torch.no_grad():
                    plain = (frozen_linear_fp32(x, weight) if materialized else
                             candidate.frozen_linear(x, checkpoint, prefix))
                exact(plain, expected, "projection_no_grad")
                cases += 1
    return {"prefix": prefix, "shape": list(weight.shape), "cases": cases}


def gradients(module, x, routes, weights, upstream):
    module.zero_grad(set_to_none=True)
    module.active_lora_experts.clear()
    x = x.detach().requires_grad_()
    weights = weights.detach().requires_grad_()
    output = module(x, routes, weights)
    output.backward(upstream)
    return output.detach(), x.grad, weights.grad


def compare_parameters(baseline, actual, *, gradients_only=False):
    left, right = dict(baseline.named_parameters()), dict(actual.named_parameters())
    assert left.keys() == right.keys()
    for name in left:
        if not gradients_only:
            exact(right[name], left[name], "parameter:" + name)
        bg, cg = left[name].grad, right[name].grad
        assert (bg is None) == (cg is None), "gradient activity mismatch:" + name
        if bg is not None:
            exact(cg, bg, "gradient:" + name)
    assert baseline.active_lora_experts == actual.active_lora_experts
    return len(left)


def compare_adam(left, right, lm, rm):
    left.step()
    right.step()
    compare_parameters(lm, rm)
    for lp, rp in zip(lm.parameters(), rm.parameters()):
        ls, rs = left.state.get(lp, {}), right.state.get(rp, {})
        assert ls.keys() == rs.keys()
        for key in ls:
            if isinstance(ls[key], torch.Tensor):
                exact(rs[key], ls[key], "adam:" + key)
            else:
                assert rs[key] == ls[key]


def timings(baseline, actual, args, repeats):
    # Warm both paths (including Triton) before each bracket; no compilation win.
    for model in (baseline, actual):
        for _ in range(2):
            gradients(model, *args)
    torch.cuda.synchronize()
    result = []
    for label, model in (("B", baseline), ("C", actual), ("B", baseline)):
        wall, cuda = [], []
        for _ in range(repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            start.record()
            gradients(model, *args)
            end.record()
            end.synchronize()
            wall.append((time.perf_counter() - begin) * 1000)
            cuda.append(start.elapsed_time(end))
        result.append({"path": label, "wall_ms": statistics.median(wall),
                       "cuda_ms": statistics.median(cuda), "samples": repeats})
    return result


def lifecycle_gate(checkpoint, prefix, device):
    # No projection work needed: check ownership reset even on partial iteration.
    try:
        with active_experts(checkpoint, prefix, [0, 1], device, torch.bfloat16) as iterator:
            next(iterator)
            raise RuntimeError("intentional_cleanup_probe")
    except RuntimeError as error:
        if str(error) != "intentional_cleanup_probe":
            raise
    assert prefetched_tensors(checkpoint, prefix + ".0.gate_proj", device) is None
    # A second call must not inherit a canceled/closed stream or stale context.
    with active_experts(checkpoint, prefix, [0], device, torch.bfloat16) as iterator:
        assert list(iterator) == [0]
    checkpoint.clear_device_cache()
    original_read = checkpoint.read
    def failed_read(name, rows=None):
        if name == prefix + ".0.gate_proj.weight":
            raise RuntimeError("intentional_worker_probe")
        return original_read(name, rows)
    with patch.object(checkpoint, "read", failed_read):
        try:
            with active_experts(checkpoint, prefix, [0], device, torch.bfloat16) as iterator:
                list(iterator)
        except RuntimeError as error:
            if str(error) != "intentional_worker_probe":
                raise
        else:
            raise AssertionError("worker_exception_not_propagated")
    cap = checkpoint.training_expert_stream_bytes
    checkpoint.training_expert_stream_bytes = 1
    try:
        try:
            with active_experts(checkpoint, prefix, [0], device, torch.bfloat16) as iterator:
                list(iterator)
        except ValueError as error:
            if "cannot fit one active expert" not in str(error):
                raise
        else:
            raise AssertionError("chunk_byte_cap_not_enforced")
    finally:
        checkpoint.training_expert_stream_bytes = cap
    with active_experts(checkpoint, prefix, [0], device, torch.bfloat16) as iterator:
        assert list(iterator) == [0]


def experts_gate(baseline_module, root, prefix, sizes, generator, device, args):
    with baseline_module.IndexedCheckpoint(root, packed_cache_bytes=args.cache_bytes) as bc, \
            candidate.IndexedCheckpoint(root, packed_cache_bytes=args.cache_bytes,
                                        training_expert_stream=True,
                                        training_expert_stream_bytes=args.chunk_bytes) as cc:
        bc.fp32_accumulation = cc.fp32_accumulation = True
        suffix = ".gate_proj.weight"
        ids = sorted(int(name[len(prefix) + 1:-len(suffix)]) for name in cc.tensor_names()
                     if name.startswith(prefix + ".") and name.endswith(suffix))
        if not ids or ids != list(range(len(ids))):
            raise ValueError("Expert prefix must select a complete contiguous expert set")
        num_experts = len(ids)
        intermediate, hidden = cc.linear_shape(prefix + ".0.gate_proj")
        projections = []
        for expert in sorted({0, num_experts // 2, num_experts - 1}):
            for part in ("gate_proj", "up_proj", "down_proj"):
                projections.append(projection_gate(cc, f"{prefix}.{expert}.{part}", sizes, generator, device))
        baseline = baseline_module.FrozenCheckpointExperts(bc, prefix, num_experts, hidden, intermediate)
        actual = candidate.FrozenCheckpointExperts(cc, prefix, num_experts, hidden, intermediate)
        baseline.attach_lora(4, 8.0, device=device)
        actual.attach_lora(4, 8.0, device=device)
        with torch.no_grad():
            for parameter in baseline.parameters():
                parameter.copy_(cpu_random(parameter.shape, generator, device, dtype=torch.float32) * 0.01)
        actual.load_state_dict(baseline.state_dict(), strict=True)
        bo = torch.optim.AdamW(baseline.parameters(), lr=1e-5, foreach=False)
        co = torch.optim.AdamW(actual.parameters(), lr=1e-5, foreach=False)
        top_k = min(10, num_experts)
        cases, last_args, parameters = [], None, 0
        for rows in sizes:
            for route_kind in ("uniform", "duplicate", "last"):
                positions = torch.arange(rows * top_k, device=device).reshape(rows, top_k)
                if route_kind == "uniform":
                    routes = positions % num_experts
                elif route_kind == "duplicate":
                    routes = (positions // top_k) % min(3, num_experts)
                else:
                    routes = torch.full_like(positions, num_experts - 1)
                x = cpu_random((rows, hidden), generator, device)
                weights = cpu_random((rows, top_k), generator, device, dtype=torch.float32).abs()
                upstream = cpu_random((rows, hidden), generator, device)
                values = (x, routes, weights, upstream)
                cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state(device).clone()
                b = gradients(baseline, *values)
                c = gradients(actual, *values)
                for name, expected, result in zip(("expert_output", "expert_dx", "router_gradient"), b, c):
                    exact(result, expected, name)
                parameters = compare_parameters(baseline, actual, gradients_only=True)
                compare_adam(bo, co, baseline, actual)
                exact(torch.get_rng_state(), cpu_rng, "cpu_rng")
                exact(torch.cuda.get_rng_state(device), gpu_rng, "cuda_rng")
                cases.append({"rows": rows, "routes": route_kind,
                              "active_experts": len(actual.active_lora_experts)})
                if rows and route_kind == "uniform":
                    last_args = values
        if num_experts >= 2:
            lifecycle_gate(cc, prefix, device)
        if last_args is None:
            raise ValueError("CUDA gate requires a nonempty timing shape")
        timing = timings(baseline, actual, last_args, args.repeats)
        return {"prefix": prefix, "expert_count": num_experts, "parameter_tensors": parameters,
                "projection_cases": projections, "expert_cases": cases, "warm_bcb": timing,
                "chunk_bytes": args.chunk_bytes, "cache_bytes": args.cache_bytes,
                "adam": "bitwise", "rng": "unchanged", "exception_cleanup": "passed"}


def cuda_underflow_gate(device):
    count = 0
    for block in (2 ** -9, 1.0, 448.0):
        for scale in (2 ** -149, 2 ** -140, 2 ** -134, 2 ** -133, 2 ** -126, 1.0, 1.00390625):
            with tempfile.TemporaryDirectory(prefix="expert-stream-cuda-") as folder:
                root = Path(folder)
                fixture(root, block, scale)
                with candidate.IndexedCheckpoint(root) as checkpoint:
                    checkpoint.validate_linear("test")
                    expected = checkpoint.decode_linear("test", device, torch.bfloat16).float()
                    actual = checkpoint.decode_accumulation_linear(
                        "test", device, torch.bfloat16, expert_stream=True)
                    exact(actual, expected, "cuda_underflow")
                    # Independent CPU reference too, not only the old CUDA kernel.
                    exact(actual.cpu(), checkpoint._decode_linear_cpu(
                        "test", "cpu", torch.bfloat16).float(), "cuda_underflow_cpu")
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline-checkpoint-source")
    parser.add_argument("--baseline-sha256")
    parser.add_argument("--expert-prefix", action="append", default=[])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sizes", default="0,1,4,127,128,129,257,1024")
    parser.add_argument("--chunk-bytes", type=int, default=32 * 1024**2)
    parser.add_argument("--cache-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sizes = tuple(int(value) for value in args.sizes.split(","))
    if not sizes or min(sizes) < 0 or args.repeats < 1:
        parser.error("Nonnegative sizes and positive repeats required")
    report = {"cpu": cpu_gate(), "candidate_sha256": hashlib.sha256(
        Path(candidate.__file__).read_bytes()).hexdigest()}
    report["helper_sha256"] = hashlib.sha256(Path(
        sys.modules[decode_bf16_fp32.__module__].__file__).read_bytes()).hexdigest()
    report["precision_sha256"] = hashlib.sha256(Path(
        sys.modules[frozen_linear_fp32.__module__].__file__).read_bytes()).hexdigest()
    if not args.cpu_only:
        if not all((args.checkpoint, args.baseline_checkpoint_source,
                    args.baseline_sha256, args.expert_prefix)):
            parser.error("CUDA requires checkpoint, frozen baseline source/SHA256 and expert prefix")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        baseline, digest = load_baseline(args.baseline_checkpoint_source, args.baseline_sha256)
        report["baseline_sha256"] = digest
        report["cuda_underflow_cases"] = cuda_underflow_gate(device)
        generator = torch.Generator(device="cpu").manual_seed(1729)
        report["layers"] = [experts_gate(baseline, args.checkpoint, prefix, sizes,
                                          generator, device, args) for prefix in args.expert_prefix]
    report["status"] = "passed"
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
