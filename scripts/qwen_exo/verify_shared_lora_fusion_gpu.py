#!/usr/bin/env python3
"""Standalone shared-LoRA numerical/latency gate; never starts a model/service.

Run in the selected candidate PYTHONPATH. Optional --adapter and --base-profile
load only one layer's shared weights; no trajectory or request data is read.
Synthetic weights are clearly labeled and never constitute model acceptance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from torch import nn

from qwen_exo_booster import native_mid_lora_serving as serving
from qwen_exo_booster.native_shared_lora import try_native_shared_lora
from qwen_exo_booster.sm121_dense_profile import sm121_dense_runtime_enabled
from sglang.jit_kernel.activation import silu_and_mul
from sglang.jit_kernel.native_shared_lora import shared_lora_silu
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.quantization.sm120_dense import (
    apply_sm120_int8_linear, quantize_sm120_int8,
)


class Projection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        q, scales = quantize_sm120_int8(weight)
        self.register_buffer("weight", q)
        self.register_buffer("sm120_weight_scale", scales)
        self.sm120_group_size = 128
        self.tp_size = 1
        self.bias = None

    def forward(self, x):
        return apply_sm120_int8_linear(self, x), None


class Shared(nn.Module):
    def __init__(self, weights, adapters):
        super().__init__()
        self.gate_up_proj = Projection(torch.cat((weights["gate"], weights["up"])))
        self.down_proj = Projection(weights["down"])
        # Construct the real dispatch class without global server arguments.
        # This standalone benchmark explicitly selects its ordinary CUDA path.
        self.act_fn = SiluAndMul.__new__(SiluAndMul)
        nn.Module.__init__(self.act_fn)
        self.act_fn._forward_method = self.act_fn.forward_cuda
        for name, projection, suffix in (("gate", self.gate_up_proj, "_gate"),
                ("up", self.gate_up_proj, "_up"), ("down", self.down_proj, "")):
            a, b = adapters[name]
            projection.register_buffer(serving._BUFFER_A + suffix, a)
            projection.register_buffer(serving._BUFFER_B + suffix, b)
            projection.register_buffer(serving._BUFFER_B_BLOCKS + suffix,
                b.reshape(b.shape[0], 4, 8).permute(1, 0, 2).contiguous())
        gate_hook = serving._gate_up_hook(.5, "benchmark", "benchmark", "selected")
        down_hook = serving._residual_hook(.5, "benchmark", "benchmark", "selected")
        self.gate_up_proj.register_forward_hook(gate_hook, with_kwargs=True)
        self.down_proj.register_forward_hook(down_hook, with_kwargs=True)

    def baseline(self, x):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)[0]))[0]

    def forward(self, x):
        output = try_native_shared_lora(self, x)
        if output is None:
            raise RuntimeError("candidate fusion was not consumed")
        return output


def load_inputs(args):
    from safetensors import safe_open
    weights, adapters = {}, {}
    geometry = {"gate": (640, 2560), "up": (640, 2560), "down": (2560, 640)}
    if args.base_profile:
        root = Path(args.base_profile)
        index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        for name in geometry:
            key = f"model.language_model.layers.{args.layer}.mlp.shared_expert.{name}_proj.weight"
            with safe_open(root / index[key], framework="pt", device="cpu") as source:
                weights[name] = source.get_tensor(key).to(device="cuda")
    else:
        for name, (n, k) in geometry.items():
            weights[name] = (torch.randn(n, k, device="cuda") / k**.5).bfloat16()
    if args.adapter:
        with safe_open(args.adapter, framework="pt", device="cpu") as source:
            for name in geometry:
                prefix = f"model.layers.{args.layer}.mlp.shared_expert.{name}_proj.lora_"
                adapters[name] = tuple(source.get_tensor(prefix + suffix).cuda()
                                       for suffix in ("A", "B"))
    else:
        for name, (n, k) in geometry.items():
            adapters[name] = (torch.randn(32, k, device="cuda") * .02,
                              torch.randn(n, 32, device="cuda") * .02)
    for name, (n, k) in geometry.items():
        a, b = adapters[name]
        if (weights[name].dtype != torch.bfloat16 or weights[name].shape != (n, k)
                or a.dtype != torch.float32 or b.dtype != torch.float32
                or a.shape != (32, k) or b.shape != (n, 32)
                or not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item()
                or not torch.count_nonzero(a).item() or not torch.count_nonzero(b).item()):
            raise ValueError(f"invalid/nonfinite/zero adapter or base geometry: {name}")
    return weights, adapters


def assert_numerics(expected, actual):
    # Identical products and BF16 boundaries permit a strict bitwise gate;
    # do not relax this if a CUDA/activation implementation changes.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {"max_abs": float((actual.float() - expected.float()).abs().max()),
            "unequal": int(torch.count_nonzero(actual != expected))}


def elapsed(fn, iterations):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations


@torch.no_grad()
def run(args):
    capability = torch.cuda.get_device_capability()
    if capability != (12, 0) and not (
        capability == (12, 1) and sm121_dense_runtime_enabled()
    ):
        raise RuntimeError("SM120 or explicitly configured SM121 dense profile required")
    torch.manual_seed(args.seed)
    # Do not change TF32 or any serving precision settings to obtain a pass.
    weights, adapters = load_inputs(args)
    model = Shared(weights, adapters).eval()
    stream = torch.cuda.Stream()
    rows = []
    for size in args.sizes:
        base = torch.randn(size, 1280, device="cuda", dtype=torch.bfloat16)
        dg = torch.randn(size, 640, device="cuda") * .03
        du = torch.randn(size, 640, device="cuda") * .03
        base[0, 0], dg[0, 0] = 4., .0313
        ordinary = torch.cat((base[:, :640] + dg.bfloat16() * .5,
                              base[:, 640:] + du.bfloat16() * .5), dim=-1)
        epilogue = assert_numerics(silu_and_mul(ordinary), shared_lora_silu(base, dg, du, .5))
        x = torch.randn(size, 2560, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            model.baseline(x)
            model(x)
        torch.cuda.synchronize()
        eager = assert_numerics(model.baseline(x), model(x))
        baseline_graph, candidate_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Reuse one persistent capture stream for all sizes and both paths.
            with torch.cuda.graph(baseline_graph, stream=stream):
                baseline_output = model.baseline(x)
            with torch.cuda.graph(candidate_graph, stream=stream):
                candidate_output = model(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph_checks = []
        for amplitude in (.1, 1., 10.):
            x.copy_(torch.randn_like(x) * amplitude)
            baseline_graph.replay()
            candidate_graph.replay()
            graph_checks.append(assert_numerics(baseline_output, candidate_output))
            assert_numerics(model.baseline(x), candidate_output)
        timing = {}
        for mode, baseline, candidate in (
                ("eager", lambda: model.baseline(x), lambda: model(x)),
                ("graph", baseline_graph.replay, candidate_graph.replay)):
            before, candidate_us, after = [], [], []
            for _ in range(args.repeats):
                before.append(elapsed(baseline, args.iterations))
                candidate_us.append(elapsed(candidate, args.iterations))
                after.append(elapsed(baseline, args.iterations))
            base_us = statistics.median(before + after)
            fused_us = statistics.median(candidate_us)
            timing[mode] = {"baseline_us": base_us, "candidate_us": fused_us,
                            "speedup": base_us / fused_us,
                            "baseline_before_us": before, "candidate_samples_us": candidate_us,
                            "baseline_after_us": after}
        rows.append({"rows": size, "consumed": True, "eager": eager,
                     "epilogue": epilogue, "graph_replay": graph_checks, "timing": timing})
    return {"passed": True, "scope": "shared INT8 projections + nonzero LoRA + SwiGLU",
            "base_source": "checkpoint" if args.base_profile else "synthetic",
            "adapter_source": "checkpoint" if args.adapter else "synthetic",
            "adapter_sha256": sha256_file(args.adapter) if args.adapter else None,
            "layer": args.layer, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "source": str(Path(serving.__file__).resolve()), "measurements": rows}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--base-profile")
    parser.add_argument("--layer", type=int, default=16, choices=range(16, 32))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 4, 8, 9, 128, 1024])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7183)
    args = parser.parse_args()
    if min(args.sizes + [args.iterations, args.repeats]) <= 0:
        parser.error("sizes, iterations and repeats must be positive")
    try:
        result = run(args)
    except Exception as exc:
        Path(args.output).write_text(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        raise
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({"passed": True, "sizes": args.sizes, "output": args.output}))


if __name__ == "__main__":
    main()
