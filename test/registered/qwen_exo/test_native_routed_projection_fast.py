"""Focused gate contracts; GPU probes require an explicit frozen baseline path.

CPU checks: pytest -q test/registered/qwen_exo/test_native_routed_projection_fast.py
GPU probes additionally require QWEN_EXO_ROUTED_BASELINE_SOURCE and SM120.
Real 7183/all-512 acceptance is the standalone verify_routed_projection_fast.py.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "routed_projection_gate", ROOT / "scripts/qwen_exo/verify_routed_projection_fast.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def test_defaults_cover_real_geometry_shapes_and_variants():
    args = gate.parser().parse_args(["--baseline-source", "frozen.py", "--base-profile", "base",
                                    "--adapter", "native.safetensors", "--output", "report.json"])
    assert args.layers == [16]
    assert args.sizes == [1, 4, 8, 9, 64, 65, 128, 129, 1024]
    assert (gate.EXPERTS, gate.HIDDEN, gate.INTERMEDIATE, gate.TOP_K) == (512, 2560, 640, 10)
    assert args.workloads == ["uniform", "skewed"]
    assert len(args.variants) == 7
    assert "auto:8:4" in args.variants
    assert not args.authorize_gpu
    assert all(gate.parse_variant(value) for value in args.variants)


@pytest.mark.parametrize("value", ["tiled", "tiled:8:4:2", "unknown:8:4", "tiled:7:4", "tiled:8:1",
                                 "tiled:8:8", "split_k:16:8", "baseline:4:8", "auto:8:8"])
def test_bad_variants_fail_closed(value):
    with pytest.raises(argparse.ArgumentTypeError):
        gate.parse_variant(value)


@pytest.mark.parametrize("kind", ["baseline", "tiled", "split_k", "auto"])
def test_constructor_rejects_eight_warps_before_cuda_access(kind):
    from qwen_exo_booster.native_routed_lora_serving import RoutedLoRA
    with pytest.raises(ValueError, match="four warps for exact reduction"):
        RoutedLoRA(None, {}, rank=4, alpha=8., layer_id=16,
                   projection_variant=kind, projection_bn=4, projection_warps=8)


@pytest.mark.parametrize("workload", ["uniform", "skewed", "padding"])
@pytest.mark.parametrize("size", [1, 4, 8, 9, 64, 128, 1024])
def test_route_workloads_are_deterministic_and_bounded(workload, size):
    x, ids, weights = gate.make_inputs(size, workload, 7183, device="cpu")
    repeated = gate.make_inputs(size, workload, 7183, device="cpu")
    assert all(torch.equal(a, b) for a, b in zip((x, ids, weights), repeated))
    assert x.shape == (size, 2560) and x.dtype == torch.bfloat16
    assert ids.shape == weights.shape == (size, 10)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert bool(((ids >= -1) & (ids < 512)).all())
    expected_sum = (ids >= 0).any(-1).float()
    torch.testing.assert_close(weights.sum(-1), expected_sum, rtol=1e-6, atol=1e-6)
    assert bool((weights[ids >= 0] > 0).all())
    gate.require_routes_cpu(ids, weights)
    if workload == "uniform":
        assert bool((ids.sort(-1).values[:, 1:] != ids.sort(-1).values[:, :-1]).all())
    elif workload == "skewed":
        assert bool((ids[:, 0] == ids[:, 1]).all())
        assert int(ids.max()) < 16
    else:
        assert bool((ids[:, -2:] == -1).all())
        assert bool((ids[-1] == -1).all())
        assert bool((weights[ids == -1] == 0).all())


@pytest.mark.parametrize("ids,weights", [([-1], [.1]), ([512], [0.]), ([-2], [0.]),
                                        ([0], [float("nan")]), ([0], [float("inf")]), ([0], [-.1])])
def test_route_validation_rejects_invalid_ids_padding_and_weights(ids, weights):
    with pytest.raises(gate.GateFailure):
        gate.require_routes_cpu(torch.tensor([ids], dtype=torch.int32), torch.tensor([weights]))


def test_exact_numerics_reject_even_single_bf16_ulp():
    expected = torch.ones(4, dtype=torch.bfloat16)
    assert gate.assert_numerics(expected, expected.clone())["unequal"] == 0
    actual = expected.clone()
    actual[0] = 1.0078125
    with pytest.raises(gate.GateFailure) as error:
        gate.assert_numerics(expected, actual)
    assert error.value.code == "numerical_mismatch"
    assert error.value.metadata == {"max_abs": .0078125, "unequal": 1, "elements": 4}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_numerics_reject_nonfinite(value):
    with pytest.raises(gate.GateFailure, match="output_nonfinite"):
        gate.assert_numerics(torch.tensor([value]), torch.tensor([value]))


def test_checkpoint_validation_rejects_zero_adapter_and_nonpositive_scale():
    with pytest.raises(gate.GateFailure, match="checkpoint_zero_adapter"):
        gate.require_tensor(torch.zeros(4, 8), (4, 8), torch.float32, nonzero=True)
    with pytest.raises(gate.GateFailure, match="checkpoint_nonpositive_scale"):
        gate.require_tensor(torch.tensor(0.), (), torch.float32, positive=True)
    with pytest.raises(gate.GateFailure, match="checkpoint_tensor_layout"):
        gate.require_tensor(torch.ones(4, 8, dtype=torch.float16), (4, 8), torch.float32)


def test_frozen_module_loaded_independently(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen.py"
    frozen.write_text("class RoutedLoRA:\n    marker = 'frozen'\n", encoding="utf-8")
    candidate_path = tmp_path / "candidate.py"
    candidate_path.write_text("# candidate identity\n", encoding="utf-8")
    candidate = SimpleNamespace(__file__=str(candidate_path), RoutedLoRA=object)
    monkeypatch.setattr(gate.importlib, "import_module", lambda name: candidate)
    baseline, selected, provenance = gate.load_modules(frozen)
    assert selected is candidate and baseline.RoutedLoRA.marker == "frozen"
    assert baseline.RoutedLoRA is not candidate.RoutedLoRA
    assert provenance["baseline_sha256"] == gate.sha256_file(frozen)
    assert provenance["candidate_sha256"] == gate.sha256_file(candidate_path)
    with pytest.raises(gate.GateFailure, match="baseline_is_candidate"):
        gate.load_modules(candidate_path)


def test_no_authorization_fails_before_cuda_access(monkeypatch):
    def forbidden():
        raise AssertionError("GPU must not be inspected")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    with pytest.raises(gate.GateFailure, match="gpu_not_authorized"):
        gate.run(SimpleNamespace(authorize_gpu=False), {})


def test_failure_report_redacts_exception_text(tmp_path, monkeypatch, capsys):
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["gate", "--baseline-source", "baseline.py", "--base-profile", "base",
                                     "--adapter", "adapter", "--output", str(output)])
    def fail(args, report):
        raise RuntimeError("SECRET_TENSOR_CONTENT_MUST_NOT_ESCAPE")
    monkeypatch.setattr(gate, "run", fail)
    assert gate.main() == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["error"]["type"] == "RuntimeError"
    assert report["error"]["first_line"] == "[redacted identifier]"
    assert report["error"]["frames"][-1]["function"] == "fail"
    assert all(set(frame) == {"file", "function", "line"} for frame in report["error"]["frames"])
    assert "SECRET_TENSOR" not in output.read_text(encoding="utf-8")
    assert "SECRET_TENSOR" not in capsys.readouterr().out


def test_failure_metadata_preserves_runtime_diagnostic_without_tensor_or_source():
    error = RuntimeError("CUDA error: operation not permitted when stream is capturing\nreturn tensor([99.5])")
    metadata = gate.failure_metadata(error)
    assert metadata["first_line"] == "CUDA error: operation not permitted when stream is capturing"
    assert "99.5" not in json.dumps(metadata)
    assert gate.failure_metadata(RuntimeError("invalid tensor([99.5, 77.3])"))["first_line"] == "invalid [tensor contents redacted]"
    assert gate.failure_metadata(RuntimeError("shape '[1, 10]' is invalid for input of size 9"))["first_line"] == "shape '[1, 10]' is invalid for input of size 9"


@pytest.mark.parametrize("variant", gate.VARIANTS)
@pytest.mark.parametrize("tokens,h,i,e,top", [(9, 2560, 640, 12, 10), (65, 80, 48, 4, 3)])
def test_candidate_whole_projection_and_changed_graph_against_frozen(variant, tokens, h, i, e, top):
    source = os.environ.get("QWEN_EXO_ROUTED_BASELINE_SOURCE")
    if not source:
        pytest.skip("explicit frozen baseline source required for GPU authorization")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    baseline_module, candidate_module, _ = gate.load_modules(source)
    # Existing random packed/nonzero-adapter fixture, never dataset or full model.
    fixture_spec = importlib.util.spec_from_file_location(
        "routed_projection_fixture", Path(__file__).with_name("test_native_routed_lora_serving.py"))
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    layer, original, tensors, x, ids, weights = fixture._case(tokens=tokens, h=h, i=i, e=e, top=top)
    del original
    baseline = baseline_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16)
    candidate = candidate_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16,
                                            **gate.parse_variant(variant))
    baseline.finalize()
    candidate.finalize()
    with torch.no_grad():
        gate.assert_numerics(baseline.forward_gpu(x, ids, weights), candidate.forward_gpu(x, ids, weights))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                candidate.forward_gpu(x, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        gate.require_routes_cpu(ids, weights, e)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = candidate.forward_gpu(x, ids, weights)
        torch.cuda.current_stream().wait_stream(stream)
        for changed in ("input", "ids", "weights", "padding"):
            if changed == "input":
                x.copy_(torch.randn_like(x))
            elif changed == "ids":
                ids.add_(1).remainder_(e)
                ids[:, 1].copy_(ids[:, 0])
            elif changed == "weights":
                weights.mul_(.37)
            else:
                ids[:, -1] = -1
                ids[-1, :] = -1
                weights.masked_fill_(ids == -1, 0.)
            gate.require_routes_cpu(ids, weights, e)
            graph.replay()
            gate.assert_numerics(baseline.forward_gpu(x, ids, weights), captured)
        assert int(torch.count_nonzero(captured[-1])) == 0


@pytest.mark.parametrize("variant", [f"{kind}:{bn}:4"
    for kind in ("tiled", "split_k") for bn in (4, 8, 16, 32)] + ["auto:8:4"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("max_block_scale", [False, True])
def test_all_e2m1_codes_and_expert511_keep_debug_overflow_checks(variant, ids_dtype, max_block_scale):
    source = os.environ.get("QWEN_EXO_ROUTED_BASELINE_SOURCE")
    if not source:
        pytest.skip("explicit frozen baseline source required for GPU authorization")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    baseline_module, candidate_module, _ = gate.load_modules(source)
    fixture_spec = importlib.util.spec_from_file_location(
        "routed_projection_code_fixture", Path(__file__).with_name("test_native_routed_lora_serving.py"))
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    layer, original, tensors, x, ids, weights = fixture._case(tokens=1, h=32, i=16, e=512, top=10)
    del original
    if max_block_scale:
        # Largest finite E4M3 block scales; distinct positive global scales
        # keep composed outputs finite while exercising the decode boundary.
        for scales in (layer.w13_weight_scale, layer.w2_weight_scale):
            scales.copy_(torch.full(scales.shape, 448., dtype=torch.float32, device="cuda").to(scales.dtype))
        layer.w13_weight_scale_2[:, 0].fill_(1e-4)
        layer.w13_weight_scale_2[:, 1].fill_(2e-4)
        layer.w2_weight_scale_2.fill_(3e-4)
    # Both nibbles exercise all codes, especially negative codes 8..15. The
    # previous eager tl.where arm overflowed int32 for magnitudes 5..7 even
    # when that arm was not selected. Leave production debug=True untouched.
    codes = torch.arange(16, dtype=torch.int32, device="cuda")
    packed_codes = (codes | ((15 - codes) << 4)).to(torch.uint8)
    for packed in (layer.w13_weight, layer.w2_weight):
        packed.reshape(-1).copy_(packed_codes.repeat(packed.numel() // 16))
        assert torch.equal(torch.unique((packed & 15).to(torch.int32)), codes)
        assert torch.equal(torch.unique((packed >> 4).to(torch.int32)), codes)
    ids = torch.tensor([[511, 0, 1, 2, 3, 4, 5, 6, -1, 511]], dtype=ids_dtype, device="cuda")
    weights.masked_fill_(ids == -1, 0.)
    gate.require_routes_cpu(ids, weights, 512)
    # The frozen baseline accepts int64 at its Python boundary but its Triton
    # duplicate-reduction loop does not compile that dtype. Validate the bounded
    # IDs before casting ONLY the oracle; candidate must execute original int64.
    baseline_ids = ids.to(torch.int32)
    assert torch.equal(baseline_ids.to(ids.dtype), ids)
    baseline = baseline_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16)
    candidate = candidate_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16,
                                            **gate.parse_variant(variant))
    baseline.finalize()
    candidate.finalize()
    with torch.no_grad():
        expected = baseline.forward_gpu(x, baseline_ids, weights)
        actual = candidate.forward_gpu(x, ids, weights)
        torch.cuda.synchronize()  # Surface asynchronous device overflow assertions.
        gate.assert_numerics(expected, actual)


def test_auto_dispatch_is_per_forward_and_preserves_tail_policy_and_input_guards(monkeypatch):
    source = os.environ.get("QWEN_EXO_ROUTED_BASELINE_SOURCE")
    if not source:
        pytest.skip("explicit frozen baseline source required for GPU authorization")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("SM120 required")
    baseline_module, candidate_module, _ = gate.load_modules(source)
    fixture_spec = importlib.util.spec_from_file_location(
        "routed_projection_auto_fixture", Path(__file__).with_name("test_native_routed_lora_serving.py"))
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    layer, original, tensors, all_x, all_ids, all_weights = fixture._case(tokens=129, h=80, i=48, e=4, top=3)
    del original
    baseline = baseline_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16)
    candidate = candidate_module.RoutedLoRA(layer, tensors, rank=4, alpha=8., layer_id=16,
                                            projection_variant="auto", projection_bn=32, projection_warps=4)
    baseline.finalize()
    candidate.finalize()
    calls = []
    projection = candidate._project_base
    def record_projection(*args):
        calls.append(args[-2:])
        return projection(*args)
    monkeypatch.setattr(candidate, "_project_base", record_projection)
    with torch.no_grad():
        # Reuse the SAME object across threshold crossings and after tail chunks.
        # Configured BN32 must be ignored by auto, without mutating that setting.
        for size in (1, 4, 5, 65, 129, 1):
            x, ids, weights = all_x[:size], all_ids[:size], all_weights[:size]
            gate.require_routes_cpu(ids, weights, 4)
            calls.clear()
            actual = candidate.forward_gpu(x, ids, weights)
            expected_choice = ("split_k", 16) if size <= 4 else ("tiled", 8)
            assert calls == [expected_choice] * (3 * ((size + 63) // 64))
            assert (candidate.projection_variant, candidate.projection_bn, candidate.projection_warps) == ("auto", 32, 4)
            gate.assert_numerics(baseline.forward_gpu(x, ids, weights), actual)
        calls.clear()
        with pytest.raises(ValueError, match="routed hidden"):
            candidate.forward_gpu(x.float(), ids, weights)
        with pytest.raises(ValueError, match="routed hidden"):
            candidate.forward_gpu(torch.empty((1, 160), dtype=x.dtype, device=x.device)[:, ::2], ids, weights)
        with pytest.raises(ValueError, match="invalid standard routed topk"):
            candidate.forward_gpu(x, ids[:, :-1], weights)
        with pytest.raises(ValueError, match="invalid standard routed topk"):
            candidate.forward_gpu(x, ids, weights.double())
        assert calls == []


def _load_reuse_gate(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/qwen_exo"))
    spec = importlib.util.spec_from_file_location(
        "routed_input_reuse_gate", ROOT / "scripts/qwen_exo/verify_routed_input_reuse.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reuse_gate_requires_authorization_before_cuda_access(monkeypatch):
    reuse_gate = _load_reuse_gate(monkeypatch)
    def forbidden():
        raise AssertionError("GPU must not be inspected without authorization")
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    with pytest.raises(reuse_gate.reference.GateFailure, match="gpu_not_authorized"):
        reuse_gate.run(SimpleNamespace(authorize_gpu=False), {})


@pytest.mark.parametrize("finish", [False, True])
def test_reuse_gate_switches_are_module_local(monkeypatch, finish):
    reuse_gate = _load_reuse_gate(monkeypatch)
    original_reuse = reuse_gate.decode.native_routed_input_reuse_enabled
    original_finish = reuse_gate.decode.native_routed_finish_fusion_enabled
    before = dict(os.environ)
    oracle = reuse_gate.isolated_variant(reuse_gate.decode, False, finish)
    candidate = reuse_gate.isolated_variant(reuse_gate.decode, True, finish)
    assert not oracle.native_routed_input_reuse_enabled()
    assert candidate.native_routed_input_reuse_enabled()
    assert oracle.native_routed_finish_fusion_enabled() is finish
    assert candidate.native_routed_finish_fusion_enabled() is finish
    assert reuse_gate.decode.native_routed_input_reuse_enabled is original_reuse
    assert reuse_gate.decode.native_routed_finish_fusion_enabled is original_finish
    assert dict(os.environ) == before
