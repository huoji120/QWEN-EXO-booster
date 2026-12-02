"""Default-off training GEMM gate; GPU execution requires explicit opt-in."""
import os

import pytest
import torch
from torch.nn import functional as F

from qwen_exo_booster import native_mid_lora_precision as precision
from qwen_exo_booster import native_mid_lora_frozen_tensorcore as candidate


def test_default_path_never_dispatches_candidate(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("default path must not try candidate")
    monkeypatch.setattr(precision, "try_projection", forbidden)
    x = torch.randn(129, 17, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(23, 17, dtype=torch.bfloat16)
    b = torch.randn(23, dtype=torch.float32)
    dy = torch.randn(129, 23, dtype=torch.bfloat16)
    y = precision.frozen_linear_fp32(x, w, b)
    expected = torch.cat([F.linear(part.float(), w.float(), b).to(x.dtype)
                          for part in x.detach().split(128)])
    assert torch.equal(y, expected)
    y.backward(dy)
    dx = torch.cat([part.float().matmul(w.float()).to(x.dtype) for part in dy.split(128)])
    assert torch.equal(x.grad, dx)


def test_empty_admission_is_cpu_oracle_and_scope_restores():
    assert candidate.current_admission() is None
    admission = candidate.ExactShapeAdmission(frozenset())
    x = torch.randn(2, 7, dtype=torch.bfloat16)
    w = torch.randn(11, 7, dtype=torch.bfloat16)
    expected = precision.frozen_linear_fp32(x, w)
    with pytest.raises(RuntimeError, match="scope_exit"):
        with candidate.use_exact_shape_candidate(admission):
            assert candidate.current_admission() is admission
            assert torch.equal(precision.frozen_linear_fp32(x, w), expected)
            raise RuntimeError("scope_exit")
    assert candidate.current_admission() is None


def test_forward_keeps_explicit_admission_for_later_backward(monkeypatch):
    admission = candidate.ExactShapeAdmission(frozenset())
    calls = []
    def probe(x, w, bias=None, *, backward=False, admission=None):
        calls.append((backward, admission, torch.is_grad_enabled()))
        return None
    monkeypatch.setattr(precision, "try_projection", probe)
    x = torch.randn(3, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(11, 7, dtype=torch.bfloat16)
    with candidate.use_exact_shape_candidate(admission):
        y = precision.frozen_linear_fp32(x, w)
    y.sum().backward()
    assert calls == [(False, admission, False), (True, admission, False)]
    assert candidate.current_admission() is None


def test_unknown_tail_never_partially_runs_candidate(monkeypatch):
    admission = candidate.ExactShapeAdmission(frozenset({128}))
    monkeypatch.setattr(candidate, "_eligible", lambda *args: True)
    monkeypatch.setattr(candidate, "_ieee_enabled", lambda: True)
    monkeypatch.setattr(candidate, "_key", lambda x, *args: x.shape[0])
    def forbidden(*args, **kwargs):
        raise AssertionError("unknown tail must reject before launching any chunk")
    monkeypatch.setattr(candidate, "candidate_chunk", forbidden)
    with torch.no_grad():
        assert candidate.try_projection(torch.zeros(129, 7), torch.zeros(11, 7),
                                        admission=admission) is None


def test_higher_order_and_trainable_base_are_not_candidate_paths():
    admission = candidate.ExactShapeAdmission(frozenset())
    assert candidate.try_projection(torch.zeros(1, 7), torch.zeros(11, 7),
                                    admission=admission) is None
    x = torch.zeros(1, 7, dtype=torch.bfloat16, requires_grad=True)
    w = torch.zeros(11, 7, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(ValueError, match="cannot_train_base"):
        precision.frozen_linear_fp32(x, w)


def test_bitwise_gate_rejects_signed_zero_and_nonfinite():
    assert not candidate._error(torch.tensor([-0.0]), torch.tensor([0.0]))["bitwise_equal"]
    assert not candidate._error(torch.tensor([float("inf")]),
                                torch.tensor([float("inf")]))["bitwise_equal"]
    assert candidate._error(torch.tensor([1.0]), torch.tensor([1.0]))["bitwise_equal"]


_GPU = os.environ.get("QWEN_EXO_TEST_FROZEN_MMA") == "1"


@pytest.mark.skipif(not _GPU, reason="explicit offline GPU authorization required")
@pytest.mark.parametrize("rows,n,k", [(1, 640, 2560), (127, 2560, 640),
                                      (128, 2560, 2560), (129, 640, 2560)])
@pytest.mark.parametrize("with_bias", [False, True])
def test_actual_geometry_gate_and_admitted_dispatch(rows, n, k, with_bias):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not candidate._ieee_enabled():
        pytest.fail("configure highest/TF32-off before invoking numerical gate")
    torch.manual_seed(7304)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, device="cuda", dtype=torch.float32) if with_bias else None
    dy = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    expected = precision.frozen_linear_fp32(x, w, b)
    expected_dx, = torch.autograd.grad(expected, x, dy)
    receipt, admission = candidate.gate_actual_projection(x.detach(), w, dy, b,
                                                         repeats=2, iterations=2)
    # A failed MMA comparison is valid experimental evidence, never tolerance
    # relaxation. Failed shapes fall back to the original IEEE oracle.
    assert len(receipt["chunks"]) == 2 * ((rows + 127) // 128)
    assert receipt["all_exact"] == (receipt["failed_shapes"] == 0)
    with candidate.use_exact_shape_candidate(admission):
        actual = precision.frozen_linear_fp32(x, w, b)
    actual_dx, = torch.autograd.grad(actual, x, dy)
    assert candidate._error(actual, expected)["bitwise_equal"]
    assert candidate._error(actual_dx, expected_dx)["bitwise_equal"]
    for row in receipt["chunks"]:
        assert row["fp32"]["finite"] and row["bf16"]["finite"]
        if "timing_B_C_B" in row:
            assert row["timing_B_C_B"]["speedup"] > 0


@pytest.mark.skipif(not _GPU, reason="explicit offline GPU authorization required")
def test_one_failed_repeated_shape_revokes_entire_admission(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not candidate._ieee_enabled():
        pytest.fail("configure highest/TF32-off before invoking numerical gate")
    x = torch.zeros(256, 32, device="cuda", dtype=torch.bfloat16)
    w = torch.zeros(32, 32, device="cuda", dtype=torch.bfloat16)
    dy = torch.zeros_like(x)
    original = candidate.candidate_chunk
    def corrupt_second_chunk(chunk, weight, bias=None, **kwargs):
        result = original(chunk, weight, bias, **kwargs)
        if chunk.storage_offset() > 0:
            result[0, 0] = 1
        return result
    monkeypatch.setattr(candidate, "candidate_chunk", corrupt_second_chunk)
    receipt, admission = candidate.gate_actual_projection(x, w, dy, repeats=1, iterations=1)
    assert receipt["failed_shapes"] == 2
    assert not admission.shapes
