"""CPU-only protocol tests; no Triton import, compilation, CUDA or timing."""
from types import SimpleNamespace

import pytest

from qwen_exo_booster import native_pipeline_kernel_policy as policy


class Config:
    def __init__(self, block, *, warps=4, hook=None):
        self.kwargs = {"BLOCK": block}
        self.num_warps = warps
        self.num_stages = 3
        self.num_ctas = 1
        self.maxnreg = None
        self.ir_override = None
        self.pre_hook = hook


def kernel(N):
    return N

kernel.__module__ = "fla.test_kernels"


class Autotuner:
    def __init__(self, configs):
        self.configs = configs
        self.arg_names = ["N"]
        self.keys = []  # Deliberately does not encode changing sequence length.
        self.cache = {(): "unrelated-local-timed-winner"}
        self.nargs = None
        self.base_fn = kernel
        self.pruned_lengths = []
        self.calls = []
        self.fail = False
        self.pre_hook = lambda *a, **k: pytest.fail("benchmark reset hook executed")
        self.post_hook = lambda *a, **k: pytest.fail("benchmark restore hook executed")

    def prune_configs(self, kwargs):
        n = kwargs.get("N", self.nargs.get("N"))
        self.pruned_lengths.append(n)
        return [c for c in self.configs if c.kwargs["BLOCK"] >= n]

    def run(self, *args, **kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        if len(self.configs) != 1:
            raise AssertionError("timed autotuning or local cache selection occurred")
        selected = self.configs[0]
        self.best_config = selected
        if selected.pre_hook is not None:
            selected.pre_hook({**self.nargs, **kwargs, **selected.kwargs})
        self.calls.append(selected.kwargs["BLOCK"])
        if self.fail:
            raise ArithmeticError("kernel compile or launch failure")
        self.nargs = None
        return selected.kwargs["BLOCK"]


class CachedAutotuner(Autotuner):
    def run(self, *args, **kwargs):
        raise AssertionError("FLA local config fallback occurred")


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(policy, "_runtime", lambda: (Autotuner, CachedAutotuner))
    return Autotuner, CachedAutotuner


@pytest.mark.parametrize("kind", [Autotuner, CachedAutotuner])
def test_same_shape_ignores_local_cache_and_candidate_order(runtime, kind):
    a = kind([Config(8), Config(4)])
    b = kind([Config(4), Config(8)])
    b.cache[()] = "another-local-winner"
    originals = (a.configs, b.configs)
    with policy.deterministic_fla_kernels() as receipt:
        assert a.run(3) == b.run(N=3) == 4
        assert receipt["executions"] == 2
        assert len(receipt["kernels"]) == 1
        record = next(iter(receipt["kernels"].values()))
        assert record["pruned_candidate_count"] == 2
        assert record["successes"] == 2
    assert a.configs is originals[0] and b.configs is originals[1]
    assert a.cache[()] == "unrelated-local-timed-winner"
    assert b.cache[()] == "another-local-winner"


def test_unseen_long_shape_reprunes_even_with_same_tuning_key(runtime):
    tuner = Autotuner([Config(8), Config(4)])
    with policy.deterministic_fla_kernels() as receipt:
        assert tuner.run(3) == 4
        assert tuner.run(7) == 8
        assert tuner.pruned_lengths == [3, 7]
        assert [r["pruned_candidate_count"] for r in receipt["kernels"].values()] == [2, 1]
        with pytest.raises(policy.KernelPolicyError, match="no_valid"):
            tuner.run(262144)
    assert tuner.calls == [4, 8]


def test_pruning_also_applies_to_original_single_config(runtime):
    tuner = Autotuner([Config(4)])
    with policy.deterministic_fla_kernels():
        with pytest.raises(policy.KernelPolicyError, match="no_valid"):
            tuner.run(8)
    assert tuner.calls == []


def test_hooks_launch_errors_and_context_restoration(runtime):
    calls = []
    hook = lambda args: calls.append(args["BLOCK"])
    tuner = CachedAutotuner([Config(8, hook=hook), Config(4, hook=hook)])
    originals = (Autotuner.run, CachedAutotuner.run, tuner.configs)
    tuner.fail = True
    with pytest.raises(ArithmeticError, match="kernel compile"):
        with policy.deterministic_fla_kernels() as receipt:
            tuner.run(3)
    assert calls == [4]  # No probing other candidates or retrying execution.
    assert tuner.calls == [4]
    record = next(iter(receipt["kernels"].values()))
    assert record["failures"] == 1
    assert record["last_error_type"] == "ArithmeticError"
    assert Autotuner.run is originals[0]
    assert CachedAutotuner.run is originals[1]
    assert tuner.configs is originals[2]
    assert tuner.nargs is None
    assert not hasattr(tuner, "best_config")


def test_nested_context_rejected_and_late_instances_covered(runtime):
    original = Autotuner.run
    with policy.deterministic_fla_kernels():
        with pytest.raises(policy.KernelPolicyError, match="already_active"):
            with policy.deterministic_fla_kernels():
                pass
        assert Autotuner([Config(8), Config(4)]).run(3) == 4
    assert Autotuner.run is original


def test_ambiguous_hooks_and_ir_overrides_fail_closed(runtime):
    def make_hook():
        return lambda args: None
    tuner = Autotuner([Config(4, hook=make_hook()), Config(4, hook=make_hook())])
    with policy.deterministic_fla_kernels():
        with pytest.raises(policy.KernelPolicyError, match="ambiguous"):
            tuner.run(3)
        tuner.configs[0].ir_override = "/local/kernel.ptx"
        with pytest.raises(policy.KernelPolicyError, match="ir_override"):
            tuner.run(3)
    assert tuner.calls == []


def test_repeated_calls_aggregate_and_restore_best_config(runtime):
    tuner = Autotuner([Config(8), Config(4)])
    previous = Config(8)
    tuner.best_config = previous
    with policy.deterministic_fla_kernels() as receipt:
        for _ in range(100):
            assert tuner.run(3) == 4
        assert len(receipt["kernels"]) == 1
        assert receipt["executions"] == 100
        assert next(iter(receipt["kernels"].values()))["successes"] == 100
    assert tuner.best_config is previous


def test_non_fla_autotuners_keep_original_dispatch(runtime):
    def outside(N):
        return N
    tuner = Autotuner([Config(8)])
    tuner.base_fn = outside
    with policy.deterministic_fla_kernels() as receipt:
        assert tuner.run(3) == 8
        assert receipt["executions"] == 0
        assert not receipt["kernels"]
        assert tuner.pruned_lengths == []


def test_source_and_version_gate(monkeypatch, tmp_path):
    path = tmp_path / "runtime.py"
    path.write_bytes(b"audited source\n")
    module = SimpleNamespace()
    monkeypatch.setattr(policy.inspect, "getsourcefile", lambda _: str(path))
    digest = policy.hashlib.sha256(path.read_bytes()).hexdigest()
    policy._check_source(module, "3.8.0", "3.8.0", digest)
    with pytest.raises(policy.KernelPolicyError, match="version"):
        policy._check_source(module, "3.8.1", "3.8.0", digest)
    path.write_bytes(b"different source\n")
    with pytest.raises(policy.KernelPolicyError, match="source"):
        policy._check_source(module, "3.8.0", "3.8.0", digest)
