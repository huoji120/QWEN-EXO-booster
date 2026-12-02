"""Process-local, fail-closed FLA configuration selection for pipeline parity.

Use the same context in every pipeline rank and in the serial reference. This
pins configuration selection, not the numerical determinism of arbitrary kernels.
No timed tuning, disk-cache selection, or compile-error fallback is performed.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import threading


_TRITON_VERSION = "3.8.0"
_FLA_VERSION = "0.6.0"
_TRITON_SHA = "119055c98dfef66a1ae8a72e4bdf44185993ee24902ced5086caa7f9de9cef16"
_FLA_SHA = "a8ffda1ca609efaf366207a87ad5002253d39fd4b5e1fd9446345245d110e6f9"
_LOCK = threading.RLock()
_ACTIVE = False


class KernelPolicyError(RuntimeError):
    """The installed runtime or a candidate cannot satisfy the fixed policy."""


def _plain(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) in (tuple, list):
        return [_plain(item) for item in value]
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _plain(value[key]) for key in sorted(value)}
    raise KernelPolicyError("noncanonical_kernel_configuration_value")


def _config(config):
    hook = config.pre_hook
    if hook is not None and not inspect.isfunction(hook):
        raise KernelPolicyError("unsupported_kernel_configuration_hook")
    if config.ir_override is not None:
        # A path alone does not identify the override's contents across hosts.
        raise KernelPolicyError("kernel_ir_override_requires_separate_content_admission")
    return {
        "kwargs": _plain(config.kwargs),
        "num_warps": _plain(config.num_warps),
        "num_stages": _plain(config.num_stages),
        "num_ctas": _plain(config.num_ctas),
        "maxnreg": _plain(config.maxnreg),
        "ir_override": None,
        "pre_hook": None if hook is None else hook.__module__ + "." + hook.__qualname__,
    }


def _argument(value):
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return {"shape": list(value.shape), "stride": list(value.stride()),
                "dtype": str(value.dtype), "device": str(value.device)}
    kind = type(value)
    if (kind.__module__, kind.__name__) in {
        ("torch", "dtype"), ("torch", "device"),
        ("triton.language.core", "dtype"),
    }:
        return {"type": kind.__module__ + "." + kind.__name__, "value": str(value)}
    return _plain(value)


class KernelPolicy:
    """Selection receipts contain shape/configuration metadata, never tensors."""

    def __init__(self):
        self.report = {
            "scope": "fla", "triton_version": _TRITON_VERSION,
            "fla_version": _FLA_VERSION,
            "source_hashes": {"triton_autotuner": _TRITON_SHA, "fla_cache": _FLA_SHA},
            "executions": 0, "failures": 0, "kernels": {},
        }

    def _run(self, tuner, original_run, *args, **kwargs):
        with _LOCK:
            old_nargs = tuner.nargs if hasattr(tuner, "nargs") else None
            old_configs = tuner.configs
            absent = object()
            old_best = getattr(tuner, "best_config", absent)
            tuner.nargs = dict(zip(tuner.arg_names, args))
            try:
                # Re-evaluate even when Triton's tuning key is unchanged: many
                # kernels omit sequence length or strides from that key.
                candidates = list(tuner.prune_configs(kwargs))
                if not candidates:
                    raise KernelPolicyError("no_valid_kernel_configuration")
                ordered = []
                hooks = {}
                for candidate in candidates:
                    metadata = _config(candidate)
                    key = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    if key in hooks and hooks[key] is not candidate.pre_hook:
                        raise KernelPolicyError("ambiguous_kernel_configuration_hooks")
                    hooks[key] = candidate.pre_hook
                    ordered.append((key, candidate, metadata))
                _, selected, metadata = min(ordered, key=lambda item: item[0])
                named = {**tuner.nargs, **kwargs}
                record = {
                    "kernel": tuner.base_fn.__module__ + "." + tuner.base_fn.__qualname__,
                    "config": metadata,
                    "candidate_count": len(old_configs),
                    "pruned_candidate_count": len(candidates),
                    "arguments": {name: _argument(named[name]) for name in tuner.arg_names if name in named},
                }
                record_key = hashlib.sha256(json.dumps(
                    record, sort_keys=True, separators=(",", ":"), allow_nan=False,
                ).encode()).hexdigest()
                record = self.report["kernels"].setdefault(record_key, record)
                record["executions"] = record.get("executions", 0) + 1
                self.report["executions"] += 1
                # The audited upstream single-config branch preserves the
                # configuration pre-hook and launch, without touching cache or
                # benchmark-only reset/restore hooks. Compile failures propagate.
                tuner.configs = [selected]
                try:
                    result = original_run(tuner, *args, **kwargs)
                except BaseException as exc:
                    record["failures"] = record.get("failures", 0) + 1
                    record["last_error_type"] = type(exc).__name__
                    self.report["failures"] += 1
                    raise
                record["successes"] = record.get("successes", 0) + 1
                return result
            finally:
                tuner.configs = old_configs
                tuner.nargs = old_nargs
                if old_best is absent:
                    if hasattr(tuner, "best_config"):
                        del tuner.best_config
                else:
                    tuner.best_config = old_best


def _check_source(module, version, expected_version, digest):
    if version != expected_version:
        raise KernelPolicyError("unsupported_kernel_runtime_version")
    path = inspect.getsourcefile(module)
    if path is None or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise KernelPolicyError("unsupported_kernel_runtime_source")


def _runtime():
    import triton
    from triton.runtime import autotuner
    from fla.ops.utils import cache

    _check_source(autotuner, triton.__version__, _TRITON_VERSION, _TRITON_SHA)
    _check_source(cache, importlib.metadata.version("fla-core"), _FLA_VERSION, _FLA_SHA)
    if str(inspect.signature(autotuner.Autotuner.run)) != "(self, *args, **kwargs)":
        raise KernelPolicyError("unsupported_autotuner_run_signature")
    if cache.CachedAutotuner.__bases__ != (autotuner.Autotuner,):
        raise KernelPolicyError("unsupported_fla_autotuner_hierarchy")
    pending = list(autotuner.Autotuner.__subclasses__())
    while pending:
        subclass = pending.pop()
        pending.extend(subclass.__subclasses__())
        if subclass is not cache.CachedAutotuner and (
            "run" in subclass.__dict__ or "prune_configs" in subclass.__dict__
        ):
            raise KernelPolicyError("unsupported_autotuner_subclass")
    return autotuner.Autotuner, cache.CachedAutotuner


@contextmanager
def deterministic_fla_kernels():
    """Yield a mutable aggregate report and restore FLA dispatch on context exit.

    Enter before FLA invocation and keep this context through backward and
    checkpoint recomputation. Native non-FLA Triton calls are left unchanged.
    Both ordinary and cache-aware FLA autotuners are covered. Repeated calls
    increment counters instead of appending duplicate telemetry. Candidate
    lists, hooks, best-config state and all tuning-cache entries are preserved.
    """
    global _ACTIVE
    with _LOCK:
        if _ACTIVE:
            raise KernelPolicyError("kernel_policy_already_active")
        base, fla = _runtime()
        original_run, original_fla_run = base.run, fla.run
        policy = KernelPolicy()

        def wrap(original_entry):
            def run(tuner, *args, **kwargs):
                if not tuner.base_fn.__module__.startswith("fla."):
                    return original_entry(tuner, *args, **kwargs)
                return policy._run(tuner, original_run, *args, **kwargs)
            return run

        base.run = wrap(original_run)
        fla.run = wrap(original_fla_run)
        _ACTIVE = True
    try:
        yield policy.report
    finally:
        with _LOCK:
            base.run = original_run
            fla.run = original_fla_run
            _ACTIVE = False
