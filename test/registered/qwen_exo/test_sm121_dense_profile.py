"""CPU-only contracts for the independent SM121 dense/head execution marker."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from qwen_exo_booster.fingerprint import ModelIdentity, _QWEN_EXO_LAYOUTS
from qwen_exo_booster.sm120_profile import SM120_PROFILE_KEY, SM120_PROFILE_MARKER
from qwen_exo_booster.sm121_dense_profile import (
    SM121_DENSE_PROFILE_KEY as KEY, SM121_DENSE_PROFILE_MARKER as MARKER,
    configure_sm121_dense_profile_arguments, enforce_sm121_dense_profile_runtime,
    sm121_dense_profile_enabled, sm121_dense_runtime_enabled,
    validate_sm121_dense_profile_args, validate_sm121_dense_profile_config,
)
from scripts.qwen_exo.build_sm121_dense_profile import build_profile
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def native_config(marked=True):
    text = copy.deepcopy(_QWEN_EXO_LAYOUTS["Qwen4ExpForConditionalGeneration"][0]["text_structure"])
    text.update(model_type="qwen4_exp_text", tie_word_embeddings=False,
        layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
        rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10000000},
        mtp={"hybrid": True, "num_hidden_layers": 1, "layer_types": ["full_attention"], "rope_theta": 10000000})
    config = {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
        "text_config": text, "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}
    if marked:
        config[KEY] = dict(MARKER)
        text[KEY] = dict(MARKER)
    return config


def valid_args():
    return SimpleNamespace(qwen_exo_sm121_dense_int8=True, enable_qwen_exo=True,
        quantization="modelopt_mixed", dtype="bfloat16", moe_runner_backend="marlin",
        speculative_algorithm="EAGLE", speculative_num_steps=3, speculative_eagle_topk=1,
        speculative_num_draft_tokens=4, speculative_use_rejection_sampling=True,
        speculative_accept_threshold_single=1.0, speculative_accept_threshold_acc=1.0)


@pytest.mark.parametrize("marker", [None, False, {}, {**MARKER, "schema": True},
    {**MARKER, "scope": "all"}, {**MARKER, "extra": 1}])
@pytest.mark.parametrize("nested", [False, True])
def test_explicit_invalid_markers_never_disable(marker, nested):
    config = {"text_config": {KEY: marker}} if nested else {KEY: marker}
    with pytest.raises(ValueError, match="marker"):
        sm121_dense_profile_enabled(config)


def test_marker_root_text_and_sm120_conflicts():
    assert not sm121_dense_profile_enabled({})
    assert sm121_dense_profile_enabled({KEY: dict(MARKER)})
    assert sm121_dense_profile_enabled({"text_config": {KEY: dict(MARKER)}})
    for old_marker in (None, SM120_PROFILE_MARKER):
        config = native_config()
        config[SM120_PROFILE_KEY] = old_marker
        with pytest.raises(ValueError, match="conflicts"):
            sm121_dense_profile_enabled(config)
    config = native_config()
    config["text_config"][KEY] = None
    with pytest.raises(ValueError):
        sm121_dense_profile_enabled(config)

def test_runtime_hf_quantization_normalization_keeps_raw_profile_strict():
    config = native_config()
    config["quantization_config"]["quant_method"] = "modelopt_mixed"
    with pytest.raises(ValueError, match="ModelOpt"):
        validate_sm121_dense_profile_config(config)
    validate_sm121_dense_profile_config(SimpleNamespace(**config))
    config["quantization_config"]["quant_method"] = "modelopt_fp4"
    with pytest.raises(ValueError, match="ModelOpt"):
        validate_sm121_dense_profile_config(SimpleNamespace(**config))



@pytest.mark.parametrize("field,value", [("tp_size", 2), ("pp_size", 2), ("dp_size", 2),
    ("ep_size", 2), ("moe_dp_size", 2), ("attn_cp_size", 2), ("dcp_size", 2),
    ("dtype", "float16"), ("dtype", "auto"), ("quantization", "modelopt_fp4"),
    ("qwen_exo_sm120_fast", True), ("enable_qwen_exo", False), ("enable_lora", True),
    ("enable_dp_lm_head", True), ("enable_fp32_lm_head", True), ("qwen_exo_moe_cpu_offload", True),
    ("cpu_offload_gb", 1), ("offload_group_size", 1), ("enable_unified_memory", True),
    ("qwen4_host_kv_cache", True), ("speculative_algorithm", "NEXTN"),
    ("speculative_num_steps", 4), ("speculative_eagle_topk", 2), ("speculative_num_draft_tokens", 5),
    ("speculative_use_rejection_sampling", False), ("speculative_accept_threshold_single", 0.9),
    ("speculative_accept_threshold_acc", 0.9)])
def test_invalid_runtime_contract(field, value):
    args = valid_args()
    validate_sm121_dense_profile_args(args)
    setattr(args, field, value)
    with pytest.raises(ValueError):
        validate_sm121_dense_profile_args(args)


def test_config_rejects_tied_head_and_dynamic_adapter():
    for field, value in (("tie_word_embeddings", True), ("torch_dtype", "float16"),
                         ("qwen_exo_runtime_lora", None)):
        config = native_config()
        config[field] = value
        with pytest.raises(ValueError):
            validate_sm121_dense_profile_config(config)


def test_device_guard_exact_sm121_without_resident_grid_requirement():
    with patch("sglang.srt.runtime_context.get_server_args", return_value=valid_args()), \
            patch("torch.cuda.is_available", return_value=True), \
            patch("torch.cuda.get_device_properties", side_effect=AssertionError("No HC grid dependency")):
        for capability in ((12, 0), (10, 0)):
            with patch("torch.cuda.get_device_capability", return_value=capability):
                with pytest.raises(ValueError, match="SM121 GPU"):
                    enforce_sm121_dense_profile_runtime(native_config())
        with patch("torch.cuda.get_device_capability", return_value=(12, 1)):
            assert enforce_sm121_dense_profile_runtime(native_config())
        with pytest.raises(ValueError, match="disagree"):
            enforce_sm121_dense_profile_runtime(native_config(False))


def test_offline_runtime_flag_is_safe_and_typed():
    with patch("sglang.srt.runtime_context.get_server_args", side_effect=ValueError("Global server args is not set yet!")):
        assert not sm121_dense_runtime_enabled()
    with patch("sglang.srt.runtime_context.get_server_args", return_value=valid_args()):
        assert sm121_dense_runtime_enabled()
    with patch("sglang.srt.runtime_context.get_server_args", side_effect=ValueError("unexpected")):
        with pytest.raises(ValueError, match="unexpected"):
            sm121_dense_runtime_enabled()


def test_normalization_preserves_native_binding_and_rejects_invalid_markers():
    from qwen_exo_booster.native_mid_lora_serving import _execution_base_config

    config = native_config()
    config["qwen_exo_native_mid_lora"] = {"adapter_sha256": "a" * 64}
    before = copy.deepcopy(config)
    assert _execution_base_config(config) == native_config(False)
    assert config == before
    config["text_config"][KEY] = None
    with pytest.raises(ValueError):
        _execution_base_config(config)


def test_builder_links_only_weights_preserves_binding_and_drops_stale_map(tmp_path):
    source, target = tmp_path / "source", tmp_path / "int8"
    source.mkdir()
    config = native_config(False)
    binding = {"adapter_path": str((source / "adapter.safetensors").resolve()), "adapter_sha256": "a" * 64}
    config["qwen_exo_native_mid_lora"] = binding
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (source / "weights.safetensors").write_bytes(b"unchanged weight fixture")
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.weight": "weights.safetensors"}}))
    (source / "tokenizer.json").write_text("unchanged tokenizer")
    (source / "draft-vocab.json").write_text("stale profile-bound map")
    before = (source / "config.json").read_bytes()
    # Manifest parser has its own tensor/hash suite; isolate the builder's filesystem contract.
    with patch("qwen_exo_booster.native_mid_lora_serving.load_manifest", return_value=object()) as gate:
        receipt = build_profile(source, target)
        gate.assert_called_once_with(source.resolve())
    assert (source / "config.json").read_bytes() == before
    assert (target / "weights.safetensors").samefile(source / "weights.safetensors")
    assert not (target / "tokenizer.json").samefile(source / "tokenizer.json")
    assert not (target / "draft-vocab.json").exists()
    built = json.loads((target / "config.json").read_text())
    assert built["qwen_exo_native_mid_lora"] == binding
    assert sm121_dense_profile_enabled(built)
    assert receipt["model_fingerprint"] == ModelIdentity.from_path(target).fingerprint
    assert receipt["model_fingerprint"] != ModelIdentity.from_path(source).fingerprint
    with pytest.raises(ValueError, match="existing"):
        build_profile(source, target)


def test_launcher_preserves_sampler_capacity_and_requires_rebound_map(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(native_config()))
    args = ["--model-path", str(tmp_path), "--enable-qwen-exo", "--max-running-requests", "4"]
    result = configure_sm121_dense_profile_arguments(args)
    assert "--qwen-exo-sm121-dense-int8" in result
    assert "--qwen-exo-sm120-fast" not in result
    assert "--speculative-use-rejection-sampling" in result
    assert result[result.index("--max-running-requests") + 1] == "4"
    assert "--qwen-exo-sm121-dense-int8" not in args
    for extra in (["--dtype", "float16"], ["--tp-size=2"], ["--enable-dp-lm-head"],
                  ["--qwen-exo-sm120-fast"], ["--speculative-num-steps", "4"],
                  ["--speculative-accept-threshold-single", "0.9"]):
        with pytest.raises(ValueError):
            configure_sm121_dense_profile_arguments(args + extra)
    with patch("sglang.srt.layers.qwen4_draft_head.load_draft_vocab_map", side_effect=ValueError("stale binding")):
        with pytest.raises(ValueError, match="stale binding"):
            configure_sm121_dense_profile_arguments(args + ["--speculative-token-map", "stale.json"])


def test_hf_config_retains_both_markers():
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig

    config = Qwen4ExpConfig.from_dict(native_config())
    assert sm121_dense_profile_enabled(config)
    assert sm121_dense_profile_enabled(config.text_config)


def test_builder_rejects_missing_native_manifest_without_creating_output(tmp_path):
    source, target = tmp_path / "source", tmp_path / "int8"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(native_config(False)))
    with patch("qwen_exo_booster.native_mid_lora_serving.load_manifest", return_value=None):
        with pytest.raises(ValueError, match="native LoRA source"):
            build_profile(source, target)
    assert not target.exists()


def test_unmarked_launch_cannot_enable_dense_flag(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(native_config(False)))
    args = ["--model-path", str(tmp_path), "--enable-qwen-exo"]
    assert configure_sm121_dense_profile_arguments(args) is args
    with pytest.raises(ValueError, match="marked"):
        configure_sm121_dense_profile_arguments(args + ["--qwen-exo-sm121-dense-int8"])
    with pytest.raises(ValueError, match="marked"):
        configure_sm121_dense_profile_arguments(["--qwen-exo-sm121-dense-int8"])


def test_draft_weight_identity_is_unchanged(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(native_config()))
    args = ["--model-path", str(tmp_path), "--enable-qwen-exo"]
    explicit = ["--speculative-draft-model-path", str(tmp_path),
                "--speculative-draft-model-quantization", "modelopt_mixed",
                "--speculative-moe-runner-backend", "triton"]
    result = configure_sm121_dense_profile_arguments(args + explicit)
    for option in explicit[::2]:
        assert result[result.index(option) + 1] == explicit[explicit.index(option) + 1]
    for extra in (["--speculative-draft-model-path", str(tmp_path / "different")],
                  ["--speculative-draft-model-quantization", "int8"],
                  ["--speculative-moe-runner-backend", "marlin"]):
        with pytest.raises(ValueError):
            configure_sm121_dense_profile_arguments(args + extra)


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_sm121_steps_preserve_exact_sampler_and_coherent_width(tmp_path, steps):
    config = native_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    result = configure_sm121_dense_profile_arguments([
        "--model-path", str(tmp_path), "--enable-qwen-exo",
        "--speculative-num-steps", str(steps),
    ])
    assert result[result.index("--speculative-num-steps") + 1] == str(steps)
    assert result[result.index("--speculative-num-draft-tokens") + 1] == str(steps + 1)
    assert "--speculative-use-rejection-sampling" in result
    args = valid_args()
    args.speculative_num_steps = steps
    args.speculative_num_draft_tokens = steps + 1
    validate_sm121_dense_profile_args(args, config)
    args.speculative_num_draft_tokens = steps + 2
    with pytest.raises(ValueError, match="verify width"):
        validate_sm121_dense_profile_args(args, config)


def test_mtp_ring_guard_uses_actual_model_geometry():
    from qwen_exo_booster.sm121_dense_profile import validate_sm121_mtp

    for ratio in (None, True, 1, 2, 3):
        with pytest.raises(ValueError, match="indexer_compress_ratio"):
            validate_sm121_mtp(3, 1, 4, {"text_config": {"indexer_compress_ratio": ratio}})
    validate_sm121_mtp(1, 1, 2, {"text_config": {"indexer_compress_ratio": 2}})
    for steps, topk, width in ((True, 1, 2), (0, 1, 1), (4, 1, 5), (2, 2, 3), (2, 1, 4)):
        with pytest.raises(ValueError):
            validate_sm121_mtp(steps, topk, width, native_config())


@pytest.fixture
def dense_update_model():
    import torch
    from sglang.srt.layers.quantization.sm120_dense import Sm120Int8LinearMethod

    model = torch.nn.Module()
    method = Sm120Int8LinearMethod()
    method.create_weights(model, 128, [2], 128, 2, torch.bfloat16)
    model.weight.data.fill_(0.25)
    method.process_weights_after_loading(model)
    # Standalone dense profile: no draft vocabulary snapshot or head TP binding.
    model.logits_processor = SimpleNamespace()
    return model, method


def test_bf16_online_copy_would_leave_int8_scales_stale(dense_update_model):
    import torch
    from sglang.srt.layers.quantization.sm120_dense import quantize_sm120_int8
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _model_load_weights_direct,
    )

    model, method = dense_update_model
    old_scales = model.sm120_weight_scale.clone()
    replacement = torch.full((2, 128), 1.5, dtype=torch.bfloat16)
    _model_load_weights_direct(model, [("weight", replacement)])
    method.process_weights_after_loading(model)
    assert model.weight.dtype == torch.int8
    assert torch.equal(model.weight, replacement.to(torch.int8))
    assert torch.equal(model.sm120_weight_scale, old_scales)
    expected_weight, expected_scales = quantize_sm120_int8(replacement)
    assert not torch.equal(model.weight, expected_weight)
    assert not torch.equal(model.sm120_weight_scale, expected_scales)


@pytest.mark.parametrize("source,load_format", [
    ("disk", "auto"), ("distributed", None),
    ("distributed", "flattened_bucket"), ("tensor", None),
    ("tensor", "direct"), ("tensor", "custom_loader"),
    ("tensor", "flattened_bucket"), ("ipc", None),
])
def test_sm121_runner_rejects_every_online_update_before_effects(
    dense_update_model, source, load_format,
):
    import torch
    from sglang.srt.model_executor.model_runner_components import weight_updater as module

    model, _ = dense_update_model
    original = {name: value.clone() for name, value in model.named_parameters()}
    config = SimpleNamespace(model_path="original", hf_config=native_config())
    get_model = Mock(return_value=model)
    effects = Mock(side_effect=AssertionError("update side effect"))
    updater = module.WeightUpdater(
        tp_rank=0, device="cpu", gpu_id=0, model_config=config,
        custom_weight_loaders={"custom_loader": True}, get_model=get_model,
        update_model_fields=effects, recapture_cuda_graph=effects,
        get_model_runner=effects,
    )
    with patch("sglang.srt.runtime_context.get_server_args", return_value=valid_args()), \
            patch.object(module, "get_available_gpu_memory", effects), \
            patch.object(module, "monkey_patch_torch_reductions", effects), \
            patch.object(module, "dynamic_import", effects), \
            patch.object(torch.distributed, "broadcast", effects):
        if source == "disk":
            result = updater.update_weights_from_disk("replacement", load_format, recapture_cuda_graph=True)
        elif source == "distributed":
            result = updater.update_weights_from_distributed(
                ["weight"], [torch.bfloat16], [(2, 128)], "missing", load_format,
            )
        elif source == "tensor":
            result = updater.update_weights_from_tensor([], load_format)
        else:
            result = updater.update_weights_from_ipc(SimpleNamespace())
    assert result[0] is False and "SM121 dense INT8" in result[1]
    assert config.model_path == "original"
    assert updater._model_update_group == {}
    get_model.assert_not_called()
    effects.assert_not_called()
    for name, value in model.named_parameters():
        assert torch.equal(value, original[name])


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("source", ["disk", "distributed", "tensor", "ipc"])
def test_sm121_scheduler_update_guard_precedes_worker_cache_and_barrier(enabled, source):
    import torch
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

    worker_update = Mock(return_value=(True, "updated"))
    worker = SimpleNamespace(**{f"update_weights_from_{source}": worker_update})
    flush_cache = Mock(return_value=True)
    metrics = Mock()
    manager = SchedulerWeightUpdaterManager(
        tp_worker=worker, draft_worker=None, tp_cpu_group=None,
        memory_saver_adapter=None, flush_cache=flush_cache,
        is_fully_idle=lambda: True, metrics_collector=metrics,
    )
    request = SimpleNamespace(disable_draft_model=False, flush_cache=True, torch_empty_cache=False)
    args = valid_args()
    args.qwen_exo_sm121_dense_int8 = enabled
    with patch("sglang.srt.runtime_context.get_server_args", return_value=args), \
            patch.object(torch.distributed, "barrier") as barrier:
        result = getattr(manager, f"update_weights_from_{source}")(request)
    assert result.success is not enabled
    if enabled:
        assert "SM121 dense INT8" in result.message
        worker_update.assert_not_called()
        flush_cache.assert_not_called()
        metrics.observe_weight_load.assert_not_called()
        barrier.assert_not_called()
    else:
        worker_update.assert_called_once_with(request)
        flush_cache.assert_called_once_with(empty_cache=False)
        metrics.observe_weight_load.assert_called_once()
        assert barrier.call_count == int(source in {"tensor", "ipc"})


def test_non_sm121_runner_keeps_direct_bf16_updates():
    import torch
    from sglang.srt.model_executor.model_runner_components import weight_updater as module

    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(
        torch.zeros((2, 128), dtype=torch.bfloat16), requires_grad=False,
    ))
    updater = module.WeightUpdater(
        tp_rank=0, device="cpu", gpu_id=0, model_config=SimpleNamespace(),
        custom_weight_loaders={}, get_model=lambda: model,
        update_model_fields=Mock(), recapture_cuda_graph=Mock(), get_model_runner=Mock(),
    )
    replacement = torch.full((2, 128), 1.5, dtype=torch.bfloat16)
    with patch("sglang.srt.runtime_context.get_server_args", return_value=SimpleNamespace()), \
            patch.object(module, "monkey_patch_torch_reductions"), \
            patch.object(torch, "get_device_module", return_value=SimpleNamespace(current_device=lambda: "cpu")):
        result = updater.update_weights_from_tensor([("weight", replacement)], "direct")
    assert result == (True, "Success")
    assert model.weight.dtype == torch.bfloat16
    assert torch.equal(model.weight, replacement)
