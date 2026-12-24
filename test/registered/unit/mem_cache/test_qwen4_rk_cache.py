"""CPU acceptance for independent RK cache state and capacity accounting."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.layers.qwen4_rk_loop import prepare_rk_loop
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import NVFP4KVCacheMethod
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, MambaPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def _physical_config():
    return Qwen4ExpTextConfig(
        num_hidden_layers=48, full_attention_interval=4,
        hidden_size=16, num_attention_heads=4, num_key_value_heads=2,
        head_dim=256, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_key_head_dim=4, linear_value_head_dim=4, linear_conv_kernel_dim=4,
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
        indexer_budget=2048, indexer_compress_ratio=4,
        ple_layer_ids=[1, 9, 17, 33, 41],
    )


@pytest.fixture(params=[2, 4, 6])
def topology(request):
    config = _physical_config()
    model = Qwen4ExpForConditionalGeneration.__new__(Qwen4ExpForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model._qwen4_original_config = SimpleNamespace()
    core = torch.nn.Module()
    core.start_layer, core.end_layer = 0, 48
    layers = []
    for i, kind in enumerate(config.layers_block_type):
        layer = torch.nn.Module()
        layer.layer_id, layer.ple = i, None
        if kind == "linear_attention":
            layer.linear_attn = torch.nn.Module()
            layer.linear_attn.layer_id = i
            layer.linear_attn.attn = torch.nn.Module()
            layer.linear_attn.attn.layer_id = i
        else:
            layer.is_qsa = True
            layer.attn = torch.nn.Module()
            layer.attn.layer_id = i
            layer.attn.k_scale, layer.attn.v_scale = 0.25 + i, 0.5 + i
            layer.indexer = torch.nn.Module()
            layer.indexer.layer_id = i
        layers.append(layer)
    core.layers = torch.nn.ModuleList(layers)
    model.model = core
    cache = prepare_rk_loop(model, config, steps=request.param)
    return model, config, cache


def _pool_config(config, cache, *, loop=True, host=False, draft_layers=0):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=config, hf_text_config=config, linear_attn_registry_result=None,
            get_num_kv_heads=lambda _: 2, head_dim=256, v_head_dim=256,
        ),
        mambaish_config=cache,
        layer_info=SimpleNamespace(start_layer=0, end_layer=cache.num_hidden_layers if loop else 48,
                                   num_effective_layers=cache.num_hidden_layers if loop else 48),
        server_args=SimpleNamespace(qwen4_rk_loop=loop, qwen4_host_kv_cache=host,
                                    kv_cache_dtype="nvfp4", enable_dsa_cache_layer_split=False),
        is_draft_worker=False, use_mla_backend=False, kv_cache_dtype=torch.uint8,
        spec_algorithm=SpeculativeAlgorithm.EAGLE if draft_layers else SpeculativeAlgorithm.NONE,
        spec_aux_config=SimpleNamespace(eagle_draft_num_layers=draft_layers),
    )


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("draft_layers", [0, 1])
def test_loop_capacity_charges_one_qsa_layer_without_repeating_mtp(topology, host, draft_layers):
    _, physical, cache = topology
    kvc = _pool_config(physical, cache, host=host, draft_layers=draft_layers)
    with get_parallel().override(attn_tp_size=1), patch(
        "sglang.srt.model_executor.pool_configurator.is_float4_e2m1fn_x2", return_value=True
    ):
        configured = DefaultPoolConfigurator(kvc)
        baseline = DefaultPoolConfigurator(
            _pool_config(physical, physical, loop=False, host=host, draft_layers=draft_layers)
        )
    layers = len(cache.full_attention_layer_ids) + draft_layers
    # K+V: 2 heads * 256 dims * (half-byte payload + 1/16-byte block scale).
    raw = 576
    compressed_index = 128 * 2 // 4
    assert configured._cell_size == layers * (compressed_index if host else raw + compressed_index)
    assert baseline._cell_size == (12 + draft_layers) * (compressed_index if host else raw + compressed_index)
    if host:
        assert configured._host_raw_cell_size == layers * raw
        tokens, gpu_tokens, page = 4096, 512, 64
        budget = (tokens + page) * layers * compressed_index + (gpu_tokens + page) * layers * raw
        result = configured.calculate_pool_sizes(budget, page)
        result = configured.calculate_pool_sizes_from_max_tokens(tokens, page)
        assert result.max_total_num_tokens == tokens
        assert result.qwen4_gpu_kv_tokens == gpu_tokens


def test_loop_recurrent_cached_views_and_spec_snapshots_do_not_alias(topology):
    _, physical, cache = topology
    with get_parallel().override(attn_tp_size=1):
        base_params, params = physical.mamba2_cache_params, cache.mamba2_cache_params
    assert params.mamba_cache_per_req * 36 == base_params.mamba_cache_per_req * len(params.layers)
    assert cache.short_conv_layer_ids == physical.short_conv_layer_ids
    assert cache.ngram_context_len == physical.ngram_context_len
    assert cache.num_hidden_layers in (52, 60, 68) and physical.num_hidden_layers == 48
    layers = params.layers
    pool = MambaPool.__new__(MambaPool)
    pool.mamba_cache = MambaPool.SpeculativeState(
        conv=[torch.zeros(len(layers), 2, 3, 4)],
        temporal=torch.zeros(len(layers), 2, 2, 4, 4),
        intermediate_ssm=torch.zeros(len(layers), 2, 4, 2, 4, 4),
        intermediate_conv_window=[torch.zeros(len(layers), 2, 4, 3, 4)],
    )
    req = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
    req.mamba_map = {layer: index for index, layer in enumerate(layers)}
    req.mamba_pool, req.layer_transfer_counter = pool, None
    for logical_id in (slot for slot in layers if slot >= 48):
        physical_id = 22 + (logical_id - 48) % 4
        first, second = req.mamba2_layer_cache(physical_id), req.mamba2_layer_cache(logical_id)
        assert req.mamba2_layer_cache(logical_id) is second
        for old, new in ((first.conv[0], second.conv[0]), (first.temporal, second.temporal),
                         (first.intermediate_ssm, second.intermediate_ssm),
                         (first.intermediate_conv_window[0], second.intermediate_conv_window[0])):
            new.fill_(logical_id)
            assert torch.count_nonzero(old) == 0
            assert torch.all(new == logical_id)


def test_repeated_qsa_compressed_and_partial_verify_state_are_isolated(topology):
    _, _, cache = topology
    ids = cache.full_attention_layer_ids
    assert ids == [*range(3, 48, 4), *range(49, cache.num_hidden_layers, 4)]
    pool = QSATokenToKVPool.__new__(QSATokenToKVPool)
    pool.qsa_num_request_slots, pool.qsa_compress_ratio = 3, 4
    pool.qsa_index_kv_heads, pool.qsa_index_head_dim = 1, 4
    pool.full_attention_layer_id_mapping = {layer: i for i, layer in enumerate(ids)}
    pool._init_qsa_pending_state(len(ids), "cpu")
    pool.qsa_compressed_k_buffer_pool = [torch.zeros(8, 1, 4) for _ in ids]
    for layer in (23, *range(49, cache.num_hidden_layers, 4)):
        pool.set_qsa_compressed_k_buffer(layer, torch.tensor([2]), torch.full((1, 1, 4), layer))
        pool.get_qsa_key_state_buffer(layer).fill_(layer)
    slots, _ = pool.prepare_qsa_verify(
        torch.tensor([1, 1, 1, 1]), torch.tensor([3, 4, 5, 6]),
        torch.tensor([3]), torch.tensor([0]), 4,
    )
    for layer in (23, *range(49, cache.num_hidden_layers, 4)):
        pool.get_qsa_verify_key_state_buffer(layer)[slots] = layer + 100
    pool.commit_qsa_state_after_verify(torch.tensor([1]), torch.tensor([1]), torch.arange(4)[None], 4)
    for layer in (23, *range(49, cache.num_hidden_layers, 4)):
        assert torch.all(pool.get_qsa_compressed_k_buffer(layer)[2] == layer)
        live = pool.get_qsa_key_state_buffer(layer)
        assert torch.all(live[7] == layer + 100)
        assert torch.all(live[4:7] == layer)
        assert torch.all(live[8:12] == layer)


def test_nvfp4_global_scales_address_logical_slot_not_compact_offset(topology):
    model, _, _ = topology
    method = NVFP4KVCacheMethod(len(model.model.rk_loop_stages) // 4 + 12, "cpu", attention_backend="qsa")
    method.load_scales_from_model(model.model)
    for slot in range(49, 48 + len(model.model.rk_loop_stages), 4):
        assert method.get_bmm_scales(slot) == method.get_bmm_scales(23) == (23.25, 23.5)
    assert method.get_bmm_scales(47) == (47.25, 47.5)
    assert method.get_bmm_scales(12) == (1.0, 1.0)


def _args(**overrides):
    text = _physical_config()
    text.architectures = ["Qwen4ExpForConditionalGeneration"]
    args = dict(
        get_model_config=lambda: SimpleNamespace(hf_config=text), device="cuda",
        qwen4_rk_loop_steps=2,
        tp_size=1, pp_size=1, dp_size=1, ep_size=1, moe_dp_size=1, dcp_size=1,
        model_path="native", enable_lora=False, lora_paths=None,
        speculative_algorithm="EAGLE", speculative_draft_model_path="native",
        speculative_eagle_topk=1, max_speculative_num_draft_tokens=4,
        enable_unified_memory=False, enable_hierarchical_cache=False,
        enable_page_major_kv_layout=False, disaggregation_mode="null",
        qwen_exo_moe_cpu_offload=False, cpu_offload_gb=0, offload_group_size=0,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


@pytest.mark.parametrize("overrides,error", [
    ({"qwen4_rk_loop_steps": 3}, "steps must be 2, 4 or 6"),
    ({"qwen4_rk_loop_steps": 7}, "steps must be 2, 4 or 6"),
    ({"speculative_draft_model_path": "other"}, "native MTP"),
    ({"speculative_eagle_topk": 2}, "topk=1"),
    ({"max_speculative_num_draft_tokens": 5}, "candidate ring"),
    ({"max_speculative_num_draft_tokens": 0}, "candidate ring"),
    ({"speculative_algorithm": "DFLASH"}, "native EAGLE/MTP"),
    ({"tp_size": 2}, "single-rank"),
    ({"enable_page_major_kv_layout": True}, "local hybrid"),
])
def test_loop_rejects_unsupported_draft_and_pool_contracts(overrides, error):
    with pytest.raises(ValueError, match=error):
        ServerArgs._validate_qwen4_rk_loop(_args(**overrides))


def test_loop_native_state_namespace_cannot_adopt_old_artifacts(tmp_path):
    from qwen_exo_booster.hybrid_state import qwen_exo_model_state_directory, qwen_exo_topology_key

    args = SimpleNamespace(qwen_exo_state_dir=str(tmp_path), qwen_exo_backend="cuda",
                           tp_size=1, dtype="bfloat16", quantization="modelopt_fp4",
                           kv_cache_dtype="nvfp4", qwen4_rk_loop=False)
    old = qwen_exo_model_state_directory(args)
    old.mkdir(parents=True)
    (old / "native-bank.pt").write_bytes(b"old topology")
    args.qwen4_rk_loop = True
    new = qwen_exo_model_state_directory(args)
    assert new != old and not (new / "native-bank.pt").exists()
    assert new.name == qwen_exo_topology_key(
        backend="cuda", tp_size=1, dtype="bfloat16", quantization="modelopt_fp4",
        kv_cache_dtype="nvfp4", qwen4_rk_loop=True,
    )
    args.qwen4_rk_loop_steps = 4
    four = qwen_exo_model_state_directory(args)
    assert four != new and four.name.endswith("-qwen4-rk4-22-25-b05")
    args.qwen4_rk_loop_steps = 6
    six = qwen_exo_model_state_directory(args)
    assert six not in (four, new) and six.name.endswith("-qwen4-rk6-22-25-b05")
    args.qwen4_rk_loop = False
    assert qwen_exo_model_state_directory(args) == old
