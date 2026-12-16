"""MAX soft bias preserves ordinary post-processor context and output limits."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.think_shaping import QWEN_EXO_THINK_SHAPING_KEY, ThinkShapingConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _manager(request, *, expanded_tokens=None, context_len=10000, validate_total=True):
    manager = TokenizerManager.__new__(TokenizerManager)
    manager.context_len = context_len
    manager.num_reserved_tokens = 2
    manager.max_req_input_len = None
    manager.allow_auto_truncate = True
    manager.validate_total_tokens = validate_total
    manager.is_generation = True
    manager.preferred_sampling_params = {}
    manager.sampling_params_class = SamplingParams
    manager.tokenizer = None
    manager.model_config = SimpleNamespace(
        vocab_size=32, hf_config=SimpleNamespace(architectures=[])
    )
    manager.server_args = SimpleNamespace(
        disable_radix_cache=True, language_only=False,
        limit_mm_data_per_request=None, disaggregation_transfer_backend=None,
        enable_return_hidden_states=False, enable_custom_logit_processor=False,
    )
    manager.rid_to_state = {
        request.rid: SimpleNamespace(time_stats=APIServerReqTimeStats())
    }
    manager.mm_processor = None
    if expanded_tokens is not None:
        manager.mm_processor = SimpleNamespace(process_mm_data_async=AsyncMock(
            return_value=SimpleNamespace(
                input_ids=[1] * expanded_tokens, token_type_ids=None, mm_items=[]
            )
        ))
    return manager


def _request(*, cap, shaping=True, visual=False, input_tokens=4):
    custom = {}
    if shaping:
        custom[QWEN_EXO_THINK_SHAPING_KEY] = ThinkShapingConfig(
            end_token_id=9, end_bias=-1.0, end_bias_decay_tokens=8192
        ).to_params()
    return GenerateReqInput(
        rid="max-context-test", input_ids=[1] * input_tokens,
        image_data=["synthetic-image"] if visual else None,
        sampling_params={"max_new_tokens": cap, "custom_params": custom},
    )


@pytest.mark.parametrize("cap", [10000, 8194, None])
@pytest.mark.parametrize("validate_total", [False, True])
def test_visual_expansion_keeps_normal_context_clipping(cap, validate_total):
    request = _request(cap=cap, visual=True)
    manager = _manager(request, expanded_tokens=1805, validate_total=validate_total)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert len(result.input_ids) == 1805
    expected = 8193 if validate_total and cap is not None else cap
    assert result.sampling_params.max_new_tokens == expected
    manager.mm_processor.process_mm_data_async.assert_awaited_once()


def test_visual_expansion_exact_budget_survives_automatic_output_truncation():
    request = _request(cap=10000, visual=True)
    manager = _manager(request, expanded_tokens=1804)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert len(result.input_ids) == 1804
    assert result.sampling_params.max_new_tokens == 8194
    assert result.mm_inputs is not None


@pytest.mark.parametrize("cap", [1, 16, 8192, 8193])
def test_explicit_short_cap_is_preserved(cap):
    request = _request(cap=cap)
    manager = _manager(request)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert result.sampling_params.max_new_tokens == cap
    assert result.sampling_params.min_new_tokens == 0


@pytest.mark.parametrize("shaping", [False, True])
def test_plain_and_shaped_requests_keep_small_output_caps(shaping):
    request = _request(cap=1, shaping=shaping, visual=True)
    manager = _manager(request, expanded_tokens=9000)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert result.sampling_params.max_new_tokens == 1
    assert len(result.input_ids) == 9000


def test_explicit_cap_and_effective_extended_context_are_preserved():
    request = _request(cap=499990, input_tokens=8)
    manager = _manager(request, context_len=500000)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert result.sampling_params.max_new_tokens == 499990
    assert len(result.input_ids) == 8


def test_embedding_only_prompt_preserves_short_output_cap():
    request = _request(cap=16)
    request.input_ids = None
    request.input_embeds = [[0.0]] * 1805
    manager = _manager(request)
    result = asyncio.run(manager._tokenize_one_request(request))
    assert result.sampling_params.max_new_tokens == 16
    assert len(result.input_embeds) == 1805


def test_preferred_shaping_preserves_short_caps_after_sampling_parameter_merge():
    request = _request(cap=16, shaping=False)
    request.sampling_params.pop("custom_params")
    manager = _manager(request)
    manager.preferred_sampling_params = {
        "custom_params": {QWEN_EXO_THINK_SHAPING_KEY: ThinkShapingConfig(
            end_token_id=9, end_bias=-1.0, end_bias_decay_tokens=8192
        ).to_params()}
    }
    result = asyncio.run(manager._tokenize_one_request(request))
    assert result.sampling_params.max_new_tokens == 16
    assert result.sampling_params.custom_params == manager.preferred_sampling_params["custom_params"]
