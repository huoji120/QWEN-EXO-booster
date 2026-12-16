import asyncio
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from qwen_exo_booster.think_shaping_policy import think_shaping_params
from qwen_exo_booster.config import QwenExoConfig, QwenExoFeatureFlags
from sglang.srt.entrypoints.openai.protocol import ResponsesRequest

from sglang.srt.entrypoints.context import SimpleContext
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req
from sglang.srt.sampling.sampling_params import QWEN_EXO_REASONING_BUDGET_KEY
from sglang.srt.sampling.think_shaping import QWEN_EXO_THINK_SHAPING_KEY, ThinkShapingConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

END = 99


def budget_req(output_ids, max_tokens=4):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(
            custom_params={
                QWEN_EXO_REASONING_BUDGET_KEY: {"end_token_id": END, "max_tokens": max_tokens}
            }
        ),
        output_ids=array("q", output_ids),
        finished_reason=None,
        finished_len=None,
    )


class ReasoningBudgetFinishTestCase(CustomTestCase):
    def test_open_reasoning_finishes_at_budget_trimming_speculative_overshoot(self):
        # A speculative step accepted 2 tokens past the 4-token budget.
        req = budget_req([10, 11, 12, 13, 14, 15])
        self.assertTrue(Req._reasoning_budget_exhausted(req))
        self.assertIsInstance(req.finished_reason, FINISH_LENGTH)
        self.assertEqual(req.finished_len, 4)

    def test_natural_reasoning_end_within_budget_keeps_generating(self):
        req = budget_req([10, END, 20, 21, 22, 23, 24])
        self.assertFalse(Req._reasoning_budget_exhausted(req))
        self.assertIsNone(req.finished_reason)

    def test_reasoning_end_past_budget_is_still_a_budget_finish(self):
        # </think> accepted in the overshoot beyond the budget does not count.
        req = budget_req([10, 11, 12, 13, END])
        self.assertTrue(Req._reasoning_budget_exhausted(req))
        self.assertEqual(req.finished_len, 4)

    def test_requests_without_budget_are_untouched(self):
        req = budget_req([10, 11, 12, 13, 14])
        req.sampling_params.custom_params = None
        self.assertFalse(Req._reasoning_budget_exhausted(req))


class FakeTokenizer:
    @staticmethod
    def encode(text, add_special_tokens=False):
        del add_special_tokens
        return [200 + index for index, _ in enumerate(str(text).split())]

    @staticmethod
    def decode(token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return "</think>" if list(token_ids) == [END] else ""


class FakeTokenizerManager:
    def __init__(self, outputs):
        self.tokenizer = FakeTokenizer()
        self.server_args = SimpleNamespace(incremental_streaming_output=False)
        self.model_config = SimpleNamespace(context_len=1024)
        self.num_reserved_tokens = 0
        self.outputs = list(outputs)
        self.requests = []

    def generate_request(self, request, _raw_request):
        self.requests.append(request)
        output = self.outputs[len(self.requests) - 1]

        async def generate():
            yield output

        return generate()


class FakeRuntime:
    reasoning_end_token_id = END
    max_reasoning_tokens = 4

    def reasoning_budget_for_effort(self, effort):
        return self.max_reasoning_tokens

    def __init__(self):
        self.cutoffs = []

    def register_generation_prompt(self, *_args, **_kwargs):
        pass

    def observe_generation_result(self, *_args, **_kwargs):
        pass

    def think_shaping_params(self, max_reasoning_tokens, *, requested_effort=None):
        if requested_effort is None:
            return {"end_token_id": END, "landing_end": max_reasoning_tokens}
        return think_shaping_params(
            config=tier_config(), end_token_id=END, suppress_ids=(3,),
            max_reasoning_tokens=max_reasoning_tokens, requested_effort=requested_effort,
        )

    def record_forced_reasoning_boundary(self, request_id, **kwargs):
        self.cutoffs.append((request_id, kwargs))


def run_generation(outputs, rid, *, runtime=None, response_request=None, output_limit=10):
    serving = object.__new__(OpenAIServingResponses)
    serving.use_harmony = False
    serving.reasoning_parser = "qwen3"
    serving.template_manager = SimpleNamespace(
        force_reasoning=False,
        reasoning_config=SimpleNamespace(
            special_case=None, toggle_param="enable_thinking", default_enabled=True,
        ),
    )
    serving.tokenizer_manager = FakeTokenizerManager(outputs)
    runtime = runtime or FakeRuntime()
    raw_request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime))
    )
    adapted_request = GenerateReqInput(
        input_ids=[1, 2], sampling_params={"max_new_tokens": output_limit}, stream=False, rid=rid
    )
    context = SimpleContext()

    async def collect():
        snapshots = []
        async for current in serving._generate_with_builtin_tools(
            rid, [1, 2], adapted_request, {"max_new_tokens": output_limit}, context,
            raw_request=raw_request,
            response_request=response_request,
        ):
            snapshots.append(dict(current.last_output))
        return snapshots

    return serving, runtime, context, asyncio.run(collect())


def tier_config(**overrides):
    return QwenExoConfig(
        state_directory=Path("."), knowledge_directory=Path("."),
        max_internal_fanout=8, max_internal_tokens=4096,
        observer_mode="off",
        feature_flags=QwenExoFeatureFlags(
            hybrid_prefix=True,
            capsule=False, observer=False,
        ),
        model_path="model", tp_size=1, **overrides,
    )


class ReasoningEffortTierTestCase(CustomTestCase):
    def test_requested_tiers_shape_without_a_default_hard_cap(self):
        config = tier_config(reasoning_mode="unlimited")
        for effort, expected in (
            ("min", 512), ("minimal", 512), ("low", 1024), ("medium", 4096),
            ("high", 8192), ("xhigh", 0), ("max", 0), ("none", 0),
        ):
            with self.subTest(effort=effort):
                runtime = FakeRuntime()
                runtime.config = config
                runtime.reasoning_budget_for_effort = config.reasoning_budget_for_effort
                request = ResponsesRequest(input="task", reasoning={"effort": effort})
                serving, _, _, _ = run_generation(
                    [{
                        "text": "<think>done</think>answer",
                        "output_ids": [10, END, 20],
                        "meta_info": {"finish_reason": {"type": "stop", "matched": 0}},
                    }],
                    "resp-tier", runtime=runtime, response_request=request, output_limit=10000,
                )
                params = serving.tokenizer_manager.requests[0].sampling_params
                self.assertEqual(params["max_new_tokens"], 10000)
                custom = params.get("custom_params") or {}
                self.assertNotIn(QWEN_EXO_REASONING_BUDGET_KEY, custom)
                if expected:
                    shaping = ThinkShapingConfig.from_params(custom[QWEN_EXO_THINK_SHAPING_KEY])
                    self.assertEqual(shaping.suppress_after, expected)
                    self.assertEqual(shaping.suppress_strength, 5.0)
                    self.assertEqual(shaping.landing_bias, 0.0)
                    self.assertEqual(shaping.row_bias(expected - 1), {})
                    self.assertEqual(shaping.row_bias(expected), {3: -5.0})
                elif effort == "max":
                    shaping = ThinkShapingConfig.from_params(custom[QWEN_EXO_THINK_SHAPING_KEY])
                    self.assertEqual(shaping.end_bias, -1.0)
                    self.assertEqual(shaping.end_bias_decay_tokens, 8192)
                    self.assertEqual(shaping.row_bias(0), {END: -1.0})
                    self.assertEqual(shaping.landing_bias, 0.0)
                    self.assertEqual(shaping.suppress_after, 0)
                else:
                    self.assertNotIn(QWEN_EXO_THINK_SHAPING_KEY, custom)
                self.assertEqual(request.reasoning.effort, effort)

    def test_smaller_request_output_limit_is_not_expanded_by_tier(self):
        runtime = FakeRuntime()
        runtime.reasoning_budget_for_effort = tier_config().reasoning_budget_for_effort
        serving, _, _, _ = run_generation(
            [{"text": "bounded", "output_ids": [10, 11],
              "meta_info": {"finish_reason": {"type": "length", "length": 2}}}],
            "resp-output-limit", runtime=runtime,
            response_request=ResponsesRequest(input="task", reasoning={"effort": "xhigh"}),
            output_limit=2,
        )
        params = serving.tokenizer_manager.requests[0].sampling_params
        self.assertEqual(params["max_new_tokens"], 2)
        self.assertNotIn(QWEN_EXO_REASONING_BUDGET_KEY, params.get("custom_params") or {})
        self.assertFalse(runtime.cutoffs)


class MaxEffortBudgetTestCase(CustomTestCase):
    def serving(self):
        serving = object.__new__(OpenAIServingResponses)
        serving.use_harmony = False
        serving.reasoning_parser = "qwen3"
        serving.default_sampling_params = {}
        serving.template_manager = SimpleNamespace(
            force_reasoning=False,
            reasoning_config=SimpleNamespace(
                special_case=None, toggle_param="enable_thinking", default_enabled=True,
            ),
        )
        return serving

    def test_context_and_explicit_output_limits(self):
        serving = self.serving()
        runtime = SimpleNamespace(max_output_tokens=4096)
        for available, limit, expected in (
            (20000, None, 20000), (20000, 10000, 10000),
            (10000, 20000, 10000), (8194, None, 8194), (20000, 8194, 8194),
            (8193, None, 8193), (8192, None, 8192), (0, None, 0),
            (20000, 0, 0), (20000, 1, 1), (20000, 8191, 8191),
        ):
            with self.subTest(available=available, limit=limit):
                request = ResponsesRequest(
                    input="task", reasoning={"effort": "max"}, max_output_tokens=limit,
                )
                params = serving._response_sampling_params(request, available, runtime, None)
                self.assertEqual(params["max_new_tokens"], expected)
        for effort in (None, "none", "min", "minimal", "low", "medium", "high", "xhigh"):
            request = ResponsesRequest(input="task", reasoning={"effort": effort})
            self.assertEqual(
                serving._response_sampling_params(request, 20000, runtime, None)["max_new_tokens"],
                4096,
            )
            request.max_output_tokens = 1
            self.assertEqual(
                serving._response_sampling_params(request, 20000, runtime, None)["max_new_tokens"], 1,
            )

    def test_max_accepts_explicit_reasoning_caps_with_ordinary_validation(self):
        serving = self.serving()
        runtime = FakeRuntime()
        for cap in (1, 8191, 8192, 8193, 100000):
            with self.subTest(cap=cap):
                request = ResponsesRequest(
                    input="task", reasoning={"effort": "max"},
                    qwen_exo={"max_reasoning_tokens": cap},
                )
                serving._validate_reasoning_controls(request, runtime)
                self.assertEqual(serving._reasoning_budget_for_request(request, runtime), cap)
                with self.assertRaisesRegex(ValueError, "supported QWEN-EXO reasoning runtime"):
                    serving._validate_reasoning_controls(request, None)
        for controls in (None, {}, {"max_reasoning_tokens": None}):
            request = ResponsesRequest(input="task", reasoning={"effort": "max"}, qwen_exo=controls)
            serving._validate_reasoning_controls(request, None)
            self.assertEqual(serving._reasoning_budget_for_request(request, runtime), 0)

    def test_max_preserves_stop_controls_and_explicit_thinking_off(self):
        serving = self.serving()
        runtime = SimpleNamespace(max_output_tokens=4096)
        request = ResponsesRequest(input="task", reasoning={"effort": "max"}, stop="done")
        params = serving._response_sampling_params(request, 2, runtime, None)
        self.assertEqual(params["stop"], "done")
        self.assertEqual(params["max_new_tokens"], 2)
        serving.default_sampling_params = {"stop_regex": "finished"}
        self.assertEqual(serving._response_sampling_params(request, 2, runtime, None)["stop_regex"], "finished")
        # Responses uses effort=none for explicit off; Chat also exposes
        # enable_thinking, covered in test_serving_chat.
        disabled = ResponsesRequest(input="task", reasoning={"effort": "none"})
        generated, runtime, _, _ = run_generation(
            [{"text": "answer", "output_ids": [20], "meta_info": {"finish_reason": {"type": "stop"}}}],
            "resp-off", response_request=disabled, output_limit=1,
        )
        custom = generated.tokenizer_manager.requests[0].sampling_params.get("custom_params") or {}
        self.assertNotIn(QWEN_EXO_THINK_SHAPING_KEY, custom)
        self.assertFalse(runtime.cutoffs)
        self.assertEqual(disabled._qwen_exo_reasoning_tokens_consumed, 0)

    def test_generated_think_counts_across_internal_passes_without_restarting_decay(self):
        request = ResponsesRequest(input="task", reasoning={"effort": "max"})
        # Count generated THINK, not historical prompt or synthetic tokens.
        partial = {"text": "thinking", "output_ids": [10] * 4096,
                   "meta_info": {"finish_reason": {"type": "length"}}}
        serving, runtime, _, _ = run_generation(
            [partial], "resp-max", response_request=request, output_limit=20000,
        )
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 4096)
        natural = {"text": "reason</think>answer", "output_ids": [10] * 4096 + [END, 20],
                   "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}
        serving, _, _, _ = run_generation(
            [natural], "resp-max", runtime=runtime, response_request=request, output_limit=15904,
        )
        custom = serving.tokenizer_manager.requests[0].sampling_params["custom_params"]
        shaping = ThinkShapingConfig.from_params(custom[QWEN_EXO_THINK_SHAPING_KEY])
        self.assertEqual(shaping.generated_think_tokens_offset, 4096)
        self.assertEqual(shaping.row_bias(0), {END: -0.5})
        self.assertNotIn(QWEN_EXO_REASONING_BUDGET_KEY, custom)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 8192)
        serving, _, _, _ = run_generation(
            [natural], "resp-max", runtime=runtime, response_request=request, output_limit=10000,
        )
        custom = serving.tokenizer_manager.requests[0].sampling_params.get("custom_params") or {}
        shaping = ThinkShapingConfig.from_params(custom[QWEN_EXO_THINK_SHAPING_KEY])
        self.assertEqual(shaping.row_bias(0).get(END, 0.0), 0.0)
        self.assertFalse(runtime.cutoffs)
        fresh = ResponsesRequest(input="next turn", reasoning={"effort": "max"})
        serving, _, _, _ = run_generation(
            [natural], "resp-new", response_request=fresh, output_limit=20000,
        )
        custom = serving.tokenizer_manager.requests[0].sampling_params["custom_params"]
        self.assertEqual(custom[QWEN_EXO_THINK_SHAPING_KEY]["generated_think_tokens_offset"], 0)

    def test_max_short_explicit_reasoning_cap_uses_existing_forced_boundary(self):
        request = ResponsesRequest(input="task", reasoning={"effort": "max"}, qwen_exo={"max_reasoning_tokens": 2})
        serving, runtime, _, snapshots = run_generation(
            [{"text": "thinking", "output_ids": [10, 11], "meta_info": {"finish_reason": {"type": "length"}}}],
            "resp-soft-cap", response_request=request, output_limit=3,
        )
        params = serving.tokenizer_manager.requests[0].sampling_params
        self.assertEqual(params["max_new_tokens"], 3)
        self.assertEqual(params["custom_params"][QWEN_EXO_REASONING_BUDGET_KEY]["max_tokens"], 2)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 2)
        self.assertEqual(len(serving.tokenizer_manager.requests), 1)
        self.assertEqual(snapshots[-1]["meta_info"]["finish_reason"]["type"], "length")


class MaxMemoryContinuationTestCase(CustomTestCase):
    def test_early_natural_close_and_tool_rounds_preserve_decay_and_output_limits(self):
        import tempfile
        from test_memory_tool_rounds import (
            ChatMLTokenizer, IM_END, make_serving,
        )
        from sglang.srt.entrypoints.openai.tool_server import FileMemoryToolServer

        class Runtime(FakeRuntime):
            async def record_memory_tool_round(self, *args):
                pass

        class ExactTokenizer(ChatMLTokenizer):
            def get_added_vocab(self):
                return {"</think>": END}

            def convert_tokens_to_ids(self, token):
                return END if token == "</think>" else super().convert_tokens_to_ids(token)

            def decode(self, ids, **kwargs):
                return "".join(
                    "r" if token == 10 else "</think>" if token == END
                    else super(ExactTokenizer, self).decode([token])
                    for token in ids
                )

        tokenizer = ExactTokenizer()
        call = (
            "<tool_call>\n<function=qwen_exo_memory_search>\n"
            "<parameter=pattern>\nhello\n</parameter>\n</function>\n</tool_call>"
        )
        call_ids = [10] * 2 + [END] + tokenizer.encode(call) + [IM_END]
        first = {
            "text": "rr</think>" + call, "output_ids": call_ids,
            "meta_info": {"finish_reason": {"type": "stop", "matched": IM_END},
                          "prompt_tokens": 20, "completion_tokens": len(call_ids)},
        }
        answer = {"text": "r</think>answer", "output_ids": [10, END, 20, IM_END],
                  "meta_info": {"finish_reason": {"type": "stop", "matched": IM_END},
                                "prompt_tokens": 9000, "completion_tokens": 4}}
        prompt = tokenizer.encode("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n")
        for mode, incremental in (
            (mode, incremental)
            for mode in ("continue", "output_exhausted", "context_exhausted")
            for incremental in (False, True)
        ):
            with self.subTest(mode=mode, incremental=incremental), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "knowledge"
                root.mkdir()
                tool_server = FileMemoryToolServer(root, Path(temp) / "state")
                serving = make_serving(tool_server, [first, answer])
                serving.tokenizer_manager.tokenizer = tokenizer
                serving.tokenizer_manager.server_args.incremental_streaming_output = incremental
                if mode == "context_exhausted":
                    serving.tokenizer_manager.model_config.context_len = len(prompt) + len(call_ids) + 1
                limit = len(call_ids) if mode == "output_exhausted" else 20000
                params = {"max_new_tokens": limit}
                request = ResponsesRequest(model="m", input="q", reasoning={"effort": "max"})
                runtime = Runtime()
                raw = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime)))
                context = SimpleContext()

                async def collect():
                    return [dict(ctx.last_output) async for ctx in serving._generate_with_memory_tools(
                        request.request_id, prompt,
                        GenerateReqInput(input_ids=prompt, sampling_params=params,
                                         stream=incremental, rid=request.request_id),
                        params, context, raw_request=raw, response_request=request,
                        priority=None, prompt_encoding=None,
                    )]

                chunks = asyncio.run(collect())
                if incremental:
                    self.assertEqual(
                        sum(len(chunk.get("output_ids") or []) for chunk in chunks),
                        len(call_ids) + (4 if mode == "continue" else 0),
                    )
                sent = serving.tokenizer_manager.requests
                self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 3 if mode == "continue" else 2)
                self.assertEqual(len(sent), 2 if mode == "continue" else 1)
                self.assertFalse(runtime.cutoffs)
                if mode == "continue":
                    self.assertEqual(sent[1].sampling_params["max_new_tokens"], limit - len(call_ids))
                    shaping = sent[1].sampling_params["custom_params"][QWEN_EXO_THINK_SHAPING_KEY]
                    self.assertEqual(shaping["generated_think_tokens_offset"], 2)
                    self.assertEqual(ThinkShapingConfig.from_params(shaping).row_bias(0), {END: -(1 - 2 / 8192)})
                    self.assertEqual(context.last_output["meta_info"]["completion_tokens"], len(call_ids) + 4)
                else:
                    self.assertEqual(context.last_output["meta_info"]["finish_reason"]["type"], "length")
                    self.assertEqual(context.last_output["meta_info"]["completion_tokens"], len(call_ids))
                    self.assertEqual(len(context.qwen_exo_memory_rounds), 0 if mode == "output_exhausted" else 1)
                    if mode == "context_exhausted":
                        self.assertEqual(context.last_output["text"], "")
                        self.assertEqual(context.last_output["output_ids"], [])


class ClientReasoningControlsTestCase(CustomTestCase):
    def test_strict_schema_and_explicit_null(self):
        for invalid in (True, False, 1.0, 1.5, "4", 0, -1, [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": invalid})
        for key in ("strength", "suppress_after_tokens", "unknown"):
            with self.subTest(key=key), self.assertRaises(ValidationError):
                ResponsesRequest(input="task", qwen_exo={key: 5})
        omitted = ResponsesRequest(input="task", qwen_exo={})
        unlimited = ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": None})
        runtime = FakeRuntime()
        self.assertEqual(OpenAIServingResponses._reasoning_budget_for_request(omitted, runtime), 4)
        self.assertEqual(OpenAIServingResponses._reasoning_budget_for_request(unlimited, runtime), 0)
        runtime.config = SimpleNamespace(reasoning_mode="unlimited")
        self.assertEqual(OpenAIServingResponses._reasoning_budget_for_request(omitted, runtime), 0)
        capped = ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": 3})
        self.assertEqual(OpenAIServingResponses._reasoning_budget_for_request(capped, runtime), 3)

    def test_unsupported_runtime_rejects_cap_before_generation(self):
        serving = object.__new__(OpenAIServingResponses)
        serving.tokenizer_manager = SimpleNamespace()
        serving.use_harmony = False
        serving.reasoning_parser = "qwen3"
        response = asyncio.run(serving.create_responses(
            ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": 3})
        ))
        self.assertEqual(response.status_code, 400)

    def test_client_cap_at_or_above_output_limit_does_not_expand_output(self):
        for cap in (2, 50):
            with self.subTest(cap=cap):
                serving, runtime, _, _ = run_generation(
                    [{"text": "bounded", "output_ids": [10, 11],
                      "meta_info": {"finish_reason": {"type": "length", "length": 2}}}],
                    "resp-total", output_limit=2,
                    response_request=ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": cap}),
                )
                self.assertEqual(len(serving.tokenizer_manager.requests), 1)
                self.assertEqual(serving.tokenizer_manager.requests[0].sampling_params["max_new_tokens"], 2)
                self.assertFalse(runtime.cutoffs)

    def test_unlimited_client_cap_continues_answer_and_carries_across_rounds(self):
        runtime = FakeRuntime()
        runtime.config = SimpleNamespace(reasoning_mode="unlimited")
        request = ResponsesRequest(
            input="task", reasoning={"effort": "xhigh"}, qwen_exo={"max_reasoning_tokens": 4}
        )
        first = {"text": "bounded", "output_ids": [10, 11, 12, 13],
                 "meta_info": {"finish_reason": {"type": "length", "length": 4}}}
        answer = {"text": "answer", "output_ids": [20, 21],
                  "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}
        serving, _, _, snapshots = run_generation(
            [first, answer], "resp-cap", runtime=runtime, response_request=request
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 2)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 4)
        self.assertTrue(snapshots[1]["_synthetic_reasoning_boundary"])
        continuation = serving.tokenizer_manager.requests[1]
        self.assertFalse(continuation.require_reasoning)
        self.assertEqual(continuation.sampling_params["max_new_tokens"], 5)
        self.assertNotIn(QWEN_EXO_REASONING_BUDGET_KEY, continuation.sampling_params.get("custom_params") or {})
        # Same Responses request, next internal memory round: no fresh THINK
        # allowance and no synthetic control tokens charged to accepted THINK.
        serving, _, _, _ = run_generation(
            [answer], "resp-cap", runtime=runtime, response_request=request
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 1)
        self.assertFalse(serving.tokenizer_manager.requests[0].require_reasoning)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 4)
        fresh = ResponsesRequest(input="task", reasoning={"effort": "xhigh"})
        serving, _, _, _ = run_generation([answer], "resp-fresh", runtime=runtime, response_request=fresh)
        custom = serving.tokenizer_manager.requests[0].sampling_params.get("custom_params") or {}
        self.assertNotIn(QWEN_EXO_REASONING_BUDGET_KEY, custom)
        self.assertNotIn(QWEN_EXO_THINK_SHAPING_KEY, custom)

    def test_natural_end_only_spends_accepted_think_tokens(self):
        request = ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": 4})
        output = {"text": "r</think>answer", "output_ids": [10, END, 20],
                  "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}
        run_generation([output], "resp-round", response_request=request)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 2)
        serving, _, _, _ = run_generation([output], "resp-round", response_request=request)
        custom = serving.tokenizer_manager.requests[0].sampling_params["custom_params"]
        self.assertEqual(custom[QWEN_EXO_REASONING_BUDGET_KEY]["max_tokens"], 2)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 4)


    def test_cutoff_consumes_last_output_slot_without_extra_answer(self):
        request = ResponsesRequest(input="task", qwen_exo={"max_reasoning_tokens": 4})
        serving, _, _, snapshots = run_generation(
            [{"text": "bounded", "output_ids": [10, 11, 12, 13],
              "meta_info": {"finish_reason": {"type": "length", "length": 4}}}],
            "resp-last-slot", response_request=request, output_limit=5,
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 1)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 4)
        self.assertEqual(snapshots[-1]["meta_info"]["finish_reason"]["type"], "length")
        self.assertEqual(serving._response_terminal_status(snapshots[-1]["meta_info"]["finish_reason"]),
                         ("incomplete", {"reason": "max_output_tokens"}))

    def test_explicit_off_beats_cap_and_default_force_reasoning(self):
        request = ResponsesRequest(input="task", reasoning={"effort": "none"},
                                   qwen_exo={"max_reasoning_tokens": 1})
        serving, runtime, _, _ = run_generation(
            [{"text": "answer", "output_ids": [20, 21],
              "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}],
            "resp-off", response_request=request,
        )
        self.assertFalse(runtime.cutoffs)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 0)
        serving.template_manager.force_reasoning = True
        self.assertFalse(serving._is_thinking_enabled_for_request(request))
        serving.template_manager.force_reasoning = False
        serving.default_chat_template_kwargs = {"enable_thinking": False}
        self.assertFalse(serving._is_thinking_enabled_for_request(ResponsesRequest(input="task")))


    def test_cap16_midquote_continuation_keeps_normal_answer(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        runtime = FakeRuntime()
        runtime.config = SimpleNamespace(reasoning_mode="unlimited")
        request = ResponsesRequest(input="task", reasoning={"effort": "xhigh"},
                                   qwen_exo={"max_reasoning_tokens": 16})
        serving, _, _, snapshots = run_generation(
            [{"text": 'Compute "numeric', "output_ids": list(range(10, 26)),
              "meta_info": {"finish_reason": {"type": "length", "length": 16}}},
             {"text": "\n1776", "output_ids": [30, 31, 32, 33, 34, 35],
              "meta_info": {"finish_reason": {"type": "stop", "matched": 0}}}],
            "resp-midquote", runtime=runtime, response_request=request, output_limit=100,
        )
        final = snapshots[-1]
        position = final["_forced_reasoning_end_position"]
        self.assertEqual(final["text"][position:position + len("</think>")], "</think>")
        parser = ReasoningParser("qwen3", force_reasoning=True, request=request)
        reasoning, normal = parser.parse_non_stream(
            final["text"], output_ids=None, forced_reasoning_end=position,
        )
        self.assertEqual(normal.strip(), "1776")
        self.assertIn('Compute "numeric', reasoning)
        self.assertEqual(request._qwen_exo_reasoning_tokens_consumed, 16)
        self.assertEqual(len(serving.tokenizer_manager.requests), 2)


class SinglePhaseReasoningTestCase(CustomTestCase):
    def test_natural_reasoning_end_answers_in_the_same_request(self):
        serving, runtime, context, snapshots = run_generation(
            [
                {
                    "text": "<think>short</think>answer",
                    "output_ids": [10, END, 20, 21],
                    "meta_info": {
                        "prompt_tokens": 2,
                        "completion_tokens": 4,
                        "finish_reason": {"type": "stop", "matched": 0},
                    },
                }
            ],
            "resp-single-phase",
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 1)
        params = serving.tokenizer_manager.requests[0].sampling_params
        # The whole answer budget stays available; reasoning is capped by the scheduler.
        self.assertEqual(params["max_new_tokens"], 10)
        self.assertNotIn(END, params.get("stop_token_ids") or [])
        self.assertEqual(
            params["custom_params"][QWEN_EXO_REASONING_BUDGET_KEY],
            {"end_token_id": END, "max_tokens": 4},
        )
        self.assertEqual(snapshots[-1]["meta_info"]["finish_reason"]["type"], "stop")
        # The thinking-time bias rides on the same request.
        self.assertEqual(
            params["custom_params"][QWEN_EXO_THINK_SHAPING_KEY],
            {"end_token_id": END, "landing_end": 4},
        )
        self.assertEqual(context.num_reasoning_tokens, 2)
        self.assertFalse(runtime.cutoffs)

    def test_budget_finish_still_forces_the_cutoff_continuation(self):
        serving, runtime, _context, snapshots = run_generation(
            [
                {
                    "text": "<think>bounded reasoning",
                    "output_ids": [10, 11, 12, 13],
                    "meta_info": {
                        "prompt_tokens": 2,
                        "completion_tokens": 4,
                        "finish_reason": {"type": "length", "length": 4},
                    },
                },
                {
                    "text": "final action",
                    "output_ids": [20, 21],
                    "meta_info": {
                        "prompt_tokens": 9,
                        "completion_tokens": 2,
                        "finish_reason": {"type": "stop", "matched": 0},
                    },
                },
            ],
            "resp-single-phase-budget",
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 2)
        self.assertNotIn("finish_reason", snapshots[0]["meta_info"])
        self.assertIn("stop over thinking", snapshots[1]["text"])
        self.assertEqual(serving.tokenizer_manager.requests[1].input_ids[-1], END)
        self.assertEqual(runtime.cutoffs[0][1]["observed_tokens"], 4)
        self.assertEqual(runtime.cutoffs[0][1]["token_ids"][-1], END)
        # The answer continuation carries no thinking-time bias.
        continuation = serving.tokenizer_manager.requests[1].sampling_params
        self.assertNotIn(
            QWEN_EXO_THINK_SHAPING_KEY, continuation.get("custom_params") or {}
        )

    def test_answer_length_finish_after_reasoning_end_is_not_a_cutoff(self):
        # max_new_tokens exhausted by the answer: no forced boundary or retry.
        serving, runtime, _context, snapshots = run_generation(
            [
                {
                    "text": "<think>r</think>very long answer",
                    "output_ids": [10, END, 20, 21, 22, 23, 24, 25, 26, 27],
                    "meta_info": {
                        "prompt_tokens": 2,
                        "completion_tokens": 10,
                        "finish_reason": {"type": "length", "length": 10},
                    },
                }
            ],
            "resp-single-phase-answer-cap",
        )
        self.assertEqual(len(serving.tokenizer_manager.requests), 1)
        self.assertEqual(snapshots[-1]["meta_info"]["finish_reason"]["type"], "length")
        self.assertFalse(runtime.cutoffs)


if __name__ == "__main__":
    unittest.main()
