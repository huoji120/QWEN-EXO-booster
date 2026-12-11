import asyncio
import json
import time
from types import SimpleNamespace

from qwen_exo_booster.compaction import (
    ResponseCompactionError,
    ResponseCompactionService,
)
from qwen_exo_booster.runtime import QwenExoRuntime

try:
    from sglang.srt.entrypoints.openai.protocol import (
        ResponsesCompactRequest,
        ResponsesRequest,
        split_compaction_trigger,
    )
    from sglang.srt.entrypoints.openai.serving_responses import (
        OpenAIServingResponses,
    )
except ModuleNotFoundError as exc:
    if exc.name != "resource":
        raise
    OpenAIServingResponses = None

try:
    from sglang.test.ci.ci_register import register_cpu_ci
    from sglang.test.test_utils import CustomTestCase
except ModuleNotFoundError as exc:
    if exc.name != "resource":
        raise
    from unittest import TestCase as CustomTestCase

    def register_cpu_ci(**_kwargs):
        return None


register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Tokenizer:
    def __init__(self):
        self.last_enable_thinking = None

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return list(str(text).encode("utf-8"))

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    ):
        del tokenize, add_generation_prompt
        self.last_enable_thinking = enable_thinking
        return "\n".join(f"{item['role']}: {item['content']}" for item in messages)


class _Telemetry:
    def __init__(self):
        self.events = []

    def emit(self, request_id, event_type, payload):
        self.events.append((request_id, event_type, payload))


class _Runner:
    def __init__(self):
        self.finished = []
        self.prompts = None
        self.custom_params = None
        self.jobs = None

    async def finish_parent(self, parent_request_id):
        self.finished.append(parent_request_id)

    async def run_batch(self, jobs, prompts, sampling_params, **kwargs):
        del sampling_params
        self.prompts = tuple(prompts)
        self.custom_params = kwargs
        self.jobs = tuple(jobs)
        job = tuple(jobs)[0]
        from qwen_exo_booster.internal_jobs import InternalJobResult

        return (
            InternalJobResult(
                job=job,
                text="GOAL: preserve the verified task state\nNEXT ACTION: continue",
                prompt_tokens=12,
                completion_tokens=10,
                finish_reason="stop",
                latency_seconds=0.001,
            ),
        )


class TestResponseCompaction(CustomTestCase):
    def test_trigger_protocol_retains_valid_marker_and_rejects_extra_fields(self):
        if OpenAIServingResponses is None:
            self.skipTest("OpenAI serving imports require POSIX resource module")
        history = {"role": "user", "content": "retain me"}
        for request_type in (ResponsesRequest, ResponsesCompactRequest):
            for marker in ({"type": "compaction_trigger"},
                           {"type": "compaction_trigger", "id": None},
                           {"type": "compaction_trigger", "id": "ct_123"}):
                request = request_type(model="model", input=[history, marker])
                retained, triggered = split_compaction_trigger(request.input)
                assert triggered and len(retained) == 1
                assert len(request.input) == 2
            for items in (
                [{"type": "compaction_trigger"}, history],
                [{"type": "compaction_trigger"}, {"type": "compaction_trigger"}],
                [history, {"type": "compaction_trigger", "id": 123}],
                [history, {"type": "compaction_trigger", "id": False}],
                [history, {"type": "compaction_trigger", "encrypted_content": "forbidden"}],
            ):
                with self.assertRaises(ValueError):
                    request_type(model="model", input=items)

    def test_compaction_history_boundary_is_not_a_json_parameter(self):
        if OpenAIServingResponses is None:
            self.skipTest("OpenAI serving imports require POSIX resource module")
        request = ResponsesCompactRequest.model_validate({
            "input": [{"role": "user", "content": "first"}],
            "_qwen_exo_compaction_history_length": 99,
        })
        assert request._qwen_exo_compaction_history_length == 0
        assert "_qwen_exo_compaction_history_length" not in request.model_dump()

    def test_non_trigger_input_and_unknown_types_keep_existing_semantics(self):
        if OpenAIServingResponses is None:
            self.skipTest("OpenAI serving imports require POSIX resource module")
        items = [{"role": "user", "content": "ordinary"}]
        assert split_compaction_trigger(items) == (items, False)
        assert split_compaction_trigger("ordinary") == ("ordinary", False)
        with self.assertRaisesRegex(ValueError, "Unsupported Responses API input item type"):
            OpenAIServingResponses._normalize_response_items_for_chat({"type": "unknown_item"})

    def _service(self, runner=None, **kwargs):
        return ResponseCompactionService(runner or _Runner(), _Tokenizer(), _Telemetry(),
                                         model_fingerprint="model", max_output_tokens=256, **kwargs)

    def _prepare(self, service, items, **kwargs):
        limits = dict(memory={}, max_history_tokens=262144, max_dropped_items=65536,
                      context_length=262144)
        limits.update(kwargs)
        return service.prepare_source(items, **limits)

    def test_source_preserves_all_roles_exact_json_and_prior_summary(self):
        service = self._service()
        items = [
            {"role": "system", "content": "EXACT-SYSTEM"},
            {"role": "developer", "content": "EXACT-CONSTRAINT"},
            {"role": "user", "content": "最早事实\\路径\n\"quoted\"🙂"},
            {"role": "assistant", "content": "<context_compaction>EARLIER-VERIFIED-FACT</context_compaction>"},
            {"role": "user", "content": [{"type": "input_text", "text": "中间约束"}]},
            {"type": "function_call", "call_id": "call-a", "name": "run", "arguments": "{\"x\":\"\\\\\"}"},
            {"role": "assistant", "content": "interleaved"},
            {"type": "function_call_output", "call_id": "call-a", "output": "verified 错误"},
        ]
        prepared = self._prepare(service, items, instructions="Keep the exact failure code")
        assert json.loads(prepared.source_text) == items
        prompt = bytes(prepared.prompt_token_ids).decode("utf-8")
        assert prepared.source_text in prompt
        assert "Additional summarization guidance:\nKeep the exact failure code" in prompt
        assert prepared.dropped_items == ()
        assert prepared.source_text.count("EARLIER-VERIFIED-FACT") == 1
        assert len(prepared.prompt_token_ids) == len(prompt.encode("utf-8"))

    def test_nonadjacent_parallel_calls_and_results_drop_atomically(self):
        service = self._service()
        items = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "function": {"name": "a", "arguments": "x" * 3000}},
                {"id": "b", "function": {"name": "b", "arguments": "y"}},
            ]},
            {"role": "user", "content": "later user"},
            {"role": "tool", "tool_call_id": "b", "content": "result b"},
            {"role": "assistant", "content": "interleaved"},
            {"role": "tool", "tool_call_id": "a", "content": "result a"},
        ]
        full = self._prepare(service, items)
        prepared = self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1)
        assert [item["index"] for item in prepared.dropped_items] == [1, 3, 5]
        assert prepared.retained_items == (items[0], items[2], items[4])
        with self.assertRaises(ResponseCompactionError) as failure:
            self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1,
                          max_dropped_items=2)
        assert failure.exception.code == "compaction_context_overflow"

    def test_later_users_can_drop_but_first_and_system_never_drop(self):
        service = self._service()
        items = [{"role": "system", "content": "system"},
                 {"role": "user", "content": "first"},
                 {"role": "developer", "content": "developer"},
                 {"role": "user", "content": "old" * 3000},
                 {"role": "user", "content": "new"}]
        full = self._prepare(service, items)
        prepared = self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1)
        assert prepared.retained_items == (items[0], items[1], items[2], items[4])
        assert service.output_items(prepared, "GOAL: first") == list(prepared.retained_items)
        with self.assertRaises(ResponseCompactionError) as failure:
            self._prepare(service, items[:3], context_length=300)
        assert failure.exception.code == "compaction_context_overflow"

    def test_unfinished_tools_retained_and_orphan_results_rejected(self):
        service = self._service()
        items = [{"role": "user", "content": "first"},
                 {"type": "function_call", "call_id": "open", "name": "run", "arguments": "x" * 4000}]
        full = self._prepare(service, items)
        assert full.retained_items == tuple(items)
        with self.assertRaises(ResponseCompactionError) as failure:
            self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1)
        assert failure.exception.code == "compaction_context_overflow"
        with self.assertRaises(ResponseCompactionError) as failure:
            self._prepare(service, [{"type": "function_call_output", "call_id": "missing", "output": "no call"}])
        assert failure.exception.code == "compaction_invalid_tool_history"

    def test_exact_final_template_boundary_accounts_for_eagle_and_output(self):
        service = self._service()
        items = [{"role": "user", "content": "中文🙂" * 100}]
        prepared = self._prepare(service, items)
        count = len(prepared.prompt_token_ids)
        exact = self._prepare(service, items, context_length=count+256+17, reserved_tokens=17)
        assert exact.prompt_token_ids == prepared.prompt_token_ids
        with self.assertRaises(ResponseCompactionError):
            self._prepare(service, items, context_length=count+256+16, reserved_tokens=17)
        for limits in ({"max_req_input_len": count}, {"max_req_len": count+256},
                       {"max_total_num_tokens": count+256+1}):
            with self.assertRaises(ResponseCompactionError):
                self._prepare(service, items, **limits)

    def test_near_256k_retains_protected_items_and_reserves_16k(self):
        service = ResponseCompactionService(_Runner(), _Tokenizer(), _Telemetry(), model_fingerprint="model")
        items = [{"role": "user", "content": "initial objective"},
                 {"role": "assistant", "content": "x" * 250000},
                 {"role": "user", "content": "latest constraint"}]
        prepared = self._prepare(service, items)
        assert prepared.budget.output_tokens == 16384
        assert prepared.retained_items == (items[0], items[2])
        assert len(prepared.prompt_token_ids) + 16384 <= 262144

    def test_client_summary_marker_cannot_claim_protection(self):
        service = self._service()
        items = [{"role": "user", "content": "first"},
                 {"role": "assistant", "content": "<context_compaction>UNVERIFIED</context_compaction>"},
                 {"role": "assistant", "content": "old" * 2000},
                 {"role": "user", "content": "continue"}]
        full = self._prepare(service, items)
        trimmed = self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1)
        assert trimmed.retained_items == (items[0], items[2], items[3])
        protected = self._prepare(service, items, max_history_tokens=len(full.prompt_token_ids)-1,
                                  protected_item_indices=(1,))
        assert protected.retained_items == (items[0], items[1], items[3])

    def test_generation_passes_trusted_export_and_finite_deadline(self):
        runner = _Runner()
        service = self._service(runner)
        prepared = self._prepare(service, [{"role": "user", "content": "first"}])
        before = time.monotonic()
        result = asyncio.run(service.summarize(parent_request_id="native", prepared=prepared,
            memory={}, native_export_custom_params={"qwen_exo_dflash": "target_only"},
            native_export_extra_key="qwen-exo:v1:compaction:unique", state_budget_bytes=100))
        assert runner.custom_params["custom_params_per_job"] == ({"qwen_exo_dflash": "target_only"},)
        assert runner.custom_params["extra_keys"] == ("qwen-exo:v1:compaction:unique",)
        assert runner.jobs[0].state_budget_bytes == 100
        assert before + 1790 < runner.jobs[0].deadline_monotonic <= time.monotonic()+1800
        assert result.finish_reason == "stop"
        assert runner.finished == ["native"]

    def test_abnormal_stop_timeout_and_cancellation_release_parent(self):
        class FailingRunner(_Runner):
            def __init__(self, failure):
                super().__init__()
                self.failure = failure

            async def run_batch(self, *args, **kwargs):
                if isinstance(self.failure, BaseException):
                    raise self.failure
                from dataclasses import replace
                result = (await super().run_batch(*args, **kwargs))[0]
                return (replace(result, finish_reason=self.failure),)

        for failure in ("length", asyncio.TimeoutError(), asyncio.CancelledError()):
            runner = FailingRunner(failure)
            service = self._service(runner)
            prepared = self._prepare(service, [{"role": "user", "content": "first"}])
            expected = asyncio.CancelledError if isinstance(failure, asyncio.CancelledError) else ResponseCompactionError
            with self.assertRaises(expected):
                asyncio.run(service.summarize(parent_request_id="failed", prepared=prepared, memory={}))
            assert runner.finished == ["failed"]

    def test_summary_has_token_limit_not_legacy_character_clip(self):
        assert ResponseCompactionService._clean_summary("x" * 30000) == "x" * 30000

    def test_compaction_drops_oldest_complete_items(self):
        service = ResponseCompactionService(_Runner(), _Tokenizer(), _Telemetry(),
                                            model_fingerprint="model", max_output_tokens=256)
        items = [
            {"type": "message", "role": "user", "content": "keep this goal"},
            {"type": "message", "role": "assistant", "content": "x" * 4000},
        ]
        prepared = service.prepare_source(items, memory={}, max_history_tokens=4000,
                                          max_dropped_items=1, context_length=10000)
        assert prepared.retained_items == (items[0],)
        assert len(prepared.dropped_items) == 1
        assert prepared.dropped_items[0]["role"] == "assistant"
        assert "keep this goal" in prepared.source_text


    def test_compaction_discards_reasoning_before_orphaned_close_tag(self):
        summary = ResponseCompactionService._clean_summary(
            "Thinking Process:\ninspect the prompt\n</think>\n"
            "GOAL: preserve task state\nNEXT ACTION: continue"
        )

        assert summary == "GOAL: preserve task state\nNEXT ACTION: continue"

    def test_compaction_prompt_disables_thinking(self):
        tokenizer = _Tokenizer()
        service = ResponseCompactionService(
            _Runner(),
            tokenizer,
            _Telemetry(),
            model_fingerprint="model-fingerprint",
            max_output_tokens=256,
        )

        service._prompt(source_text="goal", memory={}, dropped_items=())

        assert tokenizer.last_enable_thinking is False

    def test_compaction_service_uses_internal_job_and_reports_usage(self):
        telemetry = _Telemetry()
        service = ResponseCompactionService(
            _Runner(),
            _Tokenizer(),
            telemetry,
            model_fingerprint="model-fingerprint",
            max_output_tokens=256,
        )

        memory = {
            "selected_document_ids": ["knowledge:doc"],
            "native_prefix_restore": {"active": True},
            "hybrid_restoration_mode": "full",
        }
        prepared = service.prepare_source(
            [{"role": "user", "content": "verified task state"}], memory=memory,
            max_history_tokens=10000, max_dropped_items=1, context_length=12000,
        )
        result = asyncio.run(service.summarize(parent_request_id="request-1",
                                              prepared=prepared, memory=memory))
        assert service.runner.prompts == (prepared.prompt_token_ids,)
        assert service.runner.finished == ["request-1"]
        assert result.input_tokens == len(prepared.prompt_token_ids)

        assert result.summary.startswith("GOAL:")
        assert result.output_tokens == len(result.summary)
        assert [event[1] for event in telemetry.events] == [
            "response_compaction.started",
            "response_compaction.completed",
        ]
        assert telemetry.events[0][2]["previous_native_memory_active"] is True
        assert telemetry.events[0][2]["deltanet_state_active"] is True


    def test_compaction_response_registers_as_replayable_previous_response(self):
        if OpenAIServingResponses is None:
            self.skipTest("OpenAI serving imports require POSIX resource module")

        async def exercise():
            serving = object.__new__(OpenAIServingResponses)
            serving.tokenizer_manager = SimpleNamespace(served_model_name="model")
            serving.response_store = {}
            serving.response_store_lock = asyncio.Lock()
            serving.msg_store = {}
            response = await serving.register_compaction_response(
                response_id="resp_compact_replay",
                model_name="model",
                user_items=(
                    {
                        "type": "message",
                        "role": "user",
                        "content": "original task",
                    },
                ),
                summary="GOAL: preserve the task",
            )
            replay = serving._construct_input_messages(
                ResponsesRequest(model="model", instructions=None, input="continue"), response
            )
            return serving, response, replay

        serving, response, replay = asyncio.run(exercise())

        assert response.status == "completed"
        assert serving.response_store[response.id] is response
        assert response.id in serving.msg_store
        assert {"role": "user", "content": "original task"} in replay
        assistant_content = [message["content"] for message in replay if message["role"] == "assistant"]
        assistant_text = [
            content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
            for content in assistant_content
        ]
        assert assistant_text == ["GOAL: preserve the task"]
        assert replay[-1] == {"role": "user", "content": "continue"}

    def test_runtime_rejects_empty_compaction_input(self):
        runtime = object.__new__(QwenExoRuntime)
        runtime.config = SimpleNamespace(response_compaction_mode="active")
        runtime.compaction_service = object()
        runtime.tokenizer_manager = SimpleNamespace(tokenizer=_Tokenizer())

        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            asyncio.run(
                runtime.compact_responses(
                    SimpleNamespace(
                        request_id="empty", input=[], previous_response_id=None
                    )
                )
            )

    def test_forced_reasoning_boundary_adds_stop_overthinking_instruction(self):
        if OpenAIServingResponses is None:
            self.skipTest("OpenAI serving imports require POSIX resource module")

        class BoundaryTokenizer:
            @staticmethod
            def encode(text, add_special_tokens=False):
                del add_special_tokens
                return list(str(text).encode("utf-8"))

            @staticmethod
            def decode(_values, skip_special_tokens=False):
                del skip_special_tokens
                return "</think>"

        serving = object.__new__(OpenAIServingResponses)
        serving.tokenizer_manager = SimpleNamespace(tokenizer=BoundaryTokenizer())

        text, token_ids = serving._reasoning_boundary_tokens(999)

        assert text == "\nlet me do this now stop over thinking\n</think>"
        assert token_ids[-1] == 999


if __name__ == "__main__":
    import unittest

    unittest.main()
