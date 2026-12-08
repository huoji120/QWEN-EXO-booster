import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai.types.responses import (
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall
from utils import collect_stream_events, event_payloads, make_serving

from sglang.srt.entrypoints.context import SimpleContext
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    MessageProcessingResult,
    RequestResponseMetadata,
    ResponsesRequest,
)
from sglang.srt.entrypoints.openai.serving_responses import OpenAIServingResponses
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.test.test_utils import CustomTestCase
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")



async def _no_memory_block(*_args, **_kwargs):
    return None

class InputMessageConstructionTestCase(unittest.TestCase):
    def test_previous_response_replays_assistant_text_not_instructions(self):
        serving = make_serving()
        prev_response = Mock(id="resp_prev")
        prev_response.output = [
            ResponseReasoningItem(
                id="rs_prev", summary=[], type="reasoning", content=None, status=None
            ),
            ResponseOutputMessage(
                id="msg_prev",
                content=[
                    ResponseOutputText(
                        text="first answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                    ResponseOutputText(
                        text="second answer part",
                        annotations=[],
                        type="output_text",
                        logprobs=None,
                    ),
                ],
                role="assistant",
                status="completed",
                type="message",
            ),
        ]
        serving.msg_store["resp_prev"] = [{"role": "user", "content": "old input"}]

        request = ResponsesRequest(
            model="x",
            instructions="Be brief",
            previous_response_id="resp_prev",
            input="new input",
            store=False,
        )

        messages = serving._construct_input_messages(request, prev_response)

        # The parent's output replays exactly as a stateless client's replay of
        # the same items would (see test_previous_response_chaining).
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be brief"},
                {"role": "user", "content": "old input"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "first answer part"},
                        {"type": "text", "text": "second answer part"},
                    ],
                },
                {"role": "user", "content": "new input"},
            ],
        )

    def test_replayed_reasoning_strips_qwen_exo_self_check(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "reasoning",
                "content": [
                    {
                        "text": (
                            "Observed the failing wrapper.\n"
                            "<qwen_exo_self_check>\n"
                            "Self-question: Which boundary failed?\n"
                            "Self-answer: The generated path is stale.\n"
                            "</qwen_exo_self_check>\n"
                            "Inspect the generator next."
                        )
                    }
                ],
            }
        )

        self.assertEqual(
            normalized,
            {
                "role": "assistant",
                "reasoning_content": (
                    "Observed the failing wrapper.\nInspect the generator next."
                ),
            },
        )
        self.assertIsNone(
            OpenAIServingResponses._normalize_response_message_for_chat(
                {
                    "type": "reasoning",
                    "content": [
                        {"text": ("<qwen_exo_self_check>private</qwen_exo_self_check>")}
                    ],
                }
            )
        )

    def test_input_parts_normalized_for_chat_templates(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "what is this?"},
                        {
                            "type": "input_image",
                            "image_url": "http://example.com/cat.png",
                        },
                    ],
                }
            ],
            store=False,
        )

        messages = serving._construct_input_messages(request)

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "http://example.com/cat.png",
                                "detail": "auto",
                            },
                        },
                    ],
                },
            ],
        )

    def test_user_only_input_gets_a_neutral_system_turn_and_codex_image_detail(self):
        """GPT-style clients send user-only input with Codex image detail.

        Without a system turn the Qwen template injects its vendor identity
        prompt; ``detail: "original"`` is not an OpenAI level and used to fail
        the whole request with a pydantic 400. Both must render as a valid
        Chat Completions request.
        """
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "what is in this image?"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/jpeg;base64,AAAA",
                            "detail": "original",
                        },
                    ],
                }
            ],
            store=False,
        )

        messages = serving._construct_input_messages(request)
        chat_request = ChatCompletionRequest(model="x", messages=messages)

        self.assertEqual(
            messages[0], {"role": "system", "content": "You are a helpful assistant."}
        )
        image_part = chat_request.messages[1].content[1]
        self.assertEqual(image_part.image_url.detail, "high")

    def test_previous_multimodal_tool_history_is_normalized(self):
        serving = make_serving()
        previous = Mock(id="resp_prev")
        previous.output = []
        serving.msg_store["resp_prev"] = [
            {
                "role": "tool",
                "tool_call_id": "call_screenshot",
                "content": [
                    {"type": "input_text", "text": "Took a screenshot."},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                    },
                ],
            }
        ]
        request = ResponsesRequest(
            model="x",
            previous_response_id="resp_prev",
            input="Continue.",
            store=False,
        )

        messages = serving._construct_input_messages(request, previous)

        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "tool")
        self.assertEqual(
            messages[1]["content"],
            [
                {"type": "text", "text": "Took a screenshot."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,AAAA",
                        "detail": "auto",
                    },
                },
            ],
        )
        self.assertEqual(messages[-1], {"role": "user", "content": "Continue."})

    def test_response_output_items_can_be_replayed_as_next_input(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input=[
                {
                    "id": "msg_previous",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I will inspect the repository.",
                            "annotations": [],
                            "logprobs": None,
                        }
                    ],
                },
                {
                    "id": "fc_previous",
                    "type": "function_call",
                    "call_id": "call_previous",
                    "name": "bash",
                    "arguments": '{"command":"pwd"}',
                    "status": "completed",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_previous",
                    "output": "/workspace",
                },
            ],
            tools=[
                {
                    "type": "function",
                    "name": "bash",
                    "parameters": {"type": "object"},
                }
            ],
            store=False,
        )

        messages = serving._construct_input_messages(request)

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "I will inspect the repository.",
                        }
                    ],
                    "tool_calls": [
                        {
                            "id": "call_previous",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": '{"command":"pwd"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_previous",
                    "content": "/workspace",
                },
            ],
        )

    def test_public_conversation_survives_prompt_only_copies_not_input_replacement(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x", instructions="public", input=[
                {"role": "developer", "content": "persona"},
                {"role": "user", "content": "inspect"},
                {"type": "reasoning", "summary": [{"text": "check the result"}]},
                {"type": "function_call", "call_id": "call_1", "name": "probe",
                 "arguments": {"path": "workspace"}},
                {"type": "function_call_output", "call_id": "call_1", "output": "old"},
            ],
        )
        public = serving._conversation_messages(request, None)
        before = json.loads(json.dumps(public))
        copied = request.model_copy(update={"instructions": "private", "reasoning": None})
        self.assertIs(serving._conversation_messages(copied, None), public)
        prompt = serving._construct_input_messages(copied)
        self.assertEqual(prompt[0], {"role": "system", "content": "private\n\npersona"})
        self.assertEqual(prompt[2]["reasoning_content"], "check the result")
        self.assertEqual(prompt[2]["tool_calls"][0]["function"]["arguments"],
                         '{"path":"workspace"}')
        self.assertEqual(public, before)
        self.assertNotIn("_responses_conversation", copied.model_dump())
        deep = request.model_copy(deep=True)
        deep_public = serving._conversation_messages(deep, None)
        self.assertEqual(deep_public, public)
        self.assertIsNot(deep_public, public)
        renamed = request.model_copy(update={"request_id": "resp_distinct"})
        renamed_public = serving._conversation_messages(renamed, None)
        self.assertEqual(renamed_public, public)
        self.assertIsNot(renamed_public, public)

        replaced = copied.model_copy(update={"input": [{
            "type": "function_call_output", "call_id": "call_1", "output": "new",
        }]})
        self.assertEqual(serving._conversation_messages(replaced, None), [{
            "role": "tool", "tool_call_id": "call_1", "content": "new",
        }])
        self.assertEqual(public, before)
        copied.input = "replacement task"
        self.assertEqual(serving._conversation_messages(copied, None), [
            {"role": "user", "content": "replacement task"},
        ])
        invalid = request.model_copy(update={"input": [{"type": "unsupported_item"}]})
        with self.assertRaisesRegex(ValueError, "Unsupported Responses API input item"):
            serving._construct_input_messages(invalid)

    def test_previous_response_id_input_list_does_not_call_copy_module(self):
        serving = make_serving()
        serving.use_harmony = True
        prev = Mock(id="resp_prev")
        prev.output = [
            ResponseFunctionToolCall(
                arguments="{}",
                call_id="call_x",
                name="t",
                type="function_call",
                id="fc_x",
                status="completed",
            )
        ]
        request = ResponsesRequest(
            model="x",
            input=[{"role": "user", "content": "hi"}],
            previous_response_id="resp_prev",
            store=False,
        )
        try:
            serving._construct_input_messages_with_harmony(request, prev)
        except TypeError as exc:
            self.fail(f"copy() module-call regression: {exc}")
        except Exception:
            pass


class ToolChoiceValidationTestCase(CustomTestCase):
    def test_required_tool_choice_without_function_tool_returns_400(self):
        serving = make_serving()
        request = ResponsesRequest(
            model="x",
            input="hi",
            tool_choice="required",
            tools=[{"type": "web_search"}, {"type": "mcp"}],
            store=False,
        )
        result = asyncio.run(serving.create_responses(request, raw_request=None))
        self.assertEqual(getattr(result, "status_code", None), 400)


class InputItemNormalizationTestCase(unittest.TestCase):
    def test_function_call_becomes_assistant_tool_call(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_abc",
                "name": "lookup",
                "arguments": '{"key": "val"}',
                "status": "completed",
            }
        )
        self.assertEqual(
            normalized,
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"key": "val"}',
                        },
                    }
                ],
            },
        )

    def test_developer_role_becomes_system(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {"role": "developer", "content": "Be terse."}
        )
        self.assertEqual(normalized, {"role": "system", "content": "Be terse."})

    def test_function_call_output_becomes_tool_message(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_abc",
                "output": "42",
            }
        )
        self.assertEqual(
            normalized,
            {"role": "tool", "tool_call_id": "call_abc", "content": "42"},
        )

    def test_empty_function_call_output_gets_neutral_text(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_empty",
                "output": "",
            }
        )
        self.assertEqual(
            normalized,
            {
                "role": "tool",
                "tool_call_id": "call_empty",
                "content": "(tool returned no textual output)",
            },
        )

    def test_multimodal_function_call_output_is_normalized(self):
        normalized = OpenAIServingResponses._normalize_response_message_for_chat(
            {
                "type": "function_call_output",
                "call_id": "call_screenshot",
                "output": [
                    {"type": "input_text", "text": "Took a screenshot."},
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                    },
                ],
            }
        )
        self.assertEqual(
            normalized,
            {
                "role": "tool",
                "tool_call_id": "call_screenshot",
                "content": [
                    {"type": "text", "text": "Took a screenshot."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,AAAA",
                            "detail": "auto",
                        },
                    },
                ],
            },
        )

    def test_unknown_input_item_type_raises(self):
        with self.assertRaises(ValueError):
            OpenAIServingResponses._normalize_response_message_for_chat(
                {"type": "web_search_call", "id": "ws_1"}
            )


class FullResponseUsageTestCase(unittest.TestCase):
    def test_full_response_uses_dict_meta_info_for_usage(self):
        serving = make_serving()
        context = SimpleContext()
        context.last_output = {
            "text": "done",
            "meta_info": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "cached_tokens": 3,
                "reasoning_tokens": 2,
            },
        }
        request = ResponsesRequest(
            model="x", input="hello", request_id="resp_usage", store=False
        )
        metadata = RequestResponseMetadata(request_id=request.request_id)

        async def empty_generator():
            for _ in ():
                yield None

        response = asyncio.run(
            serving.responses_full_generator(
                request,
                sampling_params={},
                result_generator=empty_generator(),
                context=context,
                model_name="x",
                tokenizer=serving.tokenizer_manager.tokenizer,
                request_metadata=metadata,
                created_time=123,
            )
        )

        from openai.types.responses import Response

        parsed = Response.model_validate_json(response.model_dump_json())
        self.assertEqual(parsed.usage.model_dump(), {
            "input_tokens": 11,
            "input_tokens_details": {"cached_tokens": 3},
            "output_tokens": 7,
            "output_tokens_details": {"reasoning_tokens": 2},
            "total_tokens": 18,
        })
        self.assertEqual(metadata.final_usage_info.prompt_tokens, 11)
        self.assertEqual(metadata.final_usage_info.completion_tokens, 7)
        self.assertEqual(metadata.final_usage_info.prompt_tokens_details.cached_tokens, 3)
        self.assertEqual(metadata.final_usage_info.reasoning_tokens, 2)
        self.assertEqual(metadata.final_usage_info.total_tokens, 18)

    def test_length_finish_returns_incomplete_response(self):
        serving = make_serving()
        context = SimpleContext()
        context.last_output = {
            "text": "partial output",
            "meta_info": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "cached_tokens": 3,
                "reasoning_tokens": 2,
                "finish_reason": {"type": "length", "length": 7},
            },
        }
        request = ResponsesRequest(
            model="x", input="hello", request_id="resp_length", store=False
        )
        metadata = RequestResponseMetadata(request_id=request.request_id)

        async def empty_generator():
            for _ in ():
                yield None

        response = asyncio.run(
            serving.responses_full_generator(
                request,
                sampling_params={},
                result_generator=empty_generator(),
                context=context,
                model_name="x",
                tokenizer=serving.tokenizer_manager.tokenizer,
                request_metadata=metadata,
                created_time=123,
            )
        )

        self.assertEqual(response.status, "incomplete")
        self.assertEqual(response.incomplete_details, {"reason": "max_output_tokens"})


class OutputItemsTestCase(unittest.TestCase):
    def _function_tool_request(self):
        return ResponsesRequest(
            model="x",
            input="weather?",
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

    def test_function_tool_call_extracted_via_parser(self):
        serving = make_serving()
        serving.tool_call_parser = "qwen3_coder"
        fake_call = ToolCallItem(
            tool_index=0, name="get_weather", parameters='{"city": "Beijing"}'
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            instance = parser_cls.return_value
            instance.has_tool_call.return_value = True
            instance.parse_non_stream.return_value = ("trailing text", [fake_call])
            output_items = serving._make_response_output_items(
                self._function_tool_request(),
                "raw model output with <tool_call>",
                tokenizer=Mock(),
            )

        tool_calls = [
            item for item in output_items if isinstance(item, ResponseFunctionToolCall)
        ]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].name, "get_weather")
        self.assertEqual(tool_calls[0].arguments, '{"city": "Beijing"}')

        message_items = [
            item for item in output_items if isinstance(item, ResponseOutputMessage)
        ]
        self.assertEqual(len(message_items), 1)
        self.assertEqual(message_items[0].content[0].text, "trailing text")

    def test_prose_emitted_before_tool_call_item(self):
        serving = make_serving()
        serving.tool_call_parser = "qwen3_coder"
        fake_call = ToolCallItem(
            tool_index=0, name="get_weather", parameters='{"city": "Beijing"}'
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            instance = parser_cls.return_value
            instance.has_tool_call.return_value = True
            instance.parse_non_stream.return_value = (
                "I'll check the weather.",
                [fake_call],
            )
            output_items = serving._make_response_output_items(
                self._function_tool_request(), "raw model output", tokenizer=Mock()
            )

        types = [type(item).__name__ for item in output_items]
        self.assertEqual(types, ["ResponseOutputMessage", "ResponseFunctionToolCall"])

    def test_required_tool_choice_parses_json_array_without_native_parser(self):
        serving = make_serving()
        serving.tool_call_parser = None
        request = ResponsesRequest(
            model="x",
            input="hi",
            tool_choice="required",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
            store=False,
        )
        raw = '[{"name": "get_weather", "parameters": {"city": "Beijing"}}]'

        output_items = serving._make_response_output_items(
            request, raw, tokenizer=Mock()
        )

        tool_calls = [
            item for item in output_items if isinstance(item, ResponseFunctionToolCall)
        ]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0].name, "get_weather")
        self.assertEqual(tool_calls[0].arguments, '{"city": "Beijing"}')
        self.assertEqual(
            [item for item in output_items if isinstance(item, ResponseOutputMessage)],
            [],
        )

    def test_no_tool_call_extraction_when_tool_choice_none(self):
        serving = make_serving()
        serving.tool_call_parser = "qwen3_coder"
        request = ResponsesRequest(
            model="x",
            input="hi",
            store=False,
            tool_choice="none",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            output_items = serving._make_response_output_items(
                request, "just a plain answer", tokenizer=Mock()
            )
            parser_cls.assert_not_called()

        self.assertEqual(len(output_items), 1)
        self.assertIsInstance(output_items[0], ResponseOutputMessage)


class HarmonyResponsesTestCase(unittest.TestCase):
    def test_public_store_keeps_actions_and_tools_without_private_thinking(self):
        from openai_harmony import Role

        serving = make_serving()
        request = ResponsesRequest(
            model="x", input="hello", request_id="resp_history", store=True
        )
        serving.msg_store[request.request_id] = ["public-system", "user"]
        analysis = Mock(
            author=Mock(role=Role.ASSISTANT),
            recipient=None,
            channel="analysis",
        )
        action = Mock(
            author=Mock(role=Role.ASSISTANT),
            recipient="browser.search",
            channel="analysis",
        )
        tool_result = Mock(
            author=Mock(role=Role.TOOL), recipient="assistant", channel="analysis"
        )
        private_developer = Mock(
            author=Mock(role=Role.DEVELOPER),
            recipient=None,
            channel="analysis",
        )
        final = Mock(
            author=Mock(role=Role.ASSISTANT),
            recipient=None,
            channel="final",
        )
        context_messages = [
            "private-system",
            "user",
            analysis,
            action,
            tool_result,
            private_developer,
            final,
        ]
        context = Mock(
            messages=context_messages,
            _messages=context_messages,
            num_init_messages=2,
        )

        serving._store_public_harmony_messages(request, context)

        self.assertEqual(
            serving.msg_store[request.request_id],
            ["public-system", "user", action, tool_result, final],
        )
        self.assertNotIn(analysis, serving.msg_store[request.request_id])
        self.assertNotIn(private_developer, serving.msg_store[request.request_id])

    def test_streaming_harmony_store_uses_parser_messages_without_initial_slice(self):
        from openai_harmony import Role

        serving = make_serving()
        request = ResponsesRequest(
            model="x", input="hello", request_id="resp_stream_history", store=True
        )
        serving.msg_store[request.request_id] = ["public-system", "user"]
        final = Mock(
            author=Mock(role=Role.ASSISTANT),
            recipient=None,
            channel="final",
        )
        context = Mock(
            messages=[final],
            _messages=["private-system", "user"],
            num_init_messages=2,
        )

        serving._store_public_harmony_messages(request, context)

        self.assertEqual(
            serving.msg_store[request.request_id],
            ["public-system", "user", final],
        )

    def test_cancelled_previous_response_is_not_replayable(self):
        serving = make_serving()
        serving.response_store["resp_cancelled"] = Mock(
            status="cancelled", _qwen_exo_memory_key_id=None, _qwen_exo_memory_scope="shared"
        )
        request = ResponsesRequest(
            model="x",
            input="continue",
            previous_response_id="resp_cancelled",
        )

        response = asyncio.run(serving.prevalidate_qwen_exo_request(request))

        self.assertEqual(response.status_code, 409)
        self.assertIn(b"not a completed, replayable response", response.body)

    def test_pending_cancel_returns_schema_complete_response(self):
        from openai.types.responses import Response

        serving = make_serving()
        serving.tokenizer_manager.served_model_name = "x"

        response = asyncio.run(
            serving.register_pending_cancelled_response("resp_pending_cancel")
        )
        sdk_response = Response.model_validate(response.model_dump())

        self.assertEqual(sdk_response.id, "resp_pending_cancel")
        self.assertEqual(sdk_response.status, "cancelled")
        self.assertEqual(sdk_response.model, "x")
        self.assertEqual(sdk_response.output, [])

    def test_synchronous_stream_is_cancellable_while_in_progress(self):
        serving = make_serving()
        serving.tokenizer_manager.abort_request = Mock()
        request = ResponsesRequest(
            model="x",
            input="keep generating",
            request_id="resp_sync_stream",
            stream=True,
            store=True,
        )

        pending = asyncio.run(
            serving.register_in_progress_response(
                request,
                {"max_new_tokens": 8192},
                model_name="x",
                created_time=1,
            )
        )
        cancelled = asyncio.run(serving.cancel_responses(request.request_id))
        repeated = asyncio.run(serving.cancel_responses(request.request_id))

        self.assertEqual(pending.status, "cancelled")
        self.assertIs(cancelled, pending)
        self.assertIs(repeated, pending)
        serving.tokenizer_manager.abort_request.assert_called_once_with(
            rid=request.request_id
        )

    def test_pending_cancellation_wins_registration_race(self):
        serving = make_serving()
        serving.tokenizer_manager.served_model_name = "x"
        request = ResponsesRequest(
            model="x",
            input="keep generating",
            request_id="resp_cancel_race",
            stream=True,
            store=True,
        )

        cancelled = asyncio.run(
            serving.register_pending_cancelled_response(request.request_id)
        )
        registered = asyncio.run(
            serving.register_in_progress_response(
                request,
                {"max_new_tokens": 8192},
                model_name="x",
                created_time=1,
            )
        )

        self.assertIs(registered, cancelled)
        self.assertEqual(registered.status, "cancelled")

    def test_generation_abort_accepts_null_status_code(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as raised:
            OpenAIServingResponses._raise_for_generation_abort(
                {
                    "type": "abort",
                    "status_code": None,
                    "message": "Request cancelled",
                }
            )

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(raised.exception.detail["message"], "Request cancelled")

    def test_scheduler_overload_maps_to_sdk_rate_limit_error(self):
        from fastapi import HTTPException
        from openai.types.responses import Response
        from sglang.srt.entrypoints.openai.protocol import ResponsesResponse

        error, diagnostics = OpenAIServingResponses._public_response_error(
            HTTPException(
                status_code=429,
                detail={
                    "message": "capacity exhausted",
                    "code": "qwen_exo_capacity_exhausted",
                    "retry_after": 1,
                },
            )
        )
        response = ResponsesResponse(
            id="resp_overload",
            model="x",
            status="failed",
            error=error,
            metadata=diagnostics,
        )

        sdk_response = Response.model_validate(response.model_dump())

        self.assertEqual(sdk_response.error.code, "rate_limit_exceeded")
        self.assertEqual(
            sdk_response.metadata["qwen_exo_error_code"],
            "qwen_exo_capacity_exhausted",
        )

    def test_context_length_error_maps_to_explicit_400_code(self):
        message = "The input (103766 tokens) is longer than the model's context length (102400 tokens)."
        exc = ValueError(message)

        error, diagnostics = OpenAIServingResponses._public_response_error(exc)
        self.assertEqual(
            error,
            {"message": message, "code": "context_length_exceeded"},
        )
        self.assertEqual(diagnostics["qwen_exo_error_code"], "context_length_exceeded")
        self.assertEqual(diagnostics["qwen_exo_error_status"], "400")

        response = make_serving()._error_response_for_exception(exc)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            json.loads(response.body)["error"]["code"], "context_length_exceeded"
        )
        self.assertEqual(
            json.loads(response.body)["error"]["param"], "input"
        )

    def test_nested_response_metadata_is_json_encoded_as_strings(self):
        metadata = OpenAIServingResponses._stringify_response_metadata(
            {"trajectory_id": "trace-1", "memory": {"status": "prepared"}}
        )

        self.assertEqual(metadata["trajectory_id"], "trace-1")
        self.assertEqual(metadata["memory"], '{"status":"prepared"}')
        self.assertTrue(all(isinstance(value, str) for value in metadata.values()))

    def test_qwen_non_harmony_rejects_unexecuted_builtin_tools(self):
        serving = make_serving()
        serving.use_harmony = False
        request = ResponsesRequest(
            model="x",
            input="search",
            tools=[{"type": "web_search"}],
        )

        response = asyncio.run(serving.prevalidate_qwen_exo_request(request))

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"not supported", response.body)

    def test_developer_message_skips_unsupported_tool_types(self):
        from sglang.srt.entrypoints.harmony_utils import get_developer_message
        from sglang.srt.entrypoints.openai.protocol import ResponseTool

        tools = [
            ResponseTool(
                type="function",
                name="get_weather",
                description="Look up weather.",
                parameters={"type": "object"},
            ),
            ResponseTool(type="web_search"),
            ResponseTool(type="namespace", name="codex"),
            ResponseTool(type="mcp"),
        ]
        msg = get_developer_message(instructions="be helpful", tools=tools)
        self.assertIsNotNone(msg)


class ResponsesThinkingDefaultTestCase(unittest.TestCase):
    def test_default_template_disables_thinking_when_reasoning_is_omitted(self):
        serving = make_serving()
        serving.reasoning_parser = "qwen3"
        serving.default_chat_template_kwargs = {
            "enable_thinking": False,
            "preserve_thinking": False,
        }
        serving.template_manager.reasoning_config = SimpleNamespace(
            toggle_param="enable_thinking",
            default_enabled=True,
            special_case=None,
        )

        self.assertFalse(
            serving._is_thinking_enabled_for_request(
                ResponsesRequest(model="x", input="inspect", store=False)
            )
        )

    def test_explicit_reasoning_overrides_disabled_template_default(self):
        serving = make_serving()
        serving.reasoning_parser = "qwen3"
        serving.default_chat_template_kwargs = {"enable_thinking": False}
        serving.template_manager.reasoning_config = SimpleNamespace(
            toggle_param="enable_thinking",
            default_enabled=True,
            special_case=None,
        )

        self.assertTrue(
            serving._is_thinking_enabled_for_request(
                ResponsesRequest(
                    model="x",
                    input="inspect",
                    reasoning={"effort": "high"},
                    store=False,
                )
            )
        )

    def test_explicit_none_disables_reasoning_boundary_and_observer_mode(self):
        class FakeRuntime:
            reasoning_end_token_id = 99

            def reasoning_budget_for_effort(self, effort):
                return 3072

            def __init__(self):
                self.observed = []

            def register_generation_prompt(self, *_args, **_kwargs):
                pass

            def observe_generation_result(self, _request_id, _result, **kwargs):
                self.observed.append(kwargs)

        async def generate(_request, _raw_request):
            yield {
                "text": "answer",
                "output_ids": [1],
                "meta_info": {
                    "prompt_tokens": 2,
                    "finish_reason": {"type": "stop"},
                },
            }

        serving = make_serving()
        serving.reasoning_parser = "qwen3"
        serving.default_chat_template_kwargs = {"enable_thinking": True}
        serving.template_manager.reasoning_config = SimpleNamespace(
            toggle_param="enable_thinking",
            default_enabled=True,
            special_case=None,
        )
        serving.tokenizer_manager.generate_request.side_effect = generate
        runtime = FakeRuntime()
        raw_request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime))
        )
        adapted_request = GenerateReqInput(
            input_ids=[1, 2],
            sampling_params={"max_new_tokens": 8},
            stream=False,
            rid="resp-explicit-none",
        )
        request = ResponsesRequest(
            model="x",
            input="inspect",
            reasoning={"effort": "none"},
            store=False,
        )

        async def collect():
            snapshots = []
            async for current in serving._generate_with_builtin_tools(
                "resp-explicit-none",
                [1, 2],
                adapted_request,
                {"max_new_tokens": 8},
                SimpleContext(),
                raw_request=raw_request,
                response_request=request,
            ):
                snapshots.append(current)
            return snapshots

        snapshots = asyncio.run(collect())
        generated_request = serving.tokenizer_manager.generate_request.call_args.args[0]

        self.assertNotIn("stop_token_ids", generated_request.sampling_params)
        self.assertNotIn(
            "qwen_exo_reasoning_budget",
            generated_request.sampling_params.get("custom_params") or {},
        )
        self.assertEqual(snapshots[-1].last_output["text"], "answer")


class NativeThinkContinuationTestCase(unittest.TestCase):



    def test_score_bias_logprobs_start_at_earliest_capture_span(self):
        prompt = list(range(1000))

        self.assertEqual(
            OpenAIServingResponses._score_bias_logprob_start_len(
                prompt,
                ({"start": 720, "end": 848}, {"start": 600, "end": 700}),
            ),
            599,
        )
        self.assertEqual(
            OpenAIServingResponses._score_bias_logprob_start_len(prompt, ()),
            len(prompt),
        )
        self.assertEqual(
            OpenAIServingResponses._score_bias_logprob_start_len(
                prompt, ({"start": -1, "end": 10}, {"start": 900, "end": 1200})
            ),
            len(prompt),
        )

    def test_forced_boundary_continuation_observes_each_token_once(self):
        """After the budget cutoff the answer continues in a second request;
        cumulative chunks must reach the observer as deltas, once each."""
        class FakeTokenizer:
            @staticmethod
            def encode(text, add_special_tokens=False):
                del add_special_tokens
                return [200 + index for index, _ in enumerate(text.split())]

            @staticmethod
            def decode(token_ids, skip_special_tokens=False):
                del skip_special_tokens
                return "</think>" if token_ids == [99] else ""

        class FakeTokenizerManager:
            def __init__(self):
                self.tokenizer = FakeTokenizer()
                self.server_args = SimpleNamespace(incremental_streaming_output=False)
                self.model_config = SimpleNamespace(context_len=1024)
                self.num_reserved_tokens = 0
                self.requests = []

            def generate_request(self, request, _raw_request):
                self.requests.append(request)
                request_index = len(self.requests)

                async def generate():
                    if request_index == 1:
                        yield {
                            "text": "<think>draft",
                            "output_ids": [10, 11],
                            "meta_info": {
                                "prompt_tokens": 2,
                                "cached_tokens": 0,
                                "completion_tokens": 2,
                                "finish_reason": {"type": "length", "length": 2},
                            },
                        }
                    else:
                        yield {
                            "text": "final",
                            "output_ids": [20],
                            "meta_info": {
                                "prompt_tokens": len(request.input_ids),
                                "completion_tokens": 1,
                                "output_token_logprobs": [-0.1],
                            },
                        }
                        yield {
                            "text": "final answer",
                            "output_ids": [20, 21],
                            "meta_info": {
                                "prompt_tokens": len(request.input_ids),
                                "completion_tokens": 2,
                                "output_token_logprobs": [-0.1, -0.2],
                                "finish_reason": {"type": "stop", "matched": 0},
                            },
                        }

                return generate()

        class FakeRuntime:
            reasoning_end_token_id = 99

            def reasoning_budget_for_effort(self, effort):
                return 2

            def __init__(self):
                self.observed = []
                self.boundaries = []

            def register_generation_prompt(self, *_args, **_kwargs):
                pass

            def think_shaping_params(self, _max_reasoning_tokens):
                return None

            def observe_generation_result(self, _request_id, result, **kwargs):
                self.observed.append((result, kwargs))

            def record_forced_reasoning_boundary(self, request_id, **kwargs):
                self.boundaries.append((request_id, kwargs))

        serving = object.__new__(OpenAIServingResponses)
        serving.use_harmony = False
        serving.tokenizer_manager = FakeTokenizerManager()
        runtime = FakeRuntime()
        raw_request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime))
        )
        adapted_request = GenerateReqInput(
            input_ids=[1, 2],
            sampling_params={"max_new_tokens": 32},
            stream=False,
            rid="resp-native-think",
        )
        context = SimpleContext()

        async def collect():
            snapshots = []
            async for current in serving._generate_with_builtin_tools(
                "resp-native-think",
                [1, 2],
                adapted_request,
                {"max_new_tokens": 32},
                context,
                raw_request=raw_request,
            ):
                snapshots.append(dict(current.last_output))
            return snapshots

        snapshots = asyncio.run(collect())

        self.assertEqual(serving.tokenizer_manager.requests[1].input_ids[-1], 99)
        self.assertNotIn("finish_reason", snapshots[0]["meta_info"])
        self.assertIn("stop over thinking", snapshots[1]["text"])
        self.assertTrue(snapshots[1]["text"].endswith("</think>"))
        self.assertEqual(
            snapshots[-1]["text"],
            snapshots[1]["text"] + "final answer",
        )
        self.assertEqual(runtime.boundaries[0][0], "resp-native-think")
        self.assertEqual(runtime.boundaries[0][1]["token_ids"][-1], 99)
        self.assertEqual(runtime.observed[-2][0]["output_ids"], [20])
        self.assertEqual(runtime.observed[-1][0]["output_ids"], [21])
        self.assertEqual(
            runtime.observed[-1][0]["meta_info"]["output_token_logprobs"],
            [-0.2],
        )


class ContinuationCacheRegressionTestCase(CustomTestCase):
    def test_phase_two_preserves_score_bias_logprob_window(self):
        serving = make_serving()
        serving.tokenizer_manager.model_config.context_len = 512
        tokenizer = serving.tokenizer_manager.tokenizer

        def encode(text, add_special_tokens=False):
            del add_special_tokens
            return [] if not text else list(range(len(str(text).split())))

        tokenizer.encode.side_effect = encode
        tokenizer.decode.side_effect = lambda token_ids, skip_special_tokens=False: (
            "</think>" if list(token_ids) == [99] else ""
        )

        calls = []

        def generate(request, _raw_request):
            calls.append(request)
            request_index = len(calls)

            async def results():
                if request_index == 1:
                    yield {
                        "text": "<think>draft",
                        "output_ids": [10, 11],
                        "meta_info": {
                            "prompt_tokens": 100,
                            "cached_tokens": 96,
                            "completion_tokens": 2,
                            "finish_reason": {"type": "length", "length": 2},
                        },
                    }
                else:
                    yield {
                        "text": "final",
                        "output_ids": [20],
                        "meta_info": {
                            "prompt_tokens": len(request.input_ids),
                            "completion_tokens": 1,
                            "finish_reason": {"type": "stop", "matched": 0},
                        },
                    }

            return results()

        serving.tokenizer_manager.generate_request.side_effect = generate

        class FakeRuntime:
            reasoning_end_token_id = 99
            score_bias_enabled = True

            def reasoning_budget_for_effort(self, effort):
                return 2

            @staticmethod
            def think_shaping_params(_max_reasoning_tokens):
                return None

            @staticmethod
            def score_bias_payload(_request_id, _prompt_ids):
                return ()

            @staticmethod
            def score_bias_capture_payload(_request_id, _prompt_ids):
                return ({"start": 70, "end": 80},)

            @staticmethod
            def register_generation_prompt(*_args, **_kwargs):
                pass

            @staticmethod
            def observe_generation_result(*_args, **_kwargs):
                pass

            @staticmethod
            def record_forced_reasoning_boundary(*_args, **_kwargs):
                pass

        runtime = FakeRuntime()
        raw_request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime))
        )
        adapted_request = GenerateReqInput(
            input_ids=list(range(100)),
            sampling_params={"max_new_tokens": 32},
            return_logprob=True,
            logprob_start_len=0,
            stream=False,
            rid="resp-continuation-cache",
        )

        async def collect():
            snapshots = []
            async for current in serving._generate_with_builtin_tools(
                "resp-continuation-cache",
                adapted_request.input_ids,
                adapted_request,
                {"max_new_tokens": 32},
                SimpleContext(),
                raw_request=raw_request,
            ):
                snapshots.append(current)
            return snapshots

        asyncio.run(collect())

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].logprob_start_len, 69)
        self.assertEqual(calls[1].logprob_start_len, 69)
        self.assertEqual(calls[1].input_ids[:100], list(range(100)))


class ResponsePromptEncodingRegressionTestCase(CustomTestCase):
    @staticmethod
    def _tokenizer():
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast

        words = [
            "<unk>", "<bos>", "public", "private", "current", "old", "new",
            "alpha", "beta", "image", "patch", "answer",
        ]
        backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), "<unk>"))
        backend.pre_tokenizer = WhitespaceSplit()
        backend.post_processor = TemplateProcessing(
            single="<bos> $A", special_tokens=[("<bos>", 1)]
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="<unk>", bos_token="<bos>"
        )

    def _fixture(self, *, context_len=64, image_patches=2):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.sampling.sampling_params import SamplingParams

        serving = make_serving(is_multimodal=True)
        tokenizer = self._tokenizer()
        manager = object.__new__(TokenizerManager)
        manager.tokenizer = tokenizer
        manager.model_config = SimpleNamespace(
            is_multimodal=True,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            context_len=context_len,
            vocab_size=len(tokenizer),
        )
        manager.context_len = context_len
        manager.max_req_input_len = context_len - 1
        manager.num_reserved_tokens = 0
        manager.allow_auto_truncate = False
        manager.validate_total_tokens = True
        manager.is_generation = True
        manager.preferred_sampling_params = {}
        manager.sampling_params_class = SamplingParams
        manager.async_dynamic_batch_tokenizer = None
        manager.rid_to_state = {}
        manager.enable_trace = False
        manager.disaggregation_mode = "null"
        manager.server_args = SimpleNamespace(
            incremental_streaming_output=False,
            language_only=False,
            encoder_transfer_backend=None,
            limit_mm_data_per_request=None,
            enable_return_hidden_states=False,
            enable_custom_logit_processor=False,
            disaggregation_transfer_backend=None,
        )

        class ImageProcessor:
            async def process_mm_data_async(self, *, input_text, **_kwargs):
                # A real multimodal processor supplies expanded IDs, not the
                # text tokenizer's placeholder IDs. Keep expansion synthetic.
                return SimpleNamespace(
                    input_ids=tokenizer.encode(input_text)
                    + [tokenizer.convert_tokens_to_ids("patch")] * image_patches,
                    token_type_ids=None,
                    mm_items=[],
                )

        manager.mm_processor = ImageProcessor()
        tokenized_requests = {}

        async def generate(request, _raw_request):
            request.normalize_batch_and_arguments()
            manager._init_req_state(request)
            tokenized = await manager._tokenize_one_request(request)
            tokenized_requests[request.rid] = tokenized
            # Permit another request to preprocess before this one completes.
            await asyncio.sleep(0)
            # The real tokenizer manager removes a completed scheduler request
            # before its final result is consumed by the serving layer.
            del manager.rid_to_state[request.rid]
            yield {
                "text": "answer",
                "output_ids": [tokenizer.convert_tokens_to_ids("answer")],
                "meta_info": {
                    "prompt_tokens": len(tokenized.input_ids),
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "finish_reason": {"type": "stop"},
                },
            }

        manager.generate_request = generate
        serving.tokenizer_manager = manager

        def process_messages(chat_request, _is_multimodal):
            texts = []
            images = []
            for message in chat_request.messages:
                if isinstance(message.content, str):
                    texts.append(message.content)
                elif isinstance(message.content, list):
                    for part in message.content:
                        if part.type == "text":
                            texts.append(part.text)
                        elif part.type == "image_url":
                            images.append(part.image_url.url)
            prompt = " ".join(texts)
            return MessageProcessingResult(
                prompt=prompt,
                prompt_ids=tokenizer.encode(prompt, add_special_tokens=False),
                image_data=images or None,
                audio_data=None,
                video_data=None,
                modalities=["image"] if images else None,
                stop=[],
            )

        serving._process_messages = process_messages
        runtime = SimpleNamespace(
            config=SimpleNamespace(memory_enabled=True),
            observer=SimpleNamespace(mode="off"),
            max_output_tokens=3,
            score_bias_enabled=False,
            reasoning_end_token_id=None,
            telemetry=SimpleNamespace(emit=lambda *_args, **_kwargs: None),
            memory_block_for_turn=_no_memory_block,
            has_restored_capsule=lambda _request_id: False,
            initial_gdn_selection=lambda **_kwargs: None,
            activation_editor_request=lambda _spec, **_kwargs: {"spec": None, "cache_identity": "off"},
            track_generation=lambda _request_id, generator: generator,
            register_generation_prompt=lambda *_args, **_kwargs: None,
            observe_generation_result=lambda *_args, **_kwargs: None,
        )

        def raw_request(original_instructions="public"):
            return SimpleNamespace(
                app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime)),
                state=SimpleNamespace(
                    qwen_exo_original_instructions=original_instructions,
                    qwen_exo_original_extra_key=None,
                ),
            )

        return serving, tokenizer, tokenized_requests, raw_request

    def test_small_output_budgets_and_speculative_reserves(self):
        for requested, context_len, reserved, expected in (
            (1, 64, 0, 1), (2, 64, 0, 2), (3, 64, 0, 3),
            (64, 8, 3, 2), (None, 8, 3, 2), (64, 7, 3, 1),
        ):
            with self.subTest(requested=requested, context=context_len, reserved=reserved):
                serving, _tokenizer, tokenized, raw_request = self._fixture(
                    context_len=context_len,
                )
                serving.tokenizer_manager.num_reserved_tokens = reserved
                raw_request().app.state.qwen_exo_runtime.max_output_tokens = 128
                request = ResponsesRequest(
                    model="x", instructions="public", input="current",
                    request_id="resp_budget", max_output_tokens=requested, store=False,
                )
                response = asyncio.run(serving.create_responses(request, raw_request()))
                self.assertEqual(getattr(response, "status", None), "completed",
                                 getattr(response, "body", b""))
                self.assertEqual(response.usage.output_tokens, 1)
                self.assertEqual(tokenized[request.request_id].sampling_params.max_new_tokens,
                                 expected)

    def test_planning_prompt_and_store_share_public_history_across_server_copies(self):
        serving, _tokenizer, _tokenized, raw_request = self._fixture(context_len=128)
        runtime = raw_request().app.state.qwen_exo_runtime
        runtime.config = SimpleNamespace(
            reasoning_mode="dynamic", force_auto_reasoning=False, memory_enabled=True
        )
        planned = []
        rendered = []

        async def plan(_request_id, messages, *, request, **_kwargs):
            planned.append((request._responses_conversation.messages, messages))
            return "low"

        async def memory(*_args, **_kwargs):
            return "private"

        original_make_request = serving._make_request

        async def capture_prompt(request, previous, tokenizer):
            result = await original_make_request(request, previous, tokenizer)
            rendered.append((request._responses_conversation.messages, result[0]))
            return result

        runtime.plan_reasoning_effort = plan
        runtime.memory_block_for_turn = memory
        serving._make_request = capture_prompt
        request = ResponsesRequest(
            model="x", instructions="public", request_id="resp_public_history",
            input=[
                {"role": "developer", "content": "alpha"},
                {"role": "user", "content": "current"},
                {"type": "reasoning", "summary": [{"text": "inspect result"}]},
                {"type": "function_call", "call_id": "call_probe", "name": "probe",
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_probe", "output": "old"},
            ],
            max_output_tokens=3, store=True,
        )
        response = asyncio.run(serving.create_responses(request, raw_request()))
        self.assertEqual(getattr(response, "status", None), "completed",
                         getattr(response, "body", b""))
        public = planned[0][0]
        self.assertIs(rendered[0][0], public)
        self.assertEqual(public, [
            {"role": "system", "content": "alpha"},
            {"role": "user", "content": "current"},
            {"role": "assistant", "reasoning_content": "inspect result"},
            {"role": "assistant", "tool_calls": [{
                "id": "call_probe", "type": "function",
                "function": {"name": "probe", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "call_probe", "content": "old"},
        ])
        self.assertEqual(rendered[0][1][:-1], planned[0][1])
        self.assertEqual(rendered[0][1][0], {"role": "system", "content": "public\n\nalpha"})
        self.assertEqual(rendered[0][1][-1], {"role": "assistant", "content": "private"})
        self.assertEqual(serving.msg_store[request.request_id], public)
        self.assertIsNot(serving.msg_store[request.request_id], public)
        self.assertNotIn("answer", json.dumps(public))
        self.assertNotIn("private", json.dumps(public))

        chained = ResponsesRequest(
            model="x", instructions="public", input="new", previous_response_id=response.id,
        )
        full = ResponsesRequest(model="x", instructions="public", input=[
            *request.input, *[item.model_dump() for item in response.output],
            {"role": "user", "content": "new"},
        ])
        self.assertEqual(serving._construct_input_messages(chained, response),
                         serving._construct_input_messages(full))
        self.assertEqual(public[-1]["content"], "old")

        # Re-dispatching the same request object starts a new lifecycle, even
        # when an existing input container was edited rather than replaced.
        request.input[-1]["output"] = "new"
        repeated = asyncio.run(serving.create_responses(request, raw_request()))
        self.assertEqual(getattr(repeated, "status", None), "completed",
                         getattr(repeated, "body", b""))
        self.assertEqual(planned[-1][0][-1]["content"], "new")
        self.assertEqual(serving.msg_store[request.request_id][-1]["content"], "new")
        self.assertEqual(public[-1]["content"], "old")

        invalid = request.model_copy(update={
            "input": [{"type": "unsupported_item"}], "request_id": "resp_invalid_history",
        })
        error = asyncio.run(serving.create_responses(invalid, raw_request()))
        self.assertEqual(error.status_code, 400)
        self.assertIn("Unsupported Responses API input item", json.loads(error.body)["error"]["message"])
        self.assertNotIn(invalid.request_id, serving.msg_store)

    def test_bos_counts_for_usage_and_context_limit_but_not_internal_prompt(self):
        from sglang.srt.entrypoints.openai.serving_responses import (
            _ResponsePromptEncoding,
        )

        serving, tokenizer, tokenized, raw_request = self._fixture(context_len=4)
        request = ResponsesRequest(
            model="x", instructions="public", input="current",
            request_id="resp_bos", max_output_tokens=3, store=False,
        )
        response = asyncio.run(serving.create_responses(request, raw_request()))
        self.assertEqual(
            getattr(response, "status", None), "completed", getattr(response, "body", b"")
        )
        self.assertEqual(response.usage.input_tokens, 3)
        self.assertEqual(list(tokenized[request.request_id].input_ids), [1, 2, 4])

        encoding = _ResponsePromptEncoding(tokenizer)
        encoding.encode("public current")
        internal_ids = serving._request_prompt_token_ids(
            GenerateReqInput(text="public current"), prompt_encoding=encoding
        )
        self.assertEqual(internal_ids, [2, 4])
        self.assertEqual(encoding.encode("public current"), [1, 2, 4])

        overflow = request.model_copy(
            update={"input": "current current", "request_id": "resp_bos_overflow"}
        )
        error = asyncio.run(serving.create_responses(overflow, raw_request()))
        self.assertEqual(error.status_code, 400)
        self.assertEqual(json.loads(error.body)["error"]["code"], "context_length_exceeded")

    def test_private_capacity_rebuild_generates_only_current_public_prompt(self):
        serving, _tokenizer, tokenized, raw_request = self._fixture(context_len=5)
        request = ResponsesRequest(
            model="x", instructions="private private private", input="current",
            request_id="resp_rebuilt", max_output_tokens=3, store=False,
        )
        response = asyncio.run(serving.create_responses(request, raw_request()))
        self.assertEqual(
            getattr(response, "status", None), "completed", getattr(response, "body", b"")
        )
        self.assertEqual(response.usage.input_tokens, 3)
        self.assertEqual(list(tokenized[request.request_id].input_ids), [1, 2, 4])

    def test_changed_tool_output_and_history_are_isolated_across_requests(self):
        serving, tokenizer, tokenized, raw_request = self._fixture()

        def request(request_id, history, tool_output):
            return ResponsesRequest(
                model="x", instructions="public", request_id=request_id,
                input=[
                    {"role": "user", "content": history},
                    {"type": "function_call", "call_id": "call_probe",
                     "name": "probe", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_probe",
                     "output": tool_output},
                    {"role": "user", "content": "current"},
                ],
                max_output_tokens=3, store=False,
            )

        async def collect():
            first, second = await asyncio.gather(
                serving.create_responses(request("resp_alpha", "old", "alpha"), raw_request()),
                serving.create_responses(request("resp_beta", "new", "beta"), raw_request()),
            )
            third = await serving.create_responses(
                request("resp_changed", "old", "beta"), raw_request()
            )
            return first, second, third

        responses = asyncio.run(collect())
        for response, expected in zip(
            responses, ["public old alpha current", "public new beta current", "public old beta current"]
        ):
            with self.subTest(prompt=expected):
                self.assertEqual(
                    getattr(response, "status", None), "completed", getattr(response, "body", b"")
                )
                self.assertEqual(response.usage.input_tokens, 5)
                self.assertEqual(
                    list(tokenized[response.id].input_ids), tokenizer.encode(expected)
                )

    def test_multimodal_expansion_controls_usage_and_overflow(self):
        for context_len in (8, 5):
            with self.subTest(context_len=context_len):
                serving, _tokenizer, tokenized, raw_request = self._fixture(
                    context_len=context_len, image_patches=2
                )
                request = ResponsesRequest(
                    model="x", instructions="public", request_id="resp_image",
                    input=[{"role": "user", "content": [
                        {"type": "input_text", "text": "image"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                    ]}],
                    max_output_tokens=3, store=False,
                )
                response = asyncio.run(serving.create_responses(request, raw_request()))
                if context_len == 8:
                    self.assertEqual(
                        getattr(response, "status", None), "completed", getattr(response, "body", b"")
                    )
                    self.assertEqual(response.usage.input_tokens, 5)
                    self.assertEqual(list(tokenized[request.request_id].input_ids), [1, 2, 9, 10, 10])
                else:
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(
                        json.loads(response.body)["error"]["code"], "context_length_exceeded"
                    )


if __name__ == "__main__":
    unittest.main()
