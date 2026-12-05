import asyncio
import json
import unittest
from unittest.mock import Mock, patch

from utils import (
    collect_stream_events,
    event_payloads,
    event_types,
    find_completed_event,
    make_serving,
)

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    RequestResponseMetadata,
    ResponsesRequest,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _StreamFixture:
    def __init__(self, serving, request):
        self.serving = serving
        self.request = request
        self.request_metadata = RequestResponseMetadata(request_id=request.request_id)

    def run(self, chunks):
        async def gen():
            for ch in chunks:
                yield ch

        async def collect():
            return await collect_stream_events(
                self.serving.responses_stream_generator_non_harmony(
                    self.request,
                    sampling_params={},
                    result_generator=gen(),
                    model_name="x",
                    tokenizer=Mock(),
                    request_metadata=self.request_metadata,
                )
            )

        return asyncio.run(collect())


def _engine_chunk(text, completion_tokens, *, finish=False, finish_reason=None):
    if finish_reason is None and finish:
        finish_reason = {"type": "stop"}
    return {
        "text": text,
        "meta_info": {
            "id": "rid",
            "prompt_tokens": 5,
            "completion_tokens": completion_tokens,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "finish_reason": finish_reason,
        },
    }


class NonHarmonyStreamTestCase(unittest.TestCase):
    def test_terminal_usage_matches_json_and_internal_accounting(self):
        from openai.types.responses import (
            Response,
            ResponseCompletedEvent,
            ResponseIncompleteEvent,
        )
        from sglang.srt.entrypoints.context import SimpleContext

        for details_enabled in (False, True):
            for cached_tokens in (0, 3):
                for finish_type in ("stop", "length"):
                    with self.subTest(
                        details_enabled=details_enabled,
                        cached_tokens=cached_tokens,
                        finish_type=finish_type,
                    ):
                        serving = make_serving()
                        serving.enable_prompt_tokens_details = details_enabled
                        serving.reasoning_parser = None
                        serving.tool_call_parser = None
                        chunk = _engine_chunk(
                            "done", 7, finish_reason={"type": finish_type}
                        )
                        chunk["meta_info"].update(
                            prompt_tokens=11, cached_tokens=cached_tokens,
                            reasoning_tokens=2,
                        )
                        request = ResponsesRequest(
                            model="x", input="hi", stream=True, store=True,
                        )
                        fixture = _StreamFixture(serving, request)
                        payloads = event_payloads(fixture.run([chunk]))
                        self.assertIsNone(payloads[0]["response"]["usage"])
                        self.assertIsNone(payloads[1]["response"]["usage"])
                        event_type = (
                            ResponseIncompleteEvent if finish_type == "length"
                            else ResponseCompletedEvent
                        )
                        terminal = event_type.model_validate(payloads[-1])
                        stored_stream_usage = serving.response_store[
                            request.request_id
                        ].model_dump()["usage"]

                        context = SimpleContext()
                        context.last_output = chunk
                        metadata = RequestResponseMetadata(request_id=request.request_id)

                        async def empty_generator():
                            for _ in ():
                                yield None

                        response = asyncio.run(serving.responses_full_generator(
                            request.model_copy(update={"stream": False}),
                            sampling_params={}, result_generator=empty_generator(),
                            context=context, model_name="x",
                            tokenizer=serving.tokenizer_manager.tokenizer,
                            request_metadata=metadata,
                        ))
                        parsed = Response.model_validate_json(response.model_dump_json())
                        expected = {
                            "input_tokens": 11,
                            "input_tokens_details": {"cached_tokens": cached_tokens},
                            "output_tokens": 7,
                            "output_tokens_details": {"reasoning_tokens": 2},
                            "total_tokens": 18,
                        }
                        self.assertEqual(terminal.response.usage.model_dump(), expected)
                        self.assertEqual(parsed.usage.model_dump(), expected)
                        self.assertEqual(stored_stream_usage, expected)
                        self.assertEqual(
                            serving.response_store[request.request_id].model_dump()["usage"],
                            expected,
                        )
                        self.assertEqual(
                            fixture.request_metadata.final_usage_info,
                            metadata.final_usage_info,
                        )
                        self.assertEqual(metadata.final_usage_info.prompt_tokens, 11)
                        self.assertEqual(metadata.final_usage_info.completion_tokens, 7)

    def test_harmony_terminal_usage_preserves_nested_cached_tokens(self):
        from openai.types.responses import Response, ResponseCompletedEvent
        from sglang.srt.entrypoints.context import StreamingHarmonyContext

        for details_enabled in (False, True):
            with self.subTest(details_enabled=details_enabled):
                serving = make_serving()
                serving.use_harmony = True
                serving.enable_prompt_tokens_details = details_enabled
                # No generated content is needed to exercise terminal accounting;
                # avoid loading a Harmony tokenizer for this CPU-only boundary test.
                with patch(
                    "sglang.srt.entrypoints.context.get_streamable_parser_for_assistant",
                    return_value=Mock(current_content="", messages=[]),
                ):
                    context = StreamingHarmonyContext(messages=[], tool_sessions={})
                context.num_prompt_tokens = 11
                context.num_output_tokens = 7
                context.num_cached_tokens = 3
                context.num_reasoning_tokens = 2
                request = ResponsesRequest(model="x", input="hi", store=False)
                metadata = RequestResponseMetadata(request_id=request.request_id)

                async def empty_generator():
                    for _ in ():
                        yield None

                async def collect():
                    return await collect_stream_events(serving.responses_stream_generator(
                        request, {}, empty_generator(), context, "x",
                        serving.tokenizer_manager.tokenizer, metadata,
                    ))

                events = asyncio.run(collect())
                terminal = ResponseCompletedEvent.model_validate(find_completed_event(events))
                response = asyncio.run(serving.responses_full_generator(
                    request, {}, empty_generator(), context, "x",
                    serving.tokenizer_manager.tokenizer, metadata,
                ))
                parsed = Response.model_validate_json(response.model_dump_json())
                expected = {
                    "input_tokens": 11,
                    "input_tokens_details": {"cached_tokens": 3},
                    "output_tokens": 7,
                    "output_tokens_details": {"reasoning_tokens": 2},
                    "total_tokens": 18,
                }
                self.assertEqual(terminal.response.usage.model_dump(), expected)
                self.assertEqual(parsed.usage.model_dump(), expected)
                self.assertEqual(metadata.final_usage_info.prompt_tokens_details.cached_tokens, 3)

    def test_emits_typed_sse_events_in_order(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        request = ResponsesRequest(model="x", input="hi", stream=True, store=False)
        fixture = _StreamFixture(serving, request)
        events = fixture.run(
            [
                _engine_chunk("Hel", 1),
                _engine_chunk("Hello", 2),
                _engine_chunk("Hello world", 4, finish=True),
            ]
        )

        types = event_types(events)
        self.assertEqual(types[0], "response.created")
        self.assertEqual(types[1], "response.in_progress")
        for ev in (
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
        ):
            self.assertIn(ev, types)
        self.assertEqual(types[-1], "response.completed")

        seqs = [p["sequence_number"] for p in event_payloads(events)]
        self.assertEqual(seqs, list(range(len(seqs))))

    def test_length_finish_emits_incomplete_event(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None
        request = ResponsesRequest(model="x", input="hi", stream=True, store=False)

        events = _StreamFixture(serving, request).run(
            [
                _engine_chunk(
                    "partial",
                    16,
                    finish_reason={"type": "length", "length": 16},
                )
            ]
        )
        payloads = event_payloads(events)
        terminal = payloads[-1]

        self.assertEqual(event_types(events)[-1], "response.incomplete")
        self.assertNotIn("response.completed", event_types(events))
        self.assertEqual(terminal["response"]["status"], "incomplete")
        self.assertEqual(
            terminal["response"]["incomplete_details"],
            {"reason": "max_output_tokens"},
        )

    def test_reasoning_effort_none_streams_with_null_response_effort(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        request = ResponsesRequest(
            model="x",
            input="hi",
            stream=True,
            store=False,
            reasoning={"effort": "none"},
        )
        events = _StreamFixture(serving, request).run(
            [_engine_chunk("OK", 1, finish=True)]
        )
        payloads = event_payloads(events)
        created = next(item for item in payloads if item["type"] == "response.created")
        completed = find_completed_event(events)

        self.assertIsNone(created["response"]["reasoning"]["effort"])
        self.assertIsNone(completed["response"]["reasoning"]["effort"])
        self.assertFalse(
            any(item["type"].startswith("response.reasoning_") for item in payloads)
        )

    def test_required_tool_choice_emits_function_call_events(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None

        request = ResponsesRequest(
            model="x",
            input="hi",
            stream=True,
            store=False,
            tool_choice="required",
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
        )
        payload = '[{"name": "get_weather", "parameters": {"city": "Beijing"}}]'

        chunks = []
        sent = 0
        while sent < len(payload):
            sent += min(8, len(payload) - sent)
            chunks.append(
                _engine_chunk(payload[:sent], sent, finish=sent == len(payload))
            )

        fixture = _StreamFixture(serving, request)
        events = fixture.run(chunks)
        types = event_types(events)

        self.assertIn("response.function_call_arguments.delta", types)
        self.assertIn("response.function_call_arguments.done", types)
        self.assertIn("response.output_item.added", types)
        self.assertIn("response.output_item.done", types)
        self.assertNotIn("response.output_text.delta", types)

        added_kinds = [
            payload["item"]["type"]
            for payload in event_payloads(events)
            if payload.get("type") == "response.output_item.added"
        ]
        self.assertIn("function_call", added_kinds)

    def test_final_output_preserves_text_tool_text_order(self):
        from sglang.srt.function_call.core_types import (
            StreamingParseResult,
            ToolCallItem,
        )

        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = "qwen3_coder"

        request = ResponsesRequest(
            model="x",
            input="hi",
            stream=True,
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                }
            ],
        )

        scripted = [
            StreamingParseResult(normal_text="I'll check.", calls=[]),
            StreamingParseResult(
                normal_text="",
                calls=[
                    ToolCallItem(
                        tool_index=0,
                        name="get_weather",
                        parameters='{"city": "Beijing"}',
                    )
                ],
            ),
            StreamingParseResult(normal_text="It's sunny.", calls=[]),
        ]
        chunks = [
            _engine_chunk(" " * 3, 3),
            _engine_chunk(" " * 10, 10),
            _engine_chunk(" " * 14, 14, finish=True),
        ]

        script_iter = iter(scripted)

        def fake_parse_stream_chunk(delta):
            sp = next(script_iter)
            return sp.normal_text, sp.calls

        with patch(
            "sglang.srt.entrypoints.openai.serving_responses.FunctionCallParser"
        ) as parser_cls:
            parser_cls.return_value.detector.supports_structural_tag.return_value = True
            parser_cls.return_value.parse_stream_chunk.side_effect = (
                fake_parse_stream_chunk
            )
            fixture = _StreamFixture(serving, request)
            events = fixture.run(chunks)

        completed = find_completed_event(events)
        output = completed["response"]["output"]
        kinds = [item["type"] for item in output]
        self.assertEqual(kinds, ["message", "function_call", "message"])
        self.assertEqual(output[0]["content"][0]["text"], "I'll check.")
        self.assertEqual(output[1]["name"], "get_weather")
        self.assertEqual(output[2]["content"][0]["text"], "It's sunny.")

    def test_multi_token_chunk_finishes_open_tool_call_before_text(self):
        """Speculative decoding streams several tokens per chunk, so one chunk
        can carry a call's closing arguments and the newline after
        </tool_call>. The parser returns that newline as normal text, which
        closed the open call before its closing arguments were applied: the
        real call lost its closing brace and a nameless call with arguments
        "}" followed, so agents saw malformed tool calls."""
        import json

        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = "qwen3_coder"
        request = ResponsesRequest(
            model="x",
            input="hi",
            stream=True,
            store=False,
            tools=[
                {
                    "type": "function",
                    "name": "run_shell",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                    },
                }
            ],
        )
        head = "<tool_call>\n<function=run_shell>\n<parameter=command>\nls -la"
        full = head + "\n</parameter>\n</function>\n</tool_call>\n"

        events = _StreamFixture(serving, request).run(
            [_engine_chunk(head, 8), _engine_chunk(full, 16, finish=True)]
        )

        output = find_completed_event(events)["response"]["output"]
        calls = [item for item in output if item["type"] == "function_call"]
        self.assertEqual([call["name"] for call in calls], ["run_shell"])
        self.assertEqual(json.loads(calls[0]["arguments"]), {"command": "ls -la"})


class QwenImplicitToolBoundaryTestCase(unittest.TestCase):
    """Replay synthetic raw deltas through both real parser stages."""

    TOOL = {
        "type": "function",
        "name": "run_shell",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    }
    CALL = (
        "<tool_call>\n<function=run_shell>\n"
        "<parameter=command>printf safe</parameter>\n"
        "</function>\n</tool_call>"
    )

    def _serving(self, incremental=False):
        serving = make_serving()
        serving.reasoning_parser = "qwen3"
        serving.tool_call_parser = "qwen3_coder"
        serving.template_manager.force_reasoning = True
        serving.tokenizer_manager.server_args.incremental_streaming_output = incremental
        return serving

    def _request(self, **overrides):
        fields = dict(
            model="x", input="synthetic tool boundary", stream=True,
            store=False, tools=[self.TOOL],
        )
        fields.update(overrides)
        return ResponsesRequest(**fields)

    def _replay(self, parts, *, incremental=False, finish_type="stop", **overrides):
        serving = self._serving(incremental)
        request = self._request(**overrides)
        chunks = []
        full = ""
        for index, part in enumerate(parts):
            full += part
            chunks.append(_engine_chunk(part if incremental else full, index + 1))
        # A separate empty terminal delta must flush rejected/pending text.
        chunks.append(_engine_chunk(
            "" if incremental else full, len(parts),
            finish_reason={"type": finish_type},
        ))
        events = _StreamFixture(serving, request).run(chunks)
        nonstream = serving._make_response_output_items(
            request, full, tokenizer=serving.tokenizer_manager.tokenizer,
        )
        return event_payloads(events), [item.model_dump() for item in nonstream]

    def _assert_one_call(self, payloads, nonstream, expected_reasoning):
        terminal = payloads[-1]
        self.assertEqual(terminal["type"], "response.completed")
        output = terminal["response"]["output"]
        for items in (output, nonstream):
            self.assertEqual([item["type"] for item in items], ["reasoning", "function_call"])
            self.assertEqual(items[0]["content"][0]["text"].strip(), expected_reasoning.strip())
            self.assertEqual(items[1]["name"], "run_shell")
            self.assertEqual(json.loads(items[1]["arguments"]), {"command": "printf safe"})
        added_calls = [
            event for event in payloads
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "function_call"
        ]
        self.assertEqual(len(added_calls), 1)
        done_args = [
            event for event in payloads
            if event["type"] == "response.function_call_arguments.done"
        ]
        self.assertEqual(len(done_args), 1)
        self.assertEqual(json.loads(done_args[0]["arguments"]), {"command": "printf safe"})
        streamed_args = "".join(
            event["delta"] for event in payloads
            if event["type"] == "response.function_call_arguments.delta"
        )
        self.assertEqual(json.loads(streamed_args), {"command": "printf safe"})
        reasoning_done = next(
            index for index, event in enumerate(payloads)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        )
        self.assertLess(reasoning_done, payloads.index(added_calls[0]))
        self.assertFalse(any(event["type"] == "response.output_text.delta" for event in payloads))

    def test_split_raw_tags_and_late_think_close_dispatch_once(self):
        for incremental in (False, True):
            for prefix in ("", "<think>"):
                for suffix in ("", "</think>"):
                    with self.subTest(incremental=incremental, prefix=prefix, suffix=suffix):
                        raw = prefix + "I will use the declared tool.\n" + self.CALL + suffix
                        payloads, nonstream = self._replay(list(raw), incremental=incremental)
                        self._assert_one_call(payloads, nonstream, "I will use the declared tool.")

    def test_quoted_example_then_real_call_keeps_example_in_reasoning(self):
        reasoning = "Quoted example:\n```xml\n" + self.CALL + "\n```\nNow call it.\n"
        for parts in ([reasoning + self.CALL], list(reasoning + self.CALL)):
            with self.subTest(chunks=len(parts)):
                payloads, nonstream = self._replay(parts)
                self._assert_one_call(payloads, nonstream, reasoning)

    def test_explicit_think_close_preserves_normal_tool_routing(self):
        payloads, nonstream = self._replay(list("Reasoning.\n</think>" + self.CALL))
        self._assert_one_call(payloads, nonstream, "Reasoning.")

    def test_implicit_recovery_rejects_undeclared_disallowed_and_invalid_calls(self):
        cases = [
            ("none", self.CALL, {"tool_choice": "none"}),
            ("no_tools", self.CALL, {"tools": []}),
            ("unknown", self.CALL.replace("function=run_shell", "function=unknown"), {}),
            ("missing_required", "<tool_call><function=run_shell></function></tool_call>", {}),
            ("unexpected_argument", self.CALL.replace("parameter=command", "parameter=unknown"), {}),
            ("incomplete", self.CALL.removesuffix("</tool_call>"), {}),
            ("quoted", "```xml\n" + self.CALL + "\n```", {}),
        ]
        for label, text, overrides in cases:
            for incremental in (False, True):
                with self.subTest(case=label, incremental=incremental):
                    raw = "Still reasoning.\n" + text
                    payloads, nonstream = self._replay(list(raw), incremental=incremental, **overrides)
                    self.assertEqual(payloads[-1]["type"], "response.completed")
                    for items in (payloads[-1]["response"]["output"], nonstream):
                        self.assertEqual([item["type"] for item in items], ["reasoning"])
                        self.assertEqual(items[0]["content"][0]["text"], raw)
                    self.assertFalse(any(
                        event["type"].startswith("response.function_call_arguments")
                        for event in payloads
                    ))

    def test_length_terminal_flushes_incomplete_call_as_reasoning(self):
        raw = "Still reasoning.\n" + self.CALL.removesuffix("</tool_call>")
        payloads, nonstream = self._replay(list(raw), finish_type="length")
        self.assertEqual(payloads[-1]["type"], "response.incomplete")
        for items in (payloads[-1]["response"]["output"], nonstream):
            self.assertEqual([item["type"] for item in items], ["reasoning"])
            self.assertEqual(items[0]["content"][0]["text"], raw)

    def test_chat_stream_routes_real_parser_output_once(self):
        async def collect(parts, request):
            serving = self._serving()
            offsets, reasoning_parsers, tool_parsers, has_calls = {}, {}, {}, {}
            events = []
            full = ""
            for index, part in enumerate(parts + [""]):
                full += part
                terminal = index == len(parts)
                chunk = _engine_chunk(full, index + 1, finish=terminal)
                async for event in serving._generate_stream_content(
                    content=chunk, index=0, request=request,
                    stream_offsets=offsets, reasoning_parser_dict=reasoning_parsers,
                    parser_dict=tool_parsers, has_tool_calls=has_calls,
                    choice_logprobs=None, finish_reason_type="stop" if terminal else None,
                    continuous_usage_stats=False, prompt_tokens={},
                    reasoning_tokens={}, completion_tokens={},
                ):
                    events.append(event)
            return event_payloads(events)

        for choice in ("auto", "required", "none", "run_shell", "other_tool"):
            enabled = choice in ("auto", "required", "run_shell")
            with self.subTest(tool_choice=choice):
                request = ChatCompletionRequest(
                    model="x", messages=[{"role": "user", "content": "synthetic"}],
                    tools=[
                        {"type": "function", "function": {
                            **{key: value for key, value in self.TOOL.items() if key != "type"},
                            "name": name,
                        }}
                        for name in ("run_shell", "other_tool")
                    ],
                    tool_choice=(
                        choice if choice in ("auto", "required", "none")
                        else {"type": "function", "function": {"name": choice}}
                    ),
                    stream=True, stream_reasoning=True, separate_reasoning=True,
                )
                raw = "Reasoning.\n" + self.CALL
                payloads = asyncio.run(collect(list(raw), request))
                deltas = [event["choices"][0]["delta"] for event in payloads]
                calls = [call for delta in deltas for call in (delta.get("tool_calls") or [])]
                reasoning = "".join(delta.get("reasoning_content") or "" for delta in deltas)
                if enabled:
                    self.assertEqual(reasoning.strip(), "Reasoning.")
                    self.assertEqual([call["function"]["name"] for call in calls if call["function"].get("name")], ["run_shell"])
                    self.assertEqual(json.loads("".join(call["function"].get("arguments") or "" for call in calls)), {"command": "printf safe"})
                else:
                    self.assertFalse(calls)
                    self.assertEqual(reasoning, raw)
                chunk = _engine_chunk(raw, 1, finish=True)
                chunk["meta_info"]["weight_version"] = "synthetic"
                response = self._serving()._build_chat_response(request, [chunk], 0)
                message = response.choices[0].message
                if enabled:
                    self.assertEqual(message.reasoning_content.strip(), "Reasoning.")
                    self.assertEqual([call.function.name for call in message.tool_calls], ["run_shell"])
                    self.assertEqual(json.loads(message.tool_calls[0].function.arguments), {"command": "printf safe"})
                else:
                    self.assertFalse(message.tool_calls)
                    self.assertEqual(message.reasoning_content, raw)


if __name__ == "__main__":
    unittest.main()
