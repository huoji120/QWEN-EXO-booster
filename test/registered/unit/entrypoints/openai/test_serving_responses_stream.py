import asyncio
import json
import unittest
from types import SimpleNamespace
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


class ExactQwenBoundaryTokenizer:
    """Ordinary UTF-8 bytes and an added control ID have distinct provenance."""

    close_id = 500000
    eos_id = 500001

    def __init__(self):
        self.decode_calls = 0

    def get_added_vocab(self):
        return {"</think>": self.close_id, "<|im_end|>": self.eos_id}

    def convert_tokens_to_ids(self, token):
        return self.get_added_vocab().get(token)

    def decode(self, ids, **kwargs):
        self.decode_calls += 1
        data = bytearray()
        for token in ids:
            if token == self.close_id:
                data.extend(b"</think>")
            elif token == self.eos_id:
                data.extend(b"<|im_end|>")
            else:
                data.append(token)
        return data.decode("utf-8", errors="replace")

    def tokens_with_ends(self, text, *, control=True):
        tokens, ends = [], []
        index = 0
        while index < len(text):
            if control and text.startswith("</think>", index):
                index += len("</think>")
                tokens.append(self.close_id)
                ends.append(index)
            else:
                for token in text[index].encode("utf-8"):
                    tokens.append(token)
                    ends.append(index + 1)
                index += 1
        return tokens, ends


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
            for item in items:
                if item["type"] == "message":
                    self.assertFalse("".join(part.get("text", "") for part in item["content"]).strip())
            items = [item for item in items if item["type"] != "message"]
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
        self.assertFalse("".join(
            event["delta"] for event in payloads
            if event["type"] == "response.output_text.delta"
        ).strip())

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


class QwenVerifiedToolBoundaryTestCase(QwenImplicitToolBoundaryTestCase):
    PREFIX = 'A double quote (") needs escaping. 中文\n'

    def _token_replay(self, parts, *, incremental=False, control=True,
                      mismatch=False, synthetic=False, forced_position=None, **overrides):
        serving = self._serving(incremental)
        tokenizer = ExactQwenBoundaryTokenizer()
        serving.tokenizer_manager.tokenizer = tokenizer
        request = self._request(**overrides)
        raw = "".join(parts)
        ids, ends = tokenizer.tokens_with_ends(raw, control=control)
        if mismatch:
            ids[0] = ord("Z")
        chunks, offset, token_offset = [], 0, 0
        for part in parts:
            offset += len(part)
            end = token_offset
            while end < len(ids) and ends[end] <= offset:
                end += 1
            chunk = _engine_chunk(part if incremental else raw[:offset], end)
            chunk["output_ids"] = ids[token_offset:end] if incremental else ids[:end]
            if synthetic:
                chunk["_synthetic_reasoning_boundary"] = True
            if forced_position is not None and offset > forced_position:
                chunk["_forced_reasoning_end_position"] = forced_position
            chunks.append(chunk)
            token_offset = end
        # EOS is present in generated IDs, absent from detokenized terminal text.
        terminal = _engine_chunk("" if incremental else raw, len(ids) + 1, finish=True)
        terminal["output_ids"] = [tokenizer.eos_id] if incremental else ids + [tokenizer.eos_id]
        if synthetic:
            terminal["_synthetic_reasoning_boundary"] = True
        if forced_position is not None:
            terminal["_forced_reasoning_end_position"] = forced_position
        chunks.append(terminal)
        payloads = event_payloads(_StreamFixture(serving, request).run(chunks))
        nonstream = serving._make_response_output_items(
            request, raw, tokenizer,
            output_ids=None if synthetic else ids + [tokenizer.eos_id],
            forced_reasoning_end=forced_position,
        )
        return payloads, [item.model_dump() for item in nonstream]

    def test_verified_control_all_text_splits_and_stream_modes(self):
        for prefix in (self.PREFIX, "An unmatched ` in prose.\n", "An unmatched ``` fence.\n"):
            raw = prefix + "</think> \n" + self.CALL
            for incremental in (False, True):
                partitions = [[raw[:split], raw[split:]] for split in range(len(raw) + 1)]
                partitions.append(list(raw))
                for parts in partitions:
                    with self.subTest(prefix=prefix, incremental=incremental, sizes=list(map(len, parts))):
                        events, full = self._token_replay(parts, incremental=incremental)
                        self._assert_one_call(events, full, prefix)

    def test_ordinary_spelling_mismatch_and_synthetic_ids_do_not_override(self):
        raw = self.PREFIX + "</think>" + self.CALL
        for options in ({"control": False}, {"mismatch": True}, {"synthetic": True}):
            for incremental in (False, True):
                with self.subTest(options=options, incremental=incremental):
                    events, full = self._token_replay(list(raw), incremental=incremental, **options)
                    self.assertEqual(events[-1]["type"], "response.completed")
                    for items in (events[-1]["response"]["output"], full):
                        self.assertEqual([item["type"] for item in items], ["reasoning"])
                        self.assertEqual(items[0]["content"][0]["text"], raw)

    def test_verified_override_keeps_admission_and_immediate_boundary(self):
        cases = [
            (self.CALL, {"tool_choice": "none"}),
            (self.CALL, {"tools": []}),
            (self.CALL.replace("function=run_shell", "function=unknown"), {}),
            (self.CALL.replace("parameter=command", "parameter=unknown"), {}),
            ("<tool_call><function=run_shell></function></tool_call>", {}),
            (self.CALL.removesuffix("</tool_call>"), {}),
            ("Here is an example:\n" + self.CALL, {}),
            ("```xml\n" + self.CALL + "\n```", {}),
        ]
        for suffix, overrides in cases:
            raw = self.PREFIX + "</think> \n" + suffix
            for incremental in (False, True):
                with self.subTest(suffix=suffix, overrides=overrides, incremental=incremental):
                    events, full = self._token_replay(list(raw), incremental=incremental, **overrides)
                    self.assertEqual(events[-1]["type"], "response.completed")
                    for items in (events[-1]["response"]["output"], full):
                        self.assertEqual([item["type"] for item in items], ["reasoning"])
                        self.assertEqual(items[0]["content"][0]["text"], raw)

    def test_verified_override_preserves_forced_chat_tool_name(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        raw = self.PREFIX + "</think>" + self.CALL
        tokenizer = ExactQwenBoundaryTokenizer()
        ids, _ = tokenizer.tokens_with_ends(raw)
        request = ChatCompletionRequest(
            model="x", messages=[{"role": "user", "content": "synthetic"}],
            tools=[{"type": "function", "function": {
                key: value for key, value in self.TOOL.items() if key != "type"
            }}],
            tool_choice={"type": "function", "function": {"name": "other_tool"}},
        )
        parser = ReasoningParser("qwen3", force_reasoning=True,
                                 request=request, tokenizer=tokenizer)
        self.assertEqual(parser.parse_non_stream(raw, output_ids=ids), (raw, ""))

    def test_ids_ahead_of_utf8_text_buffered_reasoning_and_repeated_cumulative(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        raw = self.PREFIX + "</think>" + self.CALL
        for incremental in (False, True):
            tokenizer = ExactQwenBoundaryTokenizer()
            ids, _ = tokenizer.tokens_with_ends(raw)
            parser = ReasoningParser("qwen3", stream_reasoning=False, force_reasoning=True,
                                     request=self._request(), tokenizer=tokenizer)
            # The first byte of Chinese text is not independently printable.
            byte_cut = ids.index(0xE4) + 1
            self.assertEqual(parser.parse_stream_chunk(
                "", output_ids=ids[:byte_cut], incremental_output_ids=incremental,
            ), ("", ""))
            self.assertEqual(parser.parse_stream_chunk(
                "", output_ids=ids[byte_cut:] if incremental else ids,
                incremental_output_ids=incremental,
            ), ("", ""))
            reasoning, normal = [], []
            for char in raw:
                r, n = parser.parse_stream_chunk(
                    char, output_ids=[] if incremental else ids,
                    incremental_output_ids=incremental,
                )
                reasoning.append(r or "")
                normal.append(n or "")
            r, n = parser.parse_stream_end()
            self.assertEqual("".join(reasoning) + (r or ""), self.PREFIX)
            self.assertEqual("".join(normal) + (n or ""), self.CALL)
            self.assertEqual(tokenizer.decode_calls, 2)

    def test_ordinary_quoted_marker_before_true_control_and_missing_ids(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        reasoning = 'Example: "</think>' + self.CALL + '"\n' + self.PREFIX
        raw = reasoning + "</think>" + self.CALL
        tokenizer = ExactQwenBoundaryTokenizer()
        ids = [*reasoning.encode("utf-8"), tokenizer.close_id, *self.CALL.encode("utf-8")]
        parser = ReasoningParser("qwen3", force_reasoning=True,
                                 request=self._request(), tokenizer=tokenizer)
        self.assertEqual(parser.parse_non_stream(raw, output_ids=ids), (reasoning, self.CALL))
        for missing in (True, False):
            parser = ReasoningParser("qwen3", force_reasoning=True,
                                     request=self._request() if missing else None,
                                     tokenizer=tokenizer)
            if missing:
                parser.parse_stream_chunk("", output_ids=None)
            first = parser.parse_stream_chunk(raw, output_ids=ids)
            last = parser.parse_stream_end()
            self.assertEqual((first[0] or "") + (last[0] or ""), raw)
            self.assertFalse((first[1] or "") + (last[1] or ""))

    def test_chat_and_memory_rounds_use_actual_generated_ids(self):
        raw = self.PREFIX + "</think>" + self.CALL
        for incremental in (False, True):
            serving = self._serving(incremental)
            tokenizer = ExactQwenBoundaryTokenizer()
            serving.tokenizer_manager.tokenizer = tokenizer
            ids, _ = tokenizer.tokens_with_ends(raw)
            request = ChatCompletionRequest(
                model="x", messages=[{"role": "user", "content": "synthetic"}],
                tools=[{"type": "function", "function": {
                    key: value for key, value in self.TOOL.items() if key != "type"
                }}], stream=True, stream_reasoning=True, separate_reasoning=True,
            )
            chunk = _engine_chunk(raw, len(ids), finish=True)
            chunk["output_ids"] = ids
            chunk["meta_info"]["weight_version"] = "synthetic"

            async def collect():
                events = []
                async for event in serving._generate_stream_content(
                    content=chunk, index=0, request=request, stream_offsets={},
                    reasoning_parser_dict={}, parser_dict={}, has_tool_calls={},
                    choice_logprobs=None, finish_reason_type="stop",
                    continuous_usage_stats=False, prompt_tokens={}, reasoning_tokens={},
                    completion_tokens={},
                ):
                    events.append(event)
                return event_payloads(events)

            payloads = asyncio.run(collect())
            deltas = [event["choices"][0]["delta"] for event in payloads]
            calls = [call for delta in deltas for call in (delta.get("tool_calls") or [])]
            self.assertEqual([call["function"]["name"] for call in calls if call["function"].get("name")], ["run_shell"])
            self.assertEqual(json.loads("".join(call["function"].get("arguments") or "" for call in calls)), {"command": "printf safe"})
            message = serving._build_chat_response(request, [chunk], 0).choices[0].message
            self.assertEqual(message.reasoning_content, self.PREFIX)
            self.assertEqual([call.function.name for call in message.tool_calls], ["run_shell"])
            memory, client = serving._parse_memory_round_calls(self._request(), raw, output_ids=ids)
            self.assertFalse(memory)
            self.assertEqual(len(client), 1)
            self.assertEqual(serving._parse_memory_round_calls(self._request(), raw), ([], []))

    def test_server_forced_boundary_midquote_routes_ordinary_answer(self):
        for prefix in ('Unfinished "quote', "Unfinished `code", "Unfinished ```code"):
            prefix += "\nlet me do this now stop over thinking\n"
            raw = prefix + "</think>\n1776"
            for incremental in (False, True):
                for split in range(len(raw) + 1):
                    with self.subTest(prefix=prefix, incremental=incremental, split=split):
                        events, full = self._token_replay(
                            [raw[:split], raw[split:]], incremental=incremental,
                            synthetic=True, forced_position=len(prefix),
                        )
                        for items in (events[-1]["response"]["output"], full):
                            self.assertEqual([item["type"] for item in items], ["reasoning", "message"])
                            self.assertEqual(items[0]["content"][0]["text"], prefix)
                            self.assertEqual(items[1]["content"][0]["text"].strip(), "1776")

    def test_forced_boundary_offset_must_match_exact_marker_and_not_request_fields(self):
        prefix = 'Unfinished "quote\n'
        raw = prefix + "</think>1776"
        for position in (-1, True, len(prefix) + 1, len(raw) + 10):
            with self.subTest(position=position):
                events, full = self._token_replay(
                    list(raw), synthetic=True, forced_position=position,
                )
                self.assertEqual([item["type"] for item in full], ["reasoning"])
                self.assertEqual(events[-1]["response"]["output"][0]["content"][0]["text"], raw)
        _, full = self._token_replay(
            list(raw), synthetic=True, _forced_reasoning_end_position=len(prefix),
        )
        self.assertEqual([item["type"] for item in full], ["reasoning"])

    def test_forced_boundary_retains_tools_and_memory_round_reconstruction(self):
        prefix = self.PREFIX + "\nlet me do this now stop over thinking\n"
        raw = prefix + "</think>" + self.CALL
        for incremental in (False, True):
            events, full = self._token_replay(
                list(raw), incremental=incremental, synthetic=True,
                forced_position=len(prefix),
            )
            self._assert_one_call(events, full, prefix)
        serving = self._serving()
        serving.tokenizer_manager.tokenizer = ExactQwenBoundaryTokenizer()
        memory, client = serving._parse_memory_round_calls(
            self._request(), raw, output_ids=None, forced_reasoning_end=len(prefix),
        )
        self.assertFalse(memory)
        self.assertEqual(len(client), 1)
        context = SimpleNamespace(qwen_exo_memory_rounds=[{
            "text": raw, "output_ids": None, "forced_reasoning_end": len(prefix), "calls": [],
        }])
        items = serving._memory_round_output_items(
            self._request(), context, serving.tokenizer_manager.tokenizer,
        )
        self.assertEqual([item.type for item in items], ["reasoning", "function_call"])


class MaxAcceptedBoundaryTestCase(unittest.TestCase):
    TOOL = QwenImplicitToolBoundaryTestCase.TOOL
    CALL = QwenImplicitToolBoundaryTestCase.CALL
    _serving = QwenImplicitToolBoundaryTestCase._serving
    _assert_one_call = QwenImplicitToolBoundaryTestCase._assert_one_call
    _token_replay = QwenVerifiedToolBoundaryTestCase._token_replay

    def _request(self, **overrides):
        return QwenImplicitToolBoundaryTestCase._request(
            self, reasoning={"effort": "max"}, **overrides,
        )

    def _assert_no_action(self, events, full, raw):
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertFalse(any(
            event["type"].startswith("response.function_call_arguments") for event in events
        ))
        for items in (events[-1]["response"]["output"], full):
            self.assertEqual([item["type"] for item in items], ["reasoning"])
            self.assertEqual(items[0]["content"][0]["text"], raw)

    def test_implicit_tool_never_closes_max_for_every_text_split(self):
        raw = "Think first.\n" + self.CALL
        for incremental in (False, True):
            for split in range(len(raw) + 1):
                events, full = self._token_replay(
                    [raw[:split], raw[split:]], incremental=incremental,
                )
                self._assert_no_action(events, full, raw)

    def test_actual_floor_close_all_suffix_splits_and_character_chunks(self):
        prefix = "r" * 8192
        suffix = "</think>" + self.CALL
        for incremental in (False, True):
            partitions = [[prefix, suffix[:split], suffix[split:]] for split in range(len(suffix) + 1)]
            partitions.append([prefix, *suffix])
            for parts in partitions:
                events, full = self._token_replay(parts, incremental=incremental)
                self._assert_one_call(events, full, prefix)

    def test_underfloor_spoof_missing_ids_and_synthetic_close_fail_closed(self):
        for incremental in (False, True):
            raw = "r" * 8191 + "</think>" + self.CALL
            events, full = self._token_replay([raw], incremental=incremental)
            self._assert_no_action(events, full, raw)
            raw = "r" * 8192 + "</think>" + self.CALL
            for options in (
                {"control": False}, {"mismatch": True}, {"synthetic": True},
                {"synthetic": True, "forced_position": 8192},
            ):
                events, full = self._token_replay([raw], incremental=incremental, **options)
                self._assert_no_action(events, full, raw)

    def test_ids_ahead_of_utf8_text_and_literal_tool_before_real_close(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        prefix = "r" * (8192 - len(self.CALL.encode("utf-8")) - 3) + self.CALL + "中"
        raw = prefix + "</think>" + self.CALL
        tokenizer = ExactQwenBoundaryTokenizer()
        ids, _ = tokenizer.tokens_with_ends(raw)
        for incremental in (False, True):
            for stream_reasoning in (False, True):
                parser = ReasoningParser(
                    "qwen3", stream_reasoning=stream_reasoning, force_reasoning=True,
                    request=self._request(), tokenizer=tokenizer,
                )
                reasoning, normal = [], []
                r, n = parser.parse_stream_chunk("", output_ids=ids, incremental_output_ids=incremental)
                reasoning.append(r)
                normal.append(n)
                for chunk in (prefix, *raw[len(prefix):]):
                    r, n = parser.parse_stream_chunk(
                        chunk, output_ids=[] if incremental else ids,
                        incremental_output_ids=incremental,
                    )
                    reasoning.append(r)
                    normal.append(n)
                r, n = parser.parse_stream_end()
                self.assertEqual("".join(reasoning) + r, prefix)
                self.assertEqual("".join(normal) + n, self.CALL)
                self.assertFalse(parser.max_boundary_pending)

    def test_generated_opener_counts_but_prefilled_and_closing_markers_do_not(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        class Tokenizer(ExactQwenBoundaryTokenizer):
            start_id = 500002

            def get_added_vocab(self):
                return {**super().get_added_vocab(), "<think>": self.start_id}

            def decode(self, ids, **kwargs):
                expanded = []
                for token in ids:
                    expanded.extend(b"<think>" if token == self.start_id else [token])
                return super().decode(expanded, **kwargs)

        tokenizer = Tokenizer()
        for count in (8190, 8191):
            reasoning = "<think>" + "r" * count
            raw = reasoning + "</think>" + self.CALL
            ids = [tokenizer.start_id, *([ord("r")] * count), tokenizer.close_id, *self.CALL.encode()]
            parser = ReasoningParser("qwen3", force_reasoning=True, request=self._request(), tokenizer=tokenizer)
            self.assertEqual(
                parser.parse_non_stream(raw, output_ids=ids),
                (reasoning, self.CALL) if count == 8191 else (raw, ""),
            )
        # A prefilled opener belongs to input, never the generated-ID count.
        raw = "r" * 8191 + "</think>" + self.CALL
        ids = [*([ord("r")] * 8191), tokenizer.close_id, *self.CALL.encode()]
        parser = ReasoningParser(
            "qwen3", force_reasoning=True, request=self._request(input="<think>"), tokenizer=tokenizer,
        )
        self.assertEqual(parser.parse_non_stream(raw, output_ids=ids), (raw, ""))

    def test_internal_round_floor_is_explicit_not_mutable_request_counter(self):
        from qwen_exo_booster.think_shaping_policy import MAX_EFFORT_FLOOR_KEY
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        request = self._request()
        request._qwen_exo_reasoning_tokens_consumed = 100000
        tokenizer = ExactQwenBoundaryTokenizer()
        raw = "r</think>" + self.CALL
        ids, _ = tokenizer.tokens_with_ends(raw)
        # Re-parsing an initial phase cannot borrow its own already-updated count.
        parser = ReasoningParser("qwen3", request=request, tokenizer=tokenizer, force_reasoning=True)
        self.assertEqual(parser.parse_non_stream(raw, output_ids=ids), (raw, ""))
        serving = self._serving()
        serving.tokenizer_manager.tokenizer = tokenizer
        self.assertEqual(serving._parse_memory_round_calls(request, raw, output_ids=ids), ([], []))
        memory, client = serving._parse_memory_round_calls(
            request, raw, output_ids=ids, min_reasoning_tokens=0,
        )
        self.assertFalse(memory)
        self.assertEqual([call.name for call in client], ["run_shell"])
        context = SimpleNamespace(qwen_exo_memory_rounds=[{
            "text": raw, "output_ids": ids, "calls": [], MAX_EFFORT_FLOOR_KEY: 0,
        }])
        items = serving._memory_round_output_items(request, context, tokenizer)
        self.assertEqual([item.type for item in items], ["reasoning", "function_call"])
        # Even after the floor is spent, a real close is still mandatory.
        implicit_ids, _ = tokenizer.tokens_with_ends(self.CALL)
        self.assertEqual(serving._parse_memory_round_calls(
            request, self.CALL, output_ids=implicit_ids, min_reasoning_tokens=0,
        ), ([], []))

    def test_full_chat_stream_never_exposes_early_action_and_reports_length(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        for valid in (False, True):
            for incremental in (False, True):
                tokenizer = ExactQwenBoundaryTokenizer()
                prefix = "r" * 8192 if valid else "Think first."
                raw = prefix + ("</think>" if valid else "") + self.CALL
                ids, ends = tokenizer.tokens_with_ends(raw)
                serving = self._serving(incremental)
                serving.tokenizer_manager.tokenizer = tokenizer
                request = ChatCompletionRequest(
                    model="x", messages=[{"role": "user", "content": "synthetic"}],
                    reasoning_effort="max", stream=True,
                    chat_template_kwargs={"force_nonempty_content": True},
                    tools=[{"type": "function", "function": {
                        key: value for key, value in self.TOOL.items() if key != "type"
                    }}],
                )
                chunks, previous, token_offset = [], 0, 0
                for offset in (len(prefix), len(prefix) + 4, len(raw)):
                    end = token_offset
                    while end < len(ids) and ends[end] <= offset:
                        end += 1
                    chunk = _engine_chunk(raw[previous:offset] if incremental else raw[:offset], end)
                    chunk["output_ids"] = ids[token_offset:end] if incremental else ids[:end]
                    chunks.append(chunk)
                    previous, token_offset = offset, end
                terminal = _engine_chunk("" if incremental else raw, len(ids) + 1, finish=True)
                terminal["output_ids"] = [tokenizer.eos_id] if incremental else ids + [tokenizer.eos_id]
                chunks.append(terminal)

                async def generate(*args):
                    for chunk in chunks:
                        yield chunk

                serving.tokenizer_manager.generate_request = generate

                async def collect():
                    return [chunk async for chunk in serving._generate_chat_stream(
                        GenerateReqInput(input_ids=[1], sampling_params={}), request, None,
                    ) if "[DONE]" not in chunk]

                payloads = event_payloads(asyncio.run(collect()))
                self.assertFalse(any("error" in payload for payload in payloads))
                choices = [choice for payload in payloads for choice in payload.get("choices", [])]
                calls = [call for choice in choices for call in (choice.get("delta", {}).get("tool_calls") or [])]
                self.assertEqual(bool(calls), valid)
                self.assertEqual(choices[-1]["finish_reason"], "tool_calls" if valid else "length")
                if valid:
                    self.assertEqual([call["function"]["name"] for call in calls if call["function"].get("name")], ["run_shell"])
                else:
                    self.assertEqual("".join(choice.get("delta", {}).get("reasoning_content") or "" for choice in choices), raw)

    def test_chat_and_responses_nonstream_terminal_and_eos_trimming(self):
        from sglang.srt.entrypoints.context import SimpleContext
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager

        for prefix, control, missing in (("r", True, False), ("r" * 8192, False, False),
                                         ("r" * 8192, True, True), ("r" * 8192, True, False)):
            tokenizer = ExactQwenBoundaryTokenizer()
            # A literal marker inside tool arguments is payload, not a stop ID.
            call = self.CALL.replace("printf safe", "printf literal<|im_end|>")
            raw = prefix + "</think>" + call
            ids, _ = tokenizer.tokens_with_ends(raw, control=control)
            generated = ids + [tokenizer.eos_id]
            # Exercise the existing ID-based stop trim: payload text is not replaced.
            trimmed = DetokenizerManager.trim_matched_stop(
                SimpleNamespace(is_tool_call_parser_gpt_oss=False), generated,
                {"type": "stop", "matched": tokenizer.eos_id}, False,
            )
            self.assertEqual(tokenizer.decode(trimmed), raw)
            chunk = _engine_chunk(raw, len(generated), finish=True)
            chunk["meta_info"]["weight_version"] = "synthetic"
            if not missing:
                chunk["output_ids"] = generated
            serving = self._serving()
            serving.tokenizer_manager.tokenizer = tokenizer
            chat_request = ChatCompletionRequest(
                model="x", messages=[{"role": "user", "content": "synthetic"}],
                reasoning_effort="max", tools=[{"type": "function", "function": {
                    key: value for key, value in self.TOOL.items() if key != "type"
                }}],
            )
            choice = serving._build_chat_response(chat_request, [chunk], 0).choices[0]
            valid = len(prefix) == 8192 and control and not missing
            self.assertEqual(choice.finish_reason, "tool_calls" if valid else "length")
            self.assertEqual(bool(choice.message.tool_calls), valid)
            if valid:
                self.assertNotIn("<|im_end|>", choice.message.reasoning_content or "")
                self.assertEqual(json.loads(choice.message.tool_calls[0].function.arguments),
                                 {"command": "printf literal<|im_end|>"})

            response_request = self._request(stream=False)
            context = SimpleContext()
            context.append_output(chunk)

            async def run():
                async def generator():
                    yield context
                return await serving.responses_full_generator(
                    response_request, {}, generator(), context, "x", tokenizer,
                    RequestResponseMetadata(request_id=response_request.request_id),
                )

            response = asyncio.run(run())
            self.assertEqual(response.status, "completed" if valid else "incomplete")
            self.assertEqual(any(item.type == "function_call" for item in response.output), valid)


if __name__ == "__main__":
    unittest.main()
