import asyncio
import hashlib
import secrets
import time
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from qwen_exo_booster.compaction import CompactionSummary, ResponseCompactionError, ResponseCompactionService
from qwen_exo_booster.runtime import MemoryScopeError, QwenExoRuntime


def _runtime(tmp_path):
    runtime = object.__new__(QwenExoRuntime)
    runtime.config = SimpleNamespace(model_state_directory=tmp_path, memory_enabled=False,
        response_compaction_mode="active", response_compaction_max_history_tokens=262144,
        response_compaction_max_dropped_items=65536, context_length=262144, tp_size=1)
    runtime.model_identity = SimpleNamespace(fingerprint="model")
    runtime._compaction_summaries = OrderedDict()
    runtime._compaction_pending = set()
    runtime._compaction_state_leases = {}
    runtime._session_initial_gdn_pins = OrderedDict()
    runtime._session_initial_gdn_refresh_lock = asyncio.Lock()
    runtime._max_compaction_summaries = 16
    runtime._compaction_artifact_limit_bytes = 4 * 1024**3
    runtime.tokenizer_manager = SimpleNamespace()
    runtime.telemetry = SimpleNamespace(emit=lambda *args: None)
    runtime._check_response_memory_scope = lambda *args: None
    return runtime


def _record(runtime, *, owner="keyless", scope="shared", key=None):
    response_id = "resp_compact_test"
    selection = {"source_digest": "a" * 64, "state_identity": "b" * 64,
        "compaction_id": response_id, "scope": "conversation", "cache_namespace": "qwen-exo:v1:test"}
    directory = runtime._compaction_artifact_directory(selection)
    directory.mkdir(parents=True)
    artifact = directory / "rank-0000.pt"
    artifact.write_bytes(b"fixture-not-a-tensor")
    stat = artifact.stat()
    record = {"selection": selection, "source_digest": "a" * 64, "summary": "verified summary",
        "memory_key_id": key, "memory_scope": scope, "owner": owner,
        "model_fingerprint": "model", "expires_at": time.time() + 3600,
        "opaque": "qwen-exo-state-v2." + secrets.token_urlsafe(32),
        "artifacts": [(artifact, stat.st_size, stat.st_mtime_ns)]}
    record["opaque_digest"] = hashlib.sha256(record["opaque"].encode("ascii")).hexdigest()
    runtime._compaction_summaries[response_id] = record
    return response_id, record


@pytest.mark.parametrize("carrier_type", ["compaction", "reasoning"])
def test_stateful_and_stateless_carriers_share_server_owned_seed(tmp_path, carrier_type):
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime)
    items = [{"type": carrier_type, "encrypted_content": record["opaque"]}]
    payload = runtime._verified_response_compaction_envelope(items)
    assert payload["response_id"] == response_id
    assert runtime._normalize_response_compaction_input(items, payload) == [
        {"type": "message", "role": "assistant", "content": "verified summary"}]
    selection = runtime.initial_gdn_selection(previous_response_id=response_id, response_id="next")
    assert selection["state_identity"] == "b" * 64
    assert runtime._compaction_state_leases["next"] == response_id


def test_shared_memory_still_rejects_other_authenticated_key(tmp_path):
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime, owner="authenticated-key-a")
    with pytest.raises(MemoryScopeError):
        runtime._verified_response_compaction_envelope(
            [{"type": "compaction", "encrypted_content": record["opaque"]}], owner="authenticated-key-b")
    with pytest.raises(MemoryScopeError):
        runtime.initial_gdn_selection(previous_response_id=response_id, compaction_owner="authenticated-key-b")


def test_private_only_session_seed_does_not_select_global_memory(tmp_path):
    runtime = _runtime(tmp_path)
    key = "qxk_aaaaaaaaaaaaaaaa"
    response_id, _ = _record(runtime, owner=key, scope="private_only", key=key)
    assert runtime.initial_gdn_selection(previous_response_id=response_id,
        memory_key_id=key, memory_scope="private_only", compaction_owner=key)["scope"] == "conversation"
    assert runtime.initial_gdn_selection(memory_key_id=key, memory_scope="private_only", compaction_owner=key) is None


def test_expiry_does_not_delete_pending_job_artifact(tmp_path):
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime)
    artifact = record["artifacts"][0][0]
    record["expires_at"] = time.time() - 1
    runtime._compaction_state_leases["pending"] = response_id
    with pytest.raises(ResponseCompactionError):
        runtime.initial_gdn_selection(previous_response_id=response_id)
    assert artifact.exists()
    runtime._compaction_state_leases.clear()
    runtime._prune_compaction_states()
    assert not artifact.exists()


@pytest.mark.parametrize("failure", ["tamper", "missing", "fingerprint"])
def test_bad_state_never_degrades_to_summary_only(tmp_path, failure):
    runtime = _runtime(tmp_path)
    _, record = _record(runtime)
    opaque = record["opaque"]
    if failure == "tamper":
        opaque = opaque[:-1] + ("A" if opaque[-1] != "A" else "B")
    elif failure == "missing":
        record["artifacts"][0][0].unlink()
    else:
        runtime.model_identity.fingerprint = "other-model"
    with pytest.raises(ResponseCompactionError):
        runtime._verified_response_compaction_envelope([{"type": "reasoning", "encrypted_content": opaque}])


@pytest.mark.parametrize("failure", ["cancel", "missing-artifact", "output-overflow", None])
def test_publish_waits_for_summary_artifact_and_output_window(tmp_path, monkeypatch, failure):
    runtime = _runtime(tmp_path)
    prepared = SimpleNamespace(source_digest="a" * 64, prompt_token_ids=(1, 2), dropped_items=())
    observed = []

    class Service:
        def prepare_source(self, *args, **kwargs):
            return prepared

        async def summarize(self, **kwargs):
            assert not runtime._compaction_summaries
            if failure == "cancel":
                raise asyncio.CancelledError()
            export = kwargs["native_export_custom_params"]["qwen_exo_session_initial_gdn_export"]
            assert kwargs["native_export_custom_params"]["qwen_exo_dflash"] == "target_only"
            if failure != "missing-artifact":
                path = runtime._compaction_artifact_directory(export) / "rank-0000.pt"
                path.write_bytes(b"fixture")
            return CompactionSummary("summary", 2, 1, 0, "a" * 64)

        def output_items(self, *args):
            assert observed == ["validated"]
            assert not runtime._compaction_summaries
            if failure == "output-overflow":
                raise ResponseCompactionError("compaction_context_overflow", "fixture")
            return [{"role": "user", "content": "first"}]

    def validate(root, **kwargs):
        assert not runtime._compaction_summaries
        path = root / "session-initial-gdn" / kwargs["source_digest"] / kwargs["state_identity"] / "rank-0000.pt"
        if not path.exists():
            raise RuntimeError("missing fixture artifact")
        observed.append("validated")
        return {"prompt_tokens": 2, "completion_tokens": 1}

    monkeypatch.setattr("qwen_exo_booster.native_state_bank.validate_session_initial_gdn_artifacts", validate)
    runtime.compaction_service = Service()
    request = SimpleNamespace(request_id="job", input=[{"role": "user", "content": "first"}],
        previous_response_id=None, instructions=None, _qwen_exo_memory_key_id=None,
        _qwen_exo_memory_scope="shared", _qwen_exo_compaction_owner="keyless")
    if failure:
        with pytest.raises((asyncio.CancelledError, RuntimeError, ResponseCompactionError)):
            asyncio.run(runtime.compact_responses(request))
        assert not runtime._compaction_summaries
        assert not list(tmp_path.rglob("rank-*.pt"))
    else:
        result = asyncio.run(runtime.compact_responses(request))
        assert result["object"] == "response.compaction"
        assert len(result["output"][-1]["encrypted_content"]) < 100
        assert result["id"] in runtime._compaction_summaries
    assert not runtime._compaction_state_leases
    assert not runtime._compaction_pending


@pytest.mark.parametrize("scope", ["private", "super"])
def test_state_scope_downgrade_is_rejected(tmp_path, scope):
    runtime = _runtime(tmp_path)
    key = "qxk_aaaaaaaaaaaaaaaa"
    response_id, _ = _record(runtime, owner=key, scope=scope, key=key)
    with pytest.raises(MemoryScopeError):
        runtime.initial_gdn_selection(previous_response_id=response_id,
            memory_key_id=key, memory_scope="private_only", compaction_owner=key)


def test_restart_retains_hashed_opaque_binding_and_renews_idle_expiry(tmp_path):
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime)
    opaque = record.pop("opaque")
    record["expires_at"] = time.time() + 60
    runtime._persist_compaction_record(record)
    restarted = _runtime(tmp_path)
    restarted._restore_compaction_states()
    payload = restarted._verified_response_compaction_envelope([
        {"type": "compaction", "encrypted_content": opaque}])
    assert payload["response_id"] == response_id
    assert restarted._compaction_summaries[response_id]["expires_at"] > time.time() + 23 * 3600
    metadata = (runtime._compaction_artifact_directory(record["selection"]) / "metadata.json").read_text()
    assert opaque not in metadata


def _http_routes():
    # Load the actual route functions without importing CUDA/uvloop services.
    import ast
    import orjson
    from pathlib import Path
    from http import HTTPStatus
    from starlette.responses import JSONResponse, Response, StreamingResponse

    class Request(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(model="model", instructions=None, previous_response_id=None,
                             prompt_cache_key=None, request_id="request", stream=False,
                             background=False, extra_key=None)
            self.__dict__.update(kwargs)

        def model_copy(self, *, update):
            return Request(**{**vars(self), **update})

    async def access(*args, **kwargs):
        return None

    namespace = {"asyncio": asyncio, "orjson": orjson, "ResponsesCompactRequest": Request,
        "HTTPStatus": HTTPStatus,
        "_authenticated_memory_key_id": lambda raw: None,
        "_authenticated_memory_scope": lambda raw: "shared",
        "_authenticated_compaction_owner": lambda raw: "owner", "_response_memory_access_error": access,
        "Response": Response, "JSONResponse": JSONResponse, "StreamingResponse": StreamingResponse,
        "logger": SimpleNamespace(error=lambda *args: None, exception=lambda *args: None)}
    root = Path(__file__).resolve().parents[3] / "python/sglang/srt/entrypoints"
    for path, names in (
        (root / "openai/protocol.py", {"split_compaction_trigger"}),
        (root / "http_server.py", {"v1_responses_request", "v1_responses_compact_request",
                                  "_responses_compaction_request", "_responses_compaction_error"}),
    ):
        nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
        assert len(nodes) == len(names)
        for node in nodes:
            node.decorator_list = []
        module = ast.parse("from __future__ import annotations")
        module.body.extend(nodes)
        exec(compile(module, str(path), "exec"), namespace)
    return namespace, Request


def _route_context(namespace, *, mode="normal", previous=False):
    observed = {"calls": 0}
    started = asyncio.Event()
    history = [{"role": "user", "content": "FIRST"},
               {"role": "assistant", "content": "OLD TOOL EVIDENCE"},
               {"role": "user", "content": "MIDDLE"}]
    parent = SimpleNamespace(status="completed", _qwen_exo_compaction_owner="owner",
        output=[{"type": "message", "role": "assistant", "content": "FINAL"}])
    item = {"type": "compaction", "id": "cmp_result", "encrypted_content": "opaque-test-handle"}

    async def compact(request):
        observed.update(input=request.input, instructions=request.instructions,
                        owner=request._qwen_exo_compaction_owner, calls=observed["calls"] + 1)
        started.set()
        if mode in {"disconnect", "stream-cancel"}:
            try:
                await asyncio.Future()
            finally:
                observed["cancelled"] = True
        if mode == "generation-failure":
            raise RuntimeError("private source text must not reach wire")
        return {"id": "resp_compact_result", "object": "response.compaction", "created_at": 123,
            "output": [history[0], item], "usage": {"input_tokens": 7, "output_tokens": 3,
                "total_tokens": 10, "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}}}

    async def register(**kwargs):
        observed["registration"] = kwargs
        serving.response_store[kwargs["response_id"]] = SimpleNamespace(
            status="completed", _qwen_exo_compaction_owner=kwargs["compaction_owner"],
            output=[{"type": "message", "role": "assistant", "content": kwargs["summary"]}])
        serving.msg_store[kwargs["response_id"]] = list(kwargs["user_items"])
        if mode == "registration-failure":
            raise ValueError("registration failed")

    async def receive():
        if mode == "disconnect":
            await started.wait()
            return {"type": "http.disconnect"}
        await asyncio.Future()

    async def forbidden(*args, **kwargs):
        raise AssertionError("A compaction trigger must not enter normal model preparation/dispatch")

    def validate(item):
        if item.get("type") not in {None, "message", "function_call", "function_call_output", "reasoning"}:
            raise ValueError("Unsupported Responses API input item type")

    def error(message, **kwargs):
        return namespace["JSONResponse"](status_code=kwargs["status_code"],
            content={"error": {"message": message, "code": kwargs.get("err_type"), "param": kwargs.get("param")}})

    runtime = SimpleNamespace(compact_responses=compact, prepare_responses_request=forbidden,
        _compaction_carriers=QwenExoRuntime._compaction_carriers,
        _compaction_items=QwenExoRuntime._compaction_items,
        compaction_replay_payload=lambda response_id: ([history[0]], "summary"),
        discard_compaction_response=lambda response_id: observed.update(discarded=response_id))
    serving = SimpleNamespace(response_store_lock=asyncio.Lock(),
        response_store={"previous": parent} if previous else {},
        msg_store={"previous": history} if previous else {}, register_compaction_response=register,
        _normalize_response_items_for_chat=validate, tokenizer_manager=SimpleNamespace(served_model_name="model"),
        prevalidate_qwen_exo_request=forbidden, create_responses=forbidden, create_error_response=error)
    raw = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(qwen_exo_runtime=runtime,
        openai_serving_responses=serving)), receive=receive)
    return raw, observed, started, history, parent


@pytest.mark.parametrize("mode", ["normal", "disconnect", "registration-failure"])
def test_compact_route_replays_full_history_and_cleans_failures(mode):
    namespace, Request = _http_routes()

    async def scenario():
        raw, observed, _, history, parent = _route_context(namespace, mode=mode, previous=True)
        result = await namespace["v1_responses_compact_request"](Request(
            previous_response_id="previous", input=[{"role": "user", "content": "NEW"},
                {"type": "compaction_trigger", "id": None}], instructions="preserve exact identifiers"), raw)
        assert observed["input"] == [*history, *parent.output, {"role": "user", "content": "NEW"}]
        assert observed["instructions"] == "preserve exact identifiers"
        assert observed["owner"] == "owner" and observed["calls"] == 1
        if mode == "disconnect":
            assert result.status_code == 499 and observed["cancelled"]
        elif mode == "registration-failure":
            assert result.status_code == 500 and observed["discarded"] == "resp_compact_result"
            assert "resp_compact_result" not in raw.app.state.openai_serving_responses.response_store
            assert "resp_compact_result" not in raw.app.state.openai_serving_responses.msg_store
        else:
            assert result["object"] == "response.compaction"
            assert len(result["output"]) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["normal", "generation-failure", "registration-failure"])
def test_trigger_routes_without_generation_and_has_one_terminal(stream, mode):
    import json
    namespace, Request = _http_routes()

    async def scenario():
        raw, observed, _, _, _ = _route_context(namespace, mode=mode)
        result = await namespace["v1_responses_request"](Request(stream=stream,
            input=[{"role": "user", "content": "FIRST"}, {"type": "compaction_trigger"}]), raw)
        if stream:
            assert observed["calls"] == 0  # An unconsumed response owns no model task.
            chunks = [chunk async for chunk in result.body_iterator]
            assert chunks[0] == ": keep-alive\n\n"
            events = [json.loads(chunk.split("data: ", 1)[1]) for chunk in chunks if chunk.startswith("event:")]
            assert [event["sequence_number"] for event in events] == list(range(len(events)))
            if mode == "normal":
                assert [event["type"] for event in events] == ["response.created", "response.in_progress",
                    "response.output_item.added", "response.output_item.done", "response.completed"]
                assert {event["response"]["id"] for event in events if "response" in event} == {"resp_compact_result"}
                assert events[2]["item"]["id"] == events[3]["item"]["id"] == "cmp_result"
                wire = events[-1]["response"]
            else:
                assert [event["type"] for event in events] == ["error"]
                assert "private source text" not in str(events)
        elif mode == "normal":
            wire = result
        else:
            assert result.status_code == 500
        if mode == "normal":
            assert wire["object"] == "response" and wire["status"] == "completed"
            assert len(wire["output"]) == 1 and wire["output"][0]["type"] == "compaction"
            assert wire["usage"]["total_tokens"] == 10
            assert observed["registration"]["response_id"] == wire["id"]
        else:
            assert "resp_compact_result" not in raw.app.state.openai_serving_responses.response_store
        assert observed["calls"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("after_publication", [False, True])
def test_trigger_stream_close_joins_work_and_discards_undelivered_state(after_publication):
    namespace, Request = _http_routes()

    async def scenario():
        mode = "normal" if after_publication else "stream-cancel"
        raw, observed, started, _, _ = _route_context(namespace, mode=mode)
        response = await namespace["v1_responses_request"](Request(stream=True,
            input=[{"role": "user", "content": "FIRST"}, {"type": "compaction_trigger"}]), raw)
        iterator = response.body_iterator
        assert await anext(iterator) == ": keep-alive\n\n"
        await started.wait()
        if after_publication:
            assert (await anext(iterator)).startswith("event: response.created")
        await iterator.aclose()
        if after_publication:
            assert observed["discarded"] == "resp_compact_result"
            assert not raw.app.state.openai_serving_responses.response_store
            assert not raw.app.state.openai_serving_responses.msg_store
        else:
            assert observed["cancelled"]

    asyncio.run(scenario())


def test_trigger_cancelled_stream_task_waits_for_internal_parent_cleanup():
    namespace, Request = _http_routes()

    async def scenario():
        raw, observed, started, _, _ = _route_context(namespace)
        cleanup_started, release_cleanup = asyncio.Event(), asyncio.Event()

        async def compact(request):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                observed["parent_finished"] = True

        raw.app.state.qwen_exo_runtime.compact_responses = compact
        response = await namespace["v1_responses_request"](Request(stream=True,
            input=[{"role": "user", "content": "FIRST"}, {"type": "compaction_trigger"}]), raw)

        async def consume():
            async for _ in response.body_iterator:
                pass

        consumer = asyncio.create_task(consume())
        await started.wait()
        consumer.cancel()
        await cleanup_started.wait()
        assert not consumer.done()
        consumer.cancel()  # Repeated transport cancellation must not orphan cleanup.
        release_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await consumer
        assert observed["parent_finished"]

    asyncio.run(scenario())


@pytest.mark.parametrize("items", [
    [{"type": "compaction_trigger"}, {"role": "user", "content": "late"}],
    [{"type": "compaction_trigger"}, {"type": "compaction_trigger"}],
    [{"type": "compaction_trigger", "id": 4}],
    [{"type": "compaction_trigger", "id": False}],
    [{"type": "compaction_trigger", "content": "must not become history"}],
    [{"type": "unknown_item"}, {"type": "compaction_trigger"}],
])
def test_trigger_malformed_or_unknown_input_is_400_without_work(items):
    namespace, Request = _http_routes()

    async def scenario():
        for route in ("v1_responses_request", "v1_responses_compact_request"):
            raw, observed, _, _, _ = _route_context(namespace)
            result = await namespace[route](Request(input=items), raw)
            assert result.status_code == 400 and observed["calls"] == 0

    asyncio.run(scenario())


def test_trigger_published_id_and_opaque_item_share_followup_seed(tmp_path):
    namespace, Request = _http_routes()
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime, owner="owner")

    async def scenario():
        raw, observed, _, history, _ = _route_context(namespace)
        async def compact(request):
            return {"id": response_id, "object": "response.compaction", "created_at": 123,
                "output": [history[0], {"type": "compaction", "id": "cmp_test",
                    "encrypted_content": record["opaque"]}],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
        raw.app.state.qwen_exo_runtime.compact_responses = compact
        result = await namespace["v1_responses_request"](Request(input=[history[0],
            {"type": "compaction_trigger"}]), raw)
        assert observed["registration"]["response_id"] == result["id"] == response_id
        envelope = runtime._verified_response_compaction_envelope(
            [history[0], *result["output"], {"role": "user", "content": "continue"}], owner="owner")
        assert envelope["response_id"] == response_id
        stateful = runtime.initial_gdn_selection(previous_response_id=result["id"],
            response_id="next-stateful", compaction_owner="owner")
        stateless = runtime.initial_gdn_selection(previous_response_id=envelope["response_id"],
            response_id="next-stateless", compaction_owner="owner")
        assert stateful["state_identity"] == stateless["state_identity"]
        assert runtime._compaction_state_leases["next-stateful"] == response_id
        assert runtime._compaction_state_leases["next-stateless"] == response_id

    asyncio.run(scenario())


@pytest.mark.parametrize("lineage", ["compaction", "reasoning", "stateful", "descendant"])
@pytest.mark.parametrize("oversized", [False, True])
def test_real_compaction_producers_protect_verified_summary(tmp_path, lineage, oversized):
    import json

    namespace, Request = _http_routes()
    runtime = _runtime(tmp_path)
    response_id, record = _record(runtime, owner="owner")
    record["summary"] = "verified summary" if not oversized else ("verified " * 800).strip()
    runtime.config.response_compaction_max_history_tokens = 2500
    observed = {}

    class PreparedForInspection(Exception):
        pass

    class Service(ResponseCompactionService):
        def prepare_source(self, items, **kwargs):
            observed["protected"] = kwargs["protected_item_indices"]
            observed["items"] = items
            observed["prepared"] = super().prepare_source(items, **kwargs)
            raise PreparedForInspection()

        async def summarize(self, **kwargs):
            raise AssertionError("Preparation regression must never generate")

    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: list(text.encode("utf-8")),
        apply_chat_template=lambda messages, **kwargs: json.dumps(messages, ensure_ascii=False),
    )
    runtime.compaction_service = Service(None, tokenizer, runtime.telemetry,
        model_fingerprint="model", max_output_tokens=256)

    async def scenario():
        raw, _, _, _, _ = _route_context(namespace)
        serving = raw.app.state.openai_serving_responses
        raw.app.state.qwen_exo_runtime = runtime
        first = {"role": "user", "content": "first"}
        summary_item = {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": record["summary"]}]}
        old = {"role": "assistant", "content": "old evidence " * 1000}
        # Identical client text is not part of the trusted server prefix.
        client_copy = {"role": "assistant", "content": record["summary"]}
        if lineage in {"stateful", "descendant"}:
            previous = response_id if lineage == "stateful" else "resp_descendant"
            history = [first] if lineage == "stateful" else [first, summary_item]
            output = [summary_item] if lineage == "stateful" else [old]
            serving.msg_store[previous] = history
            serving.response_store[previous] = SimpleNamespace(status="completed",
                _qwen_exo_compaction_owner="owner", output=output)
            if lineage == "descendant":
                runtime._session_initial_gdn_pins[previous] = record["selection"]
            request = Request(previous_response_id=previous,
                input=([old] if lineage == "stateful" else []) + [client_copy])
        else:
            request = Request(input=[first, {"type": lineage,
                "encrypted_content": record["opaque"]}, old, client_copy])
        # Even an injected private-looking attribute is reset at the HTTP edge.
        request._qwen_exo_compaction_history_length = 999
        result = await namespace["v1_responses_compact_request"](request, raw)
        assert observed["protected"] == (1,)
        if oversized:
            assert result.status_code == 400
            assert json.loads(result.body)["error"]["code"] == "compaction_context_overflow"
            assert "prepared" not in observed
        else:
            assert result.status_code == 500  # Intentional stop after real preparation.
            prepared = observed["prepared"]
            assert observed["items"][1] in prepared.retained_items
            assert old not in prepared.retained_items
            assert record["summary"] in prepared.source_text
            if lineage in {"compaction", "reasoning"}:
                assert observed["items"][1]["content"] == record["summary"]
        assert response_id in runtime._compaction_summaries
        assert not runtime._compaction_pending

    asyncio.run(scenario())


def _continuation_runtime(tmp_path):
    """Real CPU runtime preparation; no model jobs or synthetic response text."""
    from qwen_exo_booster.config import QwenExoConfig, QwenExoFeatureFlags
    from qwen_exo_booster.hybrid_state import HybridRuntimePolicy
    from qwen_exo_booster.runtime import QwenExoRuntimeState

    config = QwenExoConfig(
        state_directory=tmp_path / "state", knowledge_directory=tmp_path / "knowledge",
        policy_data_directory=tmp_path / "policydata", cognition_directory=tmp_path / "cognition",
        max_internal_fanout=8, max_internal_tokens=16384, observer_mode="off",
        feature_flags=QwenExoFeatureFlags(hybrid_prefix=True, capsule=False, observer=False),
        model_path="model", tp_size=1, context_length=32768,
        response_compaction_mode="active", memory_enabled=False,
    )
    runtime = QwenExoRuntime(config, SimpleNamespace(tokenizer=SimpleNamespace(
        encode=lambda text, **kwargs: list(text.encode("utf-8")))),
        HybridRuntimePolicy(tp_size=1, dtype="bfloat16", page_size=64,
            mamba_strategy="extra_buffer_lazy", mamba_state_dtype="bfloat16"))
    runtime.model_identity = SimpleNamespace(fingerprint="model")
    runtime.state = QwenExoRuntimeState.READY
    return runtime


def _continuation_context(namespace, runtime, *, scope="shared", owner="qxk_aaaaaaaaaaaaaaaa"):
    raw, observed, _, _, _ = _route_context(namespace)
    raw.state = SimpleNamespace()
    raw.app.state.qwen_exo_runtime = runtime
    namespace["_authenticated_memory_key_id"] = lambda raw: None if scope == "shared" else owner
    namespace["_authenticated_memory_scope"] = lambda raw: scope
    namespace["_authenticated_compaction_owner"] = lambda raw: owner

    async def prevalidate(request):
        return None

    async def forbidden(request, raw_request):
        observed["generation"] = True
        raise AssertionError("Invalid compaction must fail before normal generation")

    serving = raw.app.state.openai_serving_responses
    serving.prevalidate_qwen_exo_request = prevalidate
    serving.create_responses = forbidden
    return raw, observed


@pytest.mark.parametrize("scope", ["shared", "private", "private_only"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure,code", [
    ("unknown", "compaction_state_expired"),
    ("expired", "compaction_state_expired"),
    ("malformed", "compaction_invalid_carrier"),
    ("foreign", "compaction_invalid_carrier"),
    ("duplicate", "compaction_invalid_carrier"),
    ("lineage", "compaction_lineage_mismatch"),
    ("missing-artifact", "compaction_state_missing"),
    ("model", "compaction_model_mismatch"),
])
def test_responses_carrier_failures_keep_structured_error_before_generation(
    tmp_path, scope, stream, failure, code
):
    import json
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    response_id, record = _record(runtime, owner="qxk_aaaaaaaaaaaaaaaa", scope=scope,
        key=None if scope == "shared" else "qxk_aaaaaaaaaaaaaaaa")
    carrier = {"type": "compaction", "encrypted_content": record["opaque"]}
    previous = None
    if failure == "unknown":
        carrier["encrypted_content"] = "qwen-exo-state-v2." + secrets.token_urlsafe(32)
    elif failure == "expired":
        record["expires_at"] = time.time() - 1
    elif failure == "malformed":
        carrier.pop("encrypted_content")
    elif failure == "foreign":
        carrier["encrypted_content"] = "other-provider-opaque-content"
    elif failure == "lineage":
        previous = "resp_other"
    elif failure == "missing-artifact":
        record["artifacts"][0][0].unlink()
    elif failure == "model":
        runtime.model_identity.fingerprint = "other-model"
    items = [carrier, {"role": "user", "content": "continue"}]
    if failure == "duplicate":
        items.insert(0, dict(carrier))

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime, scope=scope)
        result = await namespace["v1_responses_request"](Request(
            input=items, stream=stream, previous_response_id=previous), raw)
        assert result.status_code == 400
        error = json.loads(result.body)["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == code and error["param"] == "input"
        assert "Unsupported Responses API" not in error["message"]
        assert record["opaque"] not in result.body.decode()
        assert "generation" not in observed
        assert not runtime._compaction_state_leases

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", ["shared", "private", "private_only"])
def test_responses_rejects_other_compaction_owner_before_generation(tmp_path, scope):
    import json
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    _, record = _record(runtime, owner="qxk_bbbbbbbbbbbbbbbb", scope=scope,
        key=None if scope == "shared" else "qxk_bbbbbbbbbbbbbbbb")

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime, scope=scope)
        result = await namespace["v1_responses_request"](Request(input=[
            {"type": "compaction", "encrypted_content": record["opaque"]}]), raw)
        assert result.status_code == 403
        assert json.loads(result.body)["error"]["code"] == "memory_scope_forbidden"
        assert "generation" not in observed

    asyncio.run(scenario())


@pytest.mark.parametrize("carrier_type", ["compaction", "reasoning"])
@pytest.mark.parametrize("scope", ["shared", "private_only"])
def test_responses_valid_carrier_reaches_dispatch_with_native_binding(tmp_path, carrier_type, scope):
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    response_id, record = _record(runtime, owner="qxk_aaaaaaaaaaaaaaaa", scope=scope,
        key=None if scope == "shared" else "qxk_aaaaaaaaaaaaaaaa")
    carrier = {"type": carrier_type, "encrypted_content": record["opaque"]}
    user = {"role": "user", "content": "continue"}
    original = Request(input=[carrier, user])

    class DispatchReached(Exception):
        pass

    async def scenario():
        raw, _ = _continuation_context(namespace, runtime, scope=scope)

        async def dispatch(request, raw_request):
            assert request.input == [
                {"type": "message", "role": "assistant", "content": record["summary"]}, user]
            assert runtime._parent_response_ids[request.request_id] == response_id
            assert runtime._compaction_state_leases[request.request_id] == response_id
            assert runtime.initial_gdn_selection(response_id=request.request_id,
                memory_key_id=None if scope == "shared" else "qxk_aaaaaaaaaaaaaaaa", memory_scope=scope,
                compaction_owner="qxk_aaaaaaaaaaaaaaaa")["state_identity"] == record["selection"]["state_identity"]
            raise DispatchReached()

        raw.app.state.openai_serving_responses.create_responses = dispatch
        with pytest.raises(DispatchReached):
            await namespace["v1_responses_request"](original, raw)
        assert original.input == [carrier, user]  # model_copy must not mutate the wire request.

    asyncio.run(scenario())


@pytest.mark.parametrize("scope", ["shared", "private_only"])
@pytest.mark.parametrize("after_binding", [False, True])
@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("typed_failure", [False, True])
def test_responses_failure_after_carrier_normalization_cannot_fallback(
    tmp_path, scope, after_binding, cleanup_fails, typed_failure
):
    import json
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    response_id, record = _record(runtime, owner="qxk_aaaaaaaaaaaaaaaa", scope=scope,
        key=None if scope == "shared" else "qxk_aaaaaaaaaaaaaaaa")
    observed_inputs = []

    def fail_after_normalization(request):
        observed_inputs.append(request.input)
        assert runtime.owns_request(request.request_id)
        if after_binding:
            assert runtime._compaction_state_leases[request.request_id] == response_id
        if typed_failure:
            raise ResponseCompactionError("compaction_state_expired", "State expired during preparation")
        raise RuntimeError("private preparation details must not reach wire")

    if after_binding:
        runtime._attach_policy_data = fail_after_normalization
    else:
        runtime._canonical_response_identity = fail_after_normalization
    if cleanup_fails:
        async def failed_cleanup(request_id):
            raise RuntimeError("private cleanup details must not reach wire")
        runtime.internal_jobs.cancel_parent = failed_cleanup

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime, scope=scope)
        result = await namespace["v1_responses_request"](Request(input=[
            {"type": "compaction", "encrypted_content": record["opaque"]}]), raw)
        assert observed_inputs == [[
            {"type": "message", "role": "assistant", "content": record["summary"]}]]
        assert result.status_code == (400 if typed_failure else 500)
        error = json.loads(result.body)["error"]
        assert error["code"] == ("compaction_state_expired" if typed_failure else "compaction_failed")
        assert error["type"] == ("invalid_request_error" if typed_failure else "server_error")
        assert "private preparation details" not in result.body.decode()
        assert "private cleanup details" not in result.body.decode()
        assert "generation" not in observed
        assert not runtime.owns_request("request")
        assert "request" not in runtime._compaction_state_leases
        assert "request" not in runtime._session_initial_gdn_pins
        assert "request" not in runtime._pending_background_requests

    asyncio.run(scenario())


@pytest.mark.parametrize("route", ["v1_responses_compact_request", "v1_responses_request"])
@pytest.mark.parametrize("stream", [False, True])
def test_v1_v2_unknown_native_carrier_keeps_error_without_summary_generation(tmp_path, route, stream):
    import json
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)

    class NoModelWork:
        def prepare_source(self, *args, **kwargs):
            raise AssertionError("Unknown carrier must not reach compaction generation")

    runtime.compaction_service = NoModelWork()
    items = [{"type": "compaction", "encrypted_content":
        "qwen-exo-state-v2." + secrets.token_urlsafe(32)}]
    if route == "v1_responses_request":
        items.append({"type": "compaction_trigger"})

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime)
        result = await namespace[route](Request(input=items, stream=stream), raw)
        if route == "v1_responses_request" and stream:
            chunks = [chunk async for chunk in result.body_iterator]
            events = [json.loads(chunk.split("data: ", 1)[1]) for chunk in chunks if chunk.startswith("event:")]
            assert len(events) == 1 and events[0]["type"] == "error"
            assert events[0]["code"] == "compaction_state_expired"
        else:
            assert result.status_code == 400
            assert json.loads(result.body)["error"]["code"] == "compaction_state_expired"
        assert "generation" not in observed
        assert not runtime._compaction_pending

    asyncio.run(scenario())


@pytest.mark.parametrize("conflict,status", [("duplicate", 409), ("capacity", 429)])
def test_carrier_preparation_conflicts_preserve_existing_request_ownership(tmp_path, conflict, status):
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    response_id, record = _record(runtime, owner="qxk_aaaaaaaaaaaaaaaa")
    if conflict == "duplicate":
        runtime._request_questions["request"] = "existing request"
        runtime._compaction_state_leases["request"] = response_id
    else:
        runtime._request_questions.update({f"active-{index}": "existing request"
            for index in range(runtime.config.max_running_requests)})
    questions = dict(runtime._request_questions)
    leases = dict(runtime._compaction_state_leases)

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime)
        result = await namespace["v1_responses_request"](Request(input=[
            {"type": "compaction", "encrypted_content": record["opaque"]}]), raw)
        assert result.status_code == status
        if conflict == "capacity":
            assert result.headers["Retry-After"] == "1"
        assert runtime._request_questions == questions
        assert runtime._compaction_state_leases == leases
        assert "generation" not in observed

    asyncio.run(scenario())


@pytest.mark.parametrize("carrier", [
    {"type": "compaction"},
    {"type": "compaction", "encrypted_content": "qwen-exo-state-v2." + "A" * 43},
])
def test_invalid_carrier_cannot_cancel_an_existing_same_id_request(tmp_path, carrier):
    namespace, Request = _http_routes()
    runtime = _continuation_runtime(tmp_path)
    response_id, record = _record(runtime, owner="qxk_aaaaaaaaaaaaaaaa")
    runtime._request_questions["request"] = "existing request"
    runtime._compaction_state_leases["request"] = response_id
    runtime._session_initial_gdn_pins["request"] = record["selection"]

    async def scenario():
        raw, observed = _continuation_context(namespace, runtime)
        result = await namespace["v1_responses_request"](Request(input=[carrier]), raw)
        assert result.status_code == 400
        assert runtime._request_questions["request"] == "existing request"
        assert runtime._compaction_state_leases["request"] == response_id
        assert runtime._session_initial_gdn_pins["request"] == record["selection"]
        assert "generation" not in observed

    asyncio.run(scenario())
