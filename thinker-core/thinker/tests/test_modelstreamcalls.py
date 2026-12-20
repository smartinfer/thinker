"""model_call_streamed: one ordinary result received over a stream, with progress, stall detection and fallback.
Offline provider streams through real transport (httpx MockTransport); no network."""

import asyncio

import httpx
import pytest
from thinker.tests.test_modelcalls import packet, route
from thinker.tests.test_modelstreams import Body, frames

from thinker import model_call_streamed
from thinker.thinkerql import parse_response


def call(protocol="anthropic", *, body=None, status=200, headers=None, on_progress=None, stall=5.0, send=None,
         caps=None):
    body = body or Body(frames(protocol))
    calls = []

    async def execute():
        def default_send(req):
            calls.append(req)
            return httpx.Response(status, headers=headers or {"content-type": "text/event-stream"}, stream=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(send or default_send)) as client:
            r = route(protocol, caps=["tools", "json_schema", "streaming"]) if caps is None else route(protocol, caps=caps)
            return await model_call_streamed(packet(), route=r, credentials=lambda _: "fixture-key",
                                             client=client, metrics=False, on_progress=on_progress,
                                             stall_timeout_s=stall)

    return asyncio.run(execute()), calls


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "gemini"])
def test_streamed_result_matches_an_ordinary_result_and_reports_progress(protocol):
    seen = []
    result, calls = call(protocol, on_progress=seen.append)
    assert parse_response(result) == result
    assert result["status"] == "completed" and result["content"] == "Hello 🌿"
    assert result["usage"]["input_tokens"] == 11 and len(calls) == 1
    meta = result["metadata"]
    assert meta["transport"] == "stream" and meta["progress"]["text_chars"] == len("Hello 🌿")
    assert seen and seen[-1]["events"] == meta["progress"]["events"] and seen[0]["first_event_s"] is not None
    assert [p["events"] for p in seen] == list(range(1, len(seen) + 1))


def test_a_silent_stream_ends_as_a_retryable_stall():
    pause = asyncio.Event()  # never set: the provider goes quiet after its first frames
    body = Body(frames("anthropic")[:2], pause=pause)
    result, _ = call("anthropic", body=body, stall=0.2)
    assert parse_response(result) == result
    assert result["error"]["code"] == "STALLED" and result["error"]["retryable"] is True
    assert result["status"] in ("failed", "incomplete") and result["metadata"]["progress"]["seconds"] >= 0.2
    assert body.closed


def test_a_route_that_cannot_stream_is_called_once_the_ordinary_way(monkeypatch):
    import thinker.modelstreams as ms
    from thinker.thinkerql.wire import UnsupportedRequest

    def refuse(packet, route):
        raise UnsupportedRequest("this route cannot stream")

    monkeypatch.setattr(ms, "prepare_stream", refuse)
    calls = []

    def send(req):
        calls.append(req)
        return httpx.Response(200, json={
            "id": "resp_1", "object": "response", "model": "fixture-model", "status": "completed",
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "Hello"}]}],
            "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}})

    result, _ = call("responses", send=send)
    assert len(calls) == 1 and result["metadata"]["transport"] == "non_streaming_fallback"
    assert result["status"] == "completed" and result["content"] == "Hello"


def test_http_errors_are_one_ordinary_error_result():
    result, calls = call("anthropic", status=529, headers={"content-type": "application/json"},
                         body=Body([b'{"type":"error","error":{"type":"overloaded_error","message":"busy"}}']))
    assert len(calls) == 1 and result["status"] == "failed" and result["error"]["code"] != "STALLED"


def test_stall_timeout_must_be_positive():
    with pytest.raises(ValueError):
        asyncio.run(model_call_streamed(packet(), route=route("chat"), stall_timeout_s=0))


def responses_frames(text="Hello 🌿", *, terminal="response.completed", status="completed"):
    import json as _json

    def ev(data):
        return f"event: {data['type']}\ndata: {_json.dumps(data)}\n\n".encode()

    final = {"id": "resp_1", "object": "response", "model": "fixture-model", "status": status,
             "output": [{"type": "message", "role": "assistant",
                         "content": [{"type": "output_text", "text": text}]}],
             "usage": {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}}
    if status == "incomplete":
        final["incomplete_details"] = {"reason": "max_output_tokens"}
    return [ev({"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "output": []}}),
            *[ev({"type": "response.output_text.delta", "delta": t}) for t in (text[:3], text[3:])],
            ev({"type": terminal, "response": final})]


def test_openai_responses_stream_completes_with_usage_and_progress():
    seen = []
    result, calls = call("responses", body=Body(responses_frames()), on_progress=seen.append)
    assert parse_response(result) == result
    assert len(calls) == 1 and result["status"] == "completed" and result["content"] == "Hello 🌿"
    assert result["usage"]["input_tokens"] == 11 and result["metadata"]["transport"] == "stream"
    assert result["metadata"]["progress"]["text_chars"] == len("Hello 🌿")
    assert seen[-1]["events"] == result["metadata"]["progress"]["events"] == 6  # 4 provider events + 2 deltas
    import json as _json
    assert _json.loads(calls[0].content)["stream"] is True


def test_openai_responses_truncation_is_incomplete_and_failure_is_an_error():
    result, _ = call("responses", body=Body(responses_frames(terminal="response.incomplete", status="incomplete")))
    assert result["status"] == "incomplete"
    failed, _ = call("responses", body=Body(responses_frames(terminal="response.failed", status="failed")))
    assert failed["status"] in ("failed", "incomplete") and failed["error"]


def test_a_route_not_registered_for_streaming_gets_one_ordinary_call():
    calls = []

    def send(req):
        calls.append(req)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "model": "fixture-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}})

    result, _ = call("chat", send=send, caps=["tools"])
    import json as _json
    assert len(calls) == 1 and _json.loads(calls[0].content).get("stream") in (None, False)
    assert result["status"] == "completed" and result["content"] == "Hi"
    assert result["metadata"]["transport"] == "non_streaming"


def test_the_catalog_registers_streaming_for_claude_openai_and_gemini_chat_routes():
    from pathlib import Path

    from thinker.registry.loader import load_catalog
    catalog, _ = load_catalog(str(Path(__file__).resolve().parents[3] / "spec" / "registry.yaml"))
    chat = [c for c in catalog.calls if c.kind == "chat"]
    for c in chat:
        if c.provider in ("anthropic", "openai", "gemini") and c.payload_style in (
                "messages_v1", "chat_completions_v1", "responses_v1", "generateContent_v1beta"):
            assert "streaming" in c.caps, c.call_id
    assert {c.provider for c in chat if "streaming" in c.caps} == {"anthropic", "openai", "gemini"}
