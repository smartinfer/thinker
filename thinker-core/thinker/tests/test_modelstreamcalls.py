"""model_call_streamed: one ordinary result received over a stream, with progress, stall detection and fallback.
Offline provider streams through real transport (httpx MockTransport); no network."""

import asyncio

import httpx
import pytest
from thinker.tests.test_modelcalls import packet, route
from thinker.tests.test_modelstreams import Body, frames

from thinker import model_call_streamed
from thinker.thinkerql import parse_response


def call(protocol="anthropic", *, body=None, status=200, headers=None, on_progress=None, stall=5.0, send=None):
    body = body or Body(frames(protocol))
    calls = []

    async def execute():
        def default_send(req):
            calls.append(req)
            return httpx.Response(status, headers=headers or {"content-type": "text/event-stream"}, stream=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(send or default_send)) as client:
            return await model_call_streamed(packet(), route=route(protocol), credentials=lambda _: "fixture-key",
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


def test_a_route_that_cannot_stream_is_called_once_the_ordinary_way():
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
