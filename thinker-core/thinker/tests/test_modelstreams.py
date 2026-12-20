"""Offline provider streams and host-owned conversations through real transport."""

import asyncio
import json
from contextlib import aclosing
from copy import deepcopy

import httpx
import pytest
from thinker.observability.trace import TraceRecorder
from thinker.tests.test_modelcalls import packet, route

from thinker import model_call, model_stream
from thinker.thinkerql import parse_response


def sse(data, event=None, newline="\n"):
    payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    return (
        ("event: " + event + newline if event else "")
        + "data: "
        + payload
        + newline * 2
    ).encode()


def frames(protocol, text="Hello 🌿", *, reason=None, usage=True):
    pieces = [text[:3], text[3:]]
    if protocol == "chat":
        events = [
            sse(
                {
                    "model": "fixture-live-id",
                    "choices": [
                        {"index": 0, "delta": {"content": p}, "finish_reason": None}
                    ],
                }
            )
            for p in pieces
        ]
        events += [
            sse(
                {
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": reason or "stop"}
                    ]
                }
            )
        ]
        if usage:
            events += [
                sse(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 11,
                            "completion_tokens": 7,
                            "total_tokens": 18,
                        },
                    }
                )
            ]
        return events + [sse("[DONE]")]
    if protocol == "anthropic":
        events = [
            sse(
                {
                    "type": "message_start",
                    "message": {
                        "model": "fixture-live-id",
                        "content": [],
                        **(
                            {"usage": {"input_tokens": 11, "output_tokens": 1}}
                            if usage
                            else {}
                        ),
                    },
                }
            ),
            sse(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            ),
        ]
        events += [
            sse(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": p},
                }
            )
            for p in pieces
        ]
        return events + [
            sse({"type": "content_block_stop", "index": 0}),
            sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": reason or "end_turn"},
                    **({"usage": {"output_tokens": 7}} if usage else {}),
                }
            ),
            sse({"type": "message_stop"}),
        ]
    events = [
        sse(
            {
                "modelVersion": "fixture-live-id",
                "candidates": [{"index": 0, "content": {"parts": [{"text": p}]}}],
            }
        )
        for p in pieces
    ]
    events += [sse({"candidates": [{"index": 0, "finishReason": reason or "STOP"}]})]
    if usage:
        events += [
            sse(
                {
                    "usageMetadata": {
                        "promptTokenCount": 11,
                        "candidatesTokenCount": 7,
                        "totalTokenCount": 18,
                    }
                }
            )
        ]
    return events


class Body(httpx.AsyncByteStream):
    def __init__(self, chunks, *, error=None, pause=None):
        self.chunks, self.error, self.pause = chunks, error, pause
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            await asyncio.sleep(0)
            yield chunk
        if self.pause is not None:
            await self.pause.wait()
        if self.error:
            raise self.error

    async def aclose(self):
        self.closed = True


def run(
    protocol="chat",
    *,
    chunks=None,
    status=200,
    headers=None,
    body=None,
    request=None,
    **kwargs,
):
    body = body or Body(frames(protocol) if chunks is None else chunks)
    calls = []

    async def execute():
        def send(req):
            calls.append(req)
            return httpx.Response(
                status,
                headers=headers or {"content-type": "text/event-stream"},
                stream=body,
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            events = [
                e
                async for e in model_stream(
                    request or packet(),
                    route=route(protocol),
                    credentials=lambda _: "fixture-key",
                    client=client,
                    metrics=False,
                    **kwargs,
                )
            ]
            assert not client.is_closed
            return events

    events = asyncio.run(execute())
    terminals = [e for e in events if e["type"] == "result"]
    assert len(terminals) == 1 and events[-1] == terminals[0]
    result = parse_response(terminals[0]["result"])
    assert body.closed
    return events, result, calls


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "gemini"])
@pytest.mark.parametrize("bytewise", [False, True])
def test_real_transport_reconstructs_text_and_keeps_usage_after_text(
    protocol, bytewise
):
    wire = b"".join(frames(protocol))
    chunks = [bytes([b]) for b in wire] if bytewise else [wire]
    events, result, calls = run(protocol, chunks=chunks)
    assert result["status"] == "completed"
    assert result["content"] == "Hello 🌿"
    assert (
        "".join(e["text"] for e in events if e["type"] == "text_delta")
        == result["content"]
    )
    assert result["usage"]["input_tokens"] == 11
    assert result["usage"]["output_tokens"] == 7
    assert result["resolved_route"]["model"] == "fixture-live-id"
    assert len(result["invocations"]) == len(calls) == 1
    request = json.loads(calls[0].content)
    if protocol == "gemini":
        assert str(calls[0].url).endswith(":streamGenerateContent?alt=sse")
        assert "stream" not in request
        assert calls[0].headers["x-goog-api-key"] == "fixture-key"
    else:
        assert request["stream"] is True
    if protocol == "chat":
        assert request["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("newline", ["\n", "\r", "\r\n"])
def test_sse_comments_bom_multiline_data_and_split_line_endings(newline):
    wire = (
        "\ufeff: keepalive"
        + newline * 2
        + "event: message"
        + newline
        + 'data: {"choices":'
        + newline
        + 'data: [{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}'
        + newline * 2
    ).encode() + sse("[DONE]", newline=newline)
    _, result, _ = run(chunks=[bytes([b]) for b in wire])
    assert result["content"] == "ok" and result["status"] == "completed"
    assert result["usage"] is None


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "gemini"])
def test_absent_usage_stays_unknown(protocol):
    _, result, _ = run(protocol, chunks=frames(protocol, usage=False))
    assert result["usage"] is None and result["cost_usd"] is None


@pytest.mark.parametrize(
    "protocol,reason",
    [("chat", "length"), ("anthropic", "max_tokens"), ("gemini", "MAX_TOKENS")],
)
def test_truncated_output_is_incomplete_even_with_terminal_event(protocol, reason):
    _, result, _ = run(protocol, chunks=frames(protocol, reason=reason))
    assert result["status"] == "incomplete"


@pytest.mark.parametrize(
    "protocol,reason",
    [("chat", "content_filter"), ("anthropic", "refusal"), ("gemini", "SAFETY")],
)
def test_refusals_are_not_success(protocol, reason):
    _, result, _ = run(protocol, chunks=frames(protocol, reason=reason))
    assert result["status"] == "refused"


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "gemini"])
def test_missing_terminal_is_never_success(protocol):
    chunks = frames(protocol)
    chunks = chunks[:-2] if protocol == "gemini" else chunks[:-1]
    _, result, _ = run(protocol, chunks=chunks)
    assert result["status"] == "incomplete"
    assert result["error"]["code"] == "PROTOCOL_ERROR"


@pytest.mark.parametrize(
    "chunks",
    [
        [],
        [b"data: not-json\n\n"],
        [b"data: {}\n\n"],
        [b"data: \xff\n\n"],
        [b'data: {"choices":[]}'],
        [sse("[DONE]")],
    ],
)
def test_empty_and_malformed_streams(chunks):
    _, result, _ = run(chunks=chunks)
    assert result["status"] != "completed"
    assert result["error"]["code"] == "PROTOCOL_ERROR"


def test_chat_tool_fragments_remain_verbatim_without_execution_or_json_repair():
    chunks = [
        sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "tc1",
                                    "function": {
                                        "name": "read",
                                        "arguments": '{"path":',
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            }
        ),
        sse(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"file",}'}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ),
        sse("[DONE]"),
    ]
    _, result, _ = run(chunks=chunks)
    assert result["status"] == "completed"
    assert result["tool_calls"][0]["arguments"] == '{"path":"file",}'
    assert result["tool_calls"][0]["name"] == "read"


def test_anthropic_tool_json_and_thinking_are_preserved_without_text_leak():
    data = [
        {"type": "message_start", "message": {"content": []}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "private-thought"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "signature_delta", "signature": "opaque"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "t1",
                "name": "read",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"x":7,}'},
        },
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]
    events, result, _ = run("anthropic", chunks=[sse(d) for d in data])
    assert result["status"] == "completed"
    assert not [e for e in events if e["type"] == "text_delta"]
    assert result["tool_calls"][0]["arguments"] == '{"x":7,}'
    assert result["provider_data"]["response"]["content"][0]["signature"] == "opaque"


def test_gemini_thoughts_and_tool_proposals_are_not_visible_text():
    chunks = [
        sse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "private",
                                    "thought": True,
                                    "thoughtSignature": "opaque",
                                },
                                {
                                    "functionCall": {
                                        "id": "t1",
                                        "name": "read",
                                        "args": {"x": 7},
                                    }
                                },
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        )
    ]
    events, result, _ = run("gemini", chunks=chunks)
    assert result["status"] == "completed" and result["tool_calls"][0]["arguments"] == {
        "x": 7
    }
    assert not [e for e in events if e["type"] == "text_delta"]


@pytest.mark.parametrize("status", [401, 429, 503])
def test_http_errors_produce_one_error_result_and_no_text(status):
    events, result, _ = run(
        status=status,
        chunks=[b'{"error":{"message":"failure"}}'],
        headers={"content-type": "application/json", "retry-after": "3"},
    )
    assert result["status"] == "failed" and result["error"]["http_status"] == status
    assert not [e for e in events if e["type"] == "text_delta"]


def test_midstream_provider_error_preserves_partial_output():
    chunks = frames("chat")[:1] + [
        sse(
            {"error": {"type": "overloaded_error", "message": "overloaded"}},
            event="error",
        )
    ]
    _, result, _ = run(chunks=chunks)
    assert result["status"] == "incomplete" and result["error"]
    assert result["content"] == "Hel"


def test_disconnect_and_size_limit_close_response_without_success():
    _, result, _ = run(
        body=Body(frames("chat")[:1], error=httpx.ReadError("disconnected"))
    )
    assert result["status"] == "incomplete" and result["content"] == "Hel"
    _, result, _ = run(max_response_bytes=10)
    assert result["status"] != "completed"


def test_request_is_not_mutated_and_unsupported_protocol_never_calls_provider():
    request = packet(provider_options={"stream": True})
    before = deepcopy(request)
    run(request=request)
    assert request == before

    async def execute():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("network called"))
        ) as client:
            events = [
                e
                async for e in model_stream(
                    packet(provider_options={"n": 2}),
                    # Responses now streams; a route whose request cannot stream (here: two candidates) still
                    # never reaches the provider
                    route=route("chat"),
                    client=client,
                    credentials=lambda _: "key",
                    metrics=False,
                )
            ]
        assert events == [{"type": "result", "result": events[0]["result"]}]
        assert events[0]["result"]["error"]["code"] == "UNSUPPORTED_REQUEST"
        assert events[0]["result"]["invocations"] == []

    asyncio.run(execute())


def test_old_model_call_still_rejects_streaming():
    async def execute():
        result = await model_call(
            packet(provider_options={"stream": True}),
            route=route(),
            credentials=lambda _: "key",
            metrics=False,
        )
        assert result["error"]["code"] == "UNSUPPORTED_REQUEST"

    asyncio.run(execute())


@pytest.mark.parametrize("cancel", [False, True])
def test_abandonment_and_task_cancellation_close_transport_and_record_cancelled(
    tmp_path, cancel
):
    async def execute():
        pause = asyncio.Event()
        body = Body(frames("chat")[:1], pause=pause)
        recorder = TraceRecorder.local(tmp_path)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=body
                )
            )
        ) as client:
            seen = asyncio.Event()
            events = []

            async def consume():
                async with aclosing(
                    model_stream(
                        packet(),
                        route=route(),
                        client=client,
                        credentials=lambda _: "key",
                        recorder=recorder,
                        metrics=False,
                    )
                ) as stream:
                    async for event in stream:
                        events.append(event)
                        if event["type"] == "text_delta":
                            seen.set()
                            if not cancel:
                                break

            task = asyncio.create_task(consume())
            await asyncio.wait_for(seen.wait(), 2)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
            assert body.closed and not client.is_closed
            assert not [e for e in events if e["type"] == "result"]
        records = [json.loads(p.read_text()) for p in tmp_path.rglob("*.json")]
        assert len(records) == 1 and records[0]["status"] == "cancelled"

    asyncio.run(execute())


def test_total_timeout_is_incomplete_and_closes_response():
    async def execute():
        body = Body(frames("chat")[:1], pause=asyncio.Event())
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=body
                )
            )
        ) as client:
            events = [
                e
                async for e in model_stream(
                    packet(timeout_ms=30),
                    route=route(),
                    client=client,
                    credentials=lambda _: "key",
                    metrics=False,
                )
            ]
        result = events[-1]["result"]
        assert result["status"] == "incomplete" and body.closed
        assert result["error"]["code"] == "TIMEOUT"

    asyncio.run(execute())


@pytest.mark.parametrize("protocol", ["chat", "anthropic", "gemini"])
def test_two_turn_conversation_preserves_explicit_transcript_and_no_hidden_state(
    protocol,
):
    async def execute():
        requests = []

        def send(req):
            requests.append(json.loads(req.content))
            text = "Your name is Anjan." if len(requests) == 2 else "Hello Anjan."
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Body(frames(protocol, text)),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            messages = [
                {
                    "role": "user",
                    "parts": [{"type": "text", "text": "My name is Anjan."}],
                }
            ]
            for turn, question in enumerate((None, "What is my name?")):
                if question:
                    messages.append(
                        {"role": "user", "parts": [{"type": "text", "text": question}]}
                    )
                events = [
                    e
                    async for e in model_stream(
                        packet(request_id=f"turn-{turn}", messages=messages),
                        route=route(protocol),
                        client=client,
                        credentials=lambda _: "key",
                        metrics=False,
                    )
                ]
                result = events[-1]["result"]
                assert result["status"] == "completed"
                messages.append(
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "text": result["content"]}],
                    }
                )
            assert result["content"] == "Your name is Anjan."
            second = json.dumps(requests[1])
            assert (
                "My name is Anjan." in second
                and "Hello Anjan." in second
                and "What is my name?" in second
            )
            assert len(requests) == 2

    asyncio.run(execute())


@pytest.mark.parametrize(
    "protocol,data",
    [
        ("chat", {"choices": [None]}),
        ("chat", {"choices": [{"delta": {"content": 7}}]}),
        ("chat", {"choices": [{"delta": {"tool_calls": "invalid"}}]}),
        ("gemini", {"candidates": [None]}),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": 7}]}}]}),
        ("gemini", {"candidates": [{"content": {"parts": [{"functionCall": "bad"}]}}]}),
        ("gemini", {"candidates": [{"content": "bad"}]}),
        ("gemini", {"candidates": [{"finishReason": []}]}),
        ("gemini", {"promptFeedback": "bad"}),
        ("anthropic", {"type": "message_delta", "delta": {"stop_reason": []}}),
        (
            "anthropic",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": 7},
            },
        ),
    ],
)
def test_malformed_native_shapes_always_return_a_valid_failure_packet(protocol, data):
    chunks = []
    if protocol == "anthropic":
        chunks.append(sse({"type": "message_start", "message": {"content": []}}))
    chunks.append(sse(data))
    _, result, _ = run(protocol, chunks=chunks)
    assert result["status"] != "completed" and result["error"]


def test_debug_trace_redacts_credentials_and_summary_omits_content(tmp_path):
    recorder = TraceRecorder.local(tmp_path / "debug")
    _, result, _ = run(
        chunks=frames("chat", text="Answer fixture-key"), recorder=recorder, debug=True
    )
    snapshot = json.loads(next((tmp_path / "debug").rglob("*.json")).read_text())
    assert result["status"] == "completed" and result["content"] == "Answer fixture-key"
    assert "fixture-key" not in json.dumps(snapshot)
    assert snapshot["native_request"]["body"]["stream"] is True
    run(recorder=TraceRecorder.local(tmp_path / "summary"))
    summary = json.loads(next((tmp_path / "summary").rglob("*.json")).read_text())
    assert (
        not {"request", "response", "native_request", "native_response"}
        & summary.keys()
    )


def test_missing_credentials_and_invalid_request_do_not_make_a_network_call():
    async def execute():
        for request, creds in [
            (packet(), lambda _: None),
            ({"invalid": True}, lambda _: "key"),
        ]:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(lambda _: pytest.fail("network called"))
            ) as client:
                events = [
                    e
                    async for e in model_stream(
                        request,
                        route=route(),
                        client=client,
                        credentials=creds,
                        metrics=False,
                    )
                ]
            result = events[-1]["result"]
            assert len(events) == 1 and result["status"] == "failed"
            assert result["invocations"] == []

    asyncio.run(execute())


def test_concurrent_calls_share_client_without_blocking_or_cancellation_leak():
    async def execute():
        pause, seen = asyncio.Event(), asyncio.Event()
        slow = Body(frames("chat")[:1], pause=pause)
        fast = Body(frames("chat", text="other conversation"))

        def send(request):
            is_slow = "slow" in request.content.decode()
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=slow if is_slow else fast,
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:

            async def consume(request, started=False):
                out = []
                async with aclosing(
                    model_stream(
                        request,
                        route=route(),
                        client=client,
                        credentials=lambda _: "key",
                        metrics=False,
                    )
                ) as stream:
                    async for event in stream:
                        out.append(event)
                        if started and event["type"] == "text_delta":
                            seen.set()
                return out

            task = asyncio.create_task(
                consume(
                    packet(
                        request_id="slow",
                        messages=[
                            {
                                "role": "user",
                                "parts": [{"type": "text", "text": "slow"}],
                            }
                        ],
                    ),
                    True,
                )
            )
            await asyncio.wait_for(seen.wait(), 2)
            other = await asyncio.wait_for(consume(packet(request_id="fast")), 2)
            assert other[-1]["result"]["content"] == "other conversation"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert slow.closed and fast.closed and not client.is_closed

    asyncio.run(execute())


def test_cancellation_during_observation_cannot_become_a_success_result(monkeypatch):
    from thinker import modelstreams

    async def execute():
        observing = asyncio.Event()

        async def observer(*args, **kwargs):
            observing.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return {"status": "interrupted"}

        monkeypatch.setattr(modelstreams, "observe_call", observer)
        body = Body(frames("chat"))
        events = []
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=body
                )
            )
        ) as client:

            async def consume():
                async for event in model_stream(
                    packet(),
                    route=route(),
                    client=client,
                    credentials=lambda _: "key",
                    metrics=False,
                ):
                    events.append(event)

            task = asyncio.create_task(consume())
            await asyncio.wait_for(observing.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert body.closed and not [e for e in events if e["type"] == "result"]

    asyncio.run(execute())
