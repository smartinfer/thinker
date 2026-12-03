# Thinker model streaming

Introduced in thinker-core 0.3.1. This is an additive Python API; the existing
`model_call()` and ThinkerQL 0.4 request/response envelopes remain unchanged.
Go streaming and the OpenAI Responses streaming protocol are not implemented.

## Contract

`thinker.model_stream(packet, *, route, credentials=..., client=None,
recorder=None, debug=False, metrics=True, max_response_bytes=16777216)` returns
an async iterator of JSON-compatible dictionaries. Routing is explicit through
a `RegistryCall`; the function does not select, qualify, retry, or fail over
models, execute tools, manage history, or validate generated output.

Supported route protocols:

| Payload style | Streaming endpoint | Completion condition |
| --- | --- | --- |
| `chat_completions_v1` | Chat Completions with `stream: true` | A choice finish reason followed by `[DONE]` |
| `messages_v1` | Anthropic Messages with `stream: true` | Closed content blocks, a stop reason, and `message_stop` |
| `generateContent_v1beta` | Gemini `streamGenerateContent?alt=sse` | A finish reason or prompt block reason and clean transport EOF |

Existing `model_turn_v1` Anthropic/Gemini routes resolve through the same native
protocol mapping. OpenAI Responses routes fail with `UNSUPPORTED_REQUEST` before
network access. Exactly one output candidate is supported.

The event forms are:

```json
{"type":"provider_event","event":"message","data":{"provider":"native event"}}
{"type":"text_delta","text":"visible text fragment"}
{"type":"result","result":{"version":"0.4","request_id":"r1","status":"completed","content":"visible text fragment"}}
```

`provider_event` preserves native fields, including opaque state and tool-call
fragments. It is for host inspection, not direct display. Only `text_delta`
represents visible text; reasoning/thinking and signatures are not text deltas.
Text deltas are provisional. Hosts must inspect the terminal status before
accepting or committing a generated result.

Normal iteration ends with exactly one `result` event. The result passes the
existing ThinkerQL response-envelope validator and includes accumulated content,
tool proposals, provider finish reason, usage, route, invocation, and observation
receipt. Tool arguments remain verbatim: invalid model JSON is not repaired.
Missing usage remains unknown; existing provider-specific usage normalization
applies when a usage block is reported. Chat Completions requests final usage by
default; callers may set native `stream_options` explicitly.

Request, HTTP, stream, and transport errors become terminal failure/incomplete
packets. Truncation and refusal are not successful completion. An interrupted
stream retains partial output and exact received bytes in error diagnostics,
bounded by `max_response_bytes` (decoded HTTP response bytes).

## Ownership and cancellation

The total request timeout covers credential resolution, transport, and time
spent consuming yielded events. Native events and output are retained, so this
API is intended for bounded model responses rather than unbounded feeds.

Task cancellation propagates `asyncio.CancelledError` and closes the response.
It never yields a successful terminal result. Explicit early close records a
cancelled invocation. A client supplied by the caller remains open; a client
created internally is closed. Use `contextlib.aclosing` when breaking iteration:

```python
from contextlib import aclosing
from thinker import model_stream

packet = {
    "version": "0.4",
    "request_id": "example-1",
    "intent": "chat",
    "messages": [{"role": "user", "parts": [{"type": "text", "text": "Hello"}]}],
    "instructions": {"max_output_tokens": 256},
}

async def answer(route):
    async with aclosing(model_stream(packet, route=route)) as events:
        async for event in events:
            if event["type"] == "text_delta":
                print(event["text"], end="", flush=True)
            elif event["type"] == "result":
                return event["result"]
```

The caller owns transcript persistence and supplies prior turns on later calls.
No provider SDK or conversation-framework dependency was added. Transport uses
the existing async `httpx` dependency, credential resolver, error classifier,
and redacted observation recorder. Normal observations omit prompt/response
content. Debug recording remains opt-in.

## Verification

Offline tests live in `thinker-core/thinker/tests/test_modelstreams.py`. They
cover network fragmentation, UTF-8, SSE framing, late usage, raw tool arguments,
opaque thought state, errors, truncation, cancellation, concurrency, redaction,
and two-turn conversations for each supported protocol.

Run an explicit live conversation smoke check with configured credentials:

```sh
python tools/check_streaming.py --registry spec/registry.yaml \
  --route openai:gpt-4o-mini.chat \
  --route anthropic:claude-haiku-4-5-20251001.chat \
  --route gemini:gemini-2-5-flash.chat \
  --report /tmp/thinker-stream-live.json
```

This makes paid calls and uses a synthetic two-turn conversation. The report
contains statuses, fragment counts, and usage, not credentials or model text.
Route identifiers are examples from the tested local catalog, not automatic
model selection or a guarantee of future provider availability.

## Provenance and protocol references

Provider event interpretation and terminal handling were informed by the
Gemini, OpenAI, and Anthropic adapters extracted into Kotha 0.1.0 from Whale.
The new transport and accumulators use Thinker's own packet/wire interfaces;
Kotha-specific conversation objects and policy remain in Kotha.

Protocol references checked 2026-11-02:

- [OpenAI streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)
- [Anthropic streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming)
- [Gemini generation reference](https://ai.google.dev/api/generate-content)
