"""One model call delivered over a stream: the result of ``model_call``, with progress and stall detection.

A long, silent request (a large prompt, a long reasoning phase) can be dropped as idle by the provider or a network
hop before any answer arrives. Streaming keeps the connection active; this wrapper turns the stream back into one
ordinary ThinkerQL result so callers keep their result, usage, cost and error handling unchanged, and adds:

* progress: ``on_progress`` receives a small dict on every stream event (events, visible text characters, seconds
  since start, seconds to the first event), so a host can show that the call is alive;
* stall detection: when no event arrives for ``stall_timeout_s``, the stream is closed and the call ends as a
  retryable ``STALLED`` failure, instead of waiting out the whole request timeout;
* the catalog decides: only a route whose ``caps`` include ``"streaming"`` is streamed; any other route gets one
  ordinary ``model_call`` (``metadata.transport == "non_streaming"``). A registered route whose request still cannot
  stream (refused before any network call) falls back the same way (``"non_streaming_fallback"``).

Still one request (or, on fallback, one request through ``model_call``): no retries, tools, history or provider
fallback. Retrying a failed call is the host's decision.
"""

import asyncio
import time
import uuid
from contextlib import aclosing

import httpx

from .model_turn.http_common import resolve_credential
from .modelcalls import model_call
from .modelstreams import model_stream
from .registry.schema import RegistryCall
from .thinkerql import parse_response

DEFAULT_STALL_TIMEOUT_S = 300.0


def _stalled(packet: dict, seconds: float, progress: dict) -> dict:
    source = packet if isinstance(packet, dict) else {}
    result = {
        "version": "0.4",
        "request_id": source.get("request_id") or str(uuid.uuid4()),
        "status": "incomplete" if progress["events"] else "failed",
        "usage": None,
        "cost_usd": None,
        "error": {
            "code": "STALLED",
            "message": f"no stream event for {seconds:g} s; the stream was closed",
            "retryable": True,
            "partial_response": bool(progress["events"]),
        },
        "metadata": {"transport": "stream", "progress": dict(progress)},
    }
    for name in ("job_id", "turn_id"):
        if isinstance(source.get(name), str) and source[name]:
            result[name] = source[name]
    return parse_response(result)


async def model_call_streamed(
    packet: dict,
    *,
    route: RegistryCall,
    credentials=resolve_credential,
    client: httpx.AsyncClient | None = None,
    recorder=None,
    debug: bool = False,
    metrics=True,
    on_progress=None,
    stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S,
) -> dict:
    """Return a ThinkerQL 0.4 result like ``model_call``, received as a stream (see the module docstring)."""
    if not isinstance(stall_timeout_s, (int, float)) or stall_timeout_s <= 0:
        raise ValueError("stall_timeout_s must be a positive number")
    clock = time.monotonic()
    progress = {"events": 0, "text_chars": 0, "seconds": 0.0, "first_event_s": None, "last_event_s": None}

    def tick(event: dict) -> None:
        now = round(time.monotonic() - clock, 3)
        progress["events"] += 1
        if event.get("type") == "text_delta":
            progress["text_chars"] += len(event.get("text") or "")
        if progress["first_event_s"] is None:
            progress["first_event_s"] = now
        progress["last_event_s"] = progress["seconds"] = now
        if on_progress is not None:
            on_progress(dict(progress))

    if "streaming" not in (route.caps or []):
        # the catalog does not register this route as able to stream: one ordinary call
        result = await model_call(packet, route=route, credentials=credentials, client=client, recorder=recorder,
                                  debug=debug, metrics=metrics)
        result.setdefault("metadata", {})["transport"] = "non_streaming"
        return result
    result = None
    stream = model_stream(packet, route=route, credentials=credentials, client=client, recorder=recorder,
                          debug=debug, metrics=metrics)
    async with aclosing(stream) as events:
        iterator = events.__aiter__()
        while True:
            try:
                event = await asyncio.wait_for(iterator.__anext__(), timeout=stall_timeout_s)
            except StopAsyncIteration:
                break
            except TimeoutError:
                progress["seconds"] = round(time.monotonic() - clock, 3)
                return _stalled(packet, stall_timeout_s, progress)
            if event.get("type") == "result":
                result = event["result"]
                continue
            tick(event)
    if result is None:  # model_stream always ends with a result; never report success without one
        return _stalled(packet, stall_timeout_s, progress)
    error = result.get("error") or {}
    if error.get("code") == "UNSUPPORTED_REQUEST" and not result.get("invocations"):
        # this route's protocol has no stream: the refused stream made no request, so call it the ordinary way
        result = await model_call(packet, route=route, credentials=credentials, client=client, recorder=recorder,
                                  debug=debug, metrics=metrics)
        result.setdefault("metadata", {})["transport"] = "non_streaming_fallback"
        return result
    progress["seconds"] = round(time.monotonic() - clock, 3)
    meta = result.setdefault("metadata", {})
    meta["transport"] = "stream"
    meta["progress"] = dict(progress)
    return result
