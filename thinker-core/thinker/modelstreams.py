"""Stateless, asynchronous ThinkerQL streaming; routing and recovery are host-owned."""

import asyncio
import base64
import hashlib
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import httpx

from .model_turn.http_common import resolve_credential
from .model_turn.inference_adapters import strict_json
from .observability.trace import observe_call
from .registry.schema import RegistryCall
from .thinkerql import classify_error, parse_request, parse_response
from .thinkerql.streaming import (
    ProviderAccumulator,
    ProviderStreamError,
    SSEDecoder,
    StreamProtocolError,
    prepare_stream,
)
from .thinkerql.wire import UnsupportedRequest


async def model_stream(
    packet: dict,
    *,
    route: RegistryCall,
    credentials=resolve_credential,
    client: httpx.AsyncClient | None = None,
    recorder=None,
    debug: bool = False,
    metrics=True,
    max_response_bytes: int = 16 * 1024 * 1024,
) -> AsyncIterator[dict]:
    """Yield provider_event/text_delta events, then one result event.

    The terminal ``{"type": "result", "result": ...}`` contains a normal
    ThinkerQL 0.4 response. Text deltas are provisional, not output validation.
    One request, no retries, tools, history, or provider fallback. Supported
    protocols: Chat Completions, Anthropic Messages, Gemini generateContent.

    Task cancellation propagates CancelledError after transport cleanup and
    records a cancelled observation; it does not yield a successful result.
    Use contextlib.aclosing when abandoning iteration early. Caller-owned HTTP
    clients stay open. The total timeout includes time spent consuming events.
    Native events are retained with a bounded wire-response size.
    """
    started, clock = datetime.now(UTC).isoformat(), time.monotonic()
    invocation_id = str(uuid.uuid4())
    source = packet if isinstance(packet, dict) else {}
    request_id = source.get("request_id")
    result = {
        "version": "0.4",
        "request_id": (
            request_id
            if isinstance(request_id, str) and request_id
            else str(uuid.uuid4())
        ),
        "status": "failed",
        "usage": None,
        "cost_usd": None,
    }
    for name in ("job_id", "turn_id"):
        if isinstance(source.get(name), str) and source[name]:
            result[name] = source[name]
    raw = bytearray()
    own_client = client is None
    state = None
    key = protocol = url = body = None
    status, headers, request_headers = None, {}, {}
    phase, attempted = "request", False
    try:
        packet = parse_request(packet)
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be a positive integer")
        route = route.model_copy(deep=True)
        protocol, url, body = prepare_stream(packet, route)
        result["resolved_route"] = {
            "route_id": route.call_id,
            "provider": route.provider,
            "model": route.model_id,
            "settings": {
                "payload_style": route.payload_style,
                "endpoint": url,
                "instructions": packet.get("instructions", {}),
                "provider_options": packet.get("provider_options", {}),
                "reasoning": packet.get("routing", {}).get("reasoning"),
            },
        }
        state = ProviderAccumulator(protocol)
        timeout = packet.get("timeout_ms", 30000) / 1000
        phase = "credentials"
        async with asyncio.timeout(timeout):
            key = await asyncio.to_thread(credentials, route.provider)
            if not key and route.adapter != "openai_compatible_local":
                raise ProviderStreamError(
                    {"error": {"message": "Credential unavailable"}, "http_status": 401}
                )
            auth = {"Content-Type": "application/json", "Accept": "text/event-stream"}
            if protocol == "anthropic":
                auth.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
            elif protocol == "gemini":
                auth["x-goog-api-key"] = key
            elif key:
                auth["Authorization"] = "Bearer " + key
            if client is None:
                client = httpx.AsyncClient(
                    timeout=timeout, follow_redirects=False, trust_env=False
                )
            phase, attempted = "transport", True
            async with client.stream(
                "POST",
                url,
                json=body,
                headers=auth,
                timeout=timeout,
                follow_redirects=False,
            ) as response:
                status, headers = response.status_code, dict(response.headers)
                request_headers = dict(response.request.headers)
                decoder = SSEDecoder()
                async for chunk in response.aiter_bytes():
                    if len(raw) + len(chunk) > max_response_bytes:
                        raise StreamProtocolError("Stream exceeds max_response_bytes")
                    raw.extend(chunk)
                    if not 200 <= status < 300:
                        continue
                    content_type = (
                        headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    )
                    if content_type != "text/event-stream":
                        raise StreamProtocolError("Expected text/event-stream response")
                    for event, payload in decoder.feed(chunk):
                        for normalized in state.feed(event, payload):
                            yield normalized
                        if state.terminated:
                            break
                    if state.terminated:
                        break
                if not 200 <= status < 300:
                    try:
                        data = strict_json(raw)
                    except (ValueError, UnicodeError):
                        data = {"message": "Provider HTTP error"}
                    raise ProviderStreamError(data)
                if not state.terminated:
                    for event, payload in decoder.feed(b"", final=True):
                        for normalized in state.feed(event, payload):
                            yield normalized
                phase = "response"
                result.update(state.result())
                actual = state.native.get(
                    "modelVersion" if protocol == "gemini" else "model"
                )
                if isinstance(actual, str):
                    result["resolved_route"]["model"] = actual
    except (asyncio.CancelledError, GeneratorExit):
        if state is not None:
            result.update(state.result(partial=True))
        result.update(
            status="cancelled",
            error=classify_error(asyncio.CancelledError(), stream_started=bool(raw)),
        )
        raise
    except Exception as error:  # noqa: BLE001 -- errors are terminal ThinkerQL packets
        if state is not None:
            result.update(state.result(partial=True))
        if phase == "request":
            result["error"] = {
                "code": (
                    "UNSUPPORTED_REQUEST"
                    if isinstance(error, UnsupportedRequest)
                    else "REQUEST_REJECTED"
                ),
                "message": (
                    "Unsupported streaming request"
                    if isinstance(error, UnsupportedRequest)
                    else "Invalid streaming request"
                ),
                "retryable": False,
            }
        elif isinstance(error, ProviderStreamError):
            result["error"] = classify_error(
                provider=route.provider,
                http_status=401 if phase == "credentials" else status,
                body=error.data,
                headers=headers,
                stream_started=bool(raw),
            )
        elif isinstance(
            error, (StreamProtocolError, UnicodeError, ValueError, KeyError, TypeError)
        ):
            result["error"] = {
                "code": (
                    "PROTOCOL_ERROR" if phase != "credentials" else "CREDENTIAL_ERROR"
                ),
                "message": (
                    "Invalid or incomplete provider stream"
                    if phase != "credentials"
                    else "Credential resolution failed"
                ),
                "retryable": False,
                "partial_response": bool(raw),
            }
        else:
            result["error"] = classify_error(
                error,
                provider=route.provider,
                http_status=status,
                headers=headers,
                stream_started=bool(raw),
            )
        result["status"] = (
            "incomplete"
            if raw and status is not None and 200 <= status < 300
            else "failed"
        )
    finally:
        if own_client and client is not None:
            await client.aclose()
        if result.get("error") and raw:
            result.setdefault("provider_data", {})["raw_body_base64"] = (
                base64.b64encode(raw).decode()
            )
        result.update(
            started_at=started,
            completed_at=datetime.now(UTC).isoformat(),
            duration_ms=(time.monotonic() - clock) * 1000,
        )
        invocation = {
            k: v
            for k, v in result.items()
            if k not in {"version", "request_id", "job_id", "turn_id"}
        }
        invocation.update(call_id=invocation_id, stage="direct")
        result["invocations"] = [invocation] if attempted else []
        result = parse_response(result)
        native_request = (
            {"protocol": protocol, "url": url, "headers": request_headers, "body": body}
            if debug
            else None
        )
        native_response = (
            {
                "http_status": status,
                "headers": headers,
                "raw_body_base64": base64.b64encode(raw).decode(),
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
            }
            if debug
            else None
        )
        receipt = await observe_call(
            result,
            invocation_id=invocation_id,
            packet=packet,
            native_request=native_request,
            native_response=native_response,
            recorder=recorder,
            debug=debug,
            metrics=metrics,
            secrets=(key,),
        )
        result.setdefault("metadata", {})["observability"] = receipt
        # The existing observer catches cancellation to protect telemetry. A
        # streaming consumer must still receive cancellation, never a result.
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError
    yield {"type": "result", "result": parse_response(result)}
