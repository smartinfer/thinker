"""SSE framing and provider accumulation, independent of conversations or SDKs.

Provider event interpretation follows Kotha/Whale's streaming adapters. This
implementation uses ThinkerQL packets and Thinker's existing native translators;
it does not import or construct Kotha conversation objects.
"""

import codecs
import re
from copy import deepcopy

from ..model_turn.inference_adapters import strict_json
from .wire import UnsupportedRequest, lift, prepare


class StreamProtocolError(ValueError):
    """Invalid framing or an incomplete provider event sequence."""


class ProviderStreamError(Exception):
    def __init__(self, data):
        super().__init__("Provider returned a stream error")
        self.data = data


def prepare_stream(packet, route):
    """Reuse non-streaming request translation without changing its contract."""
    packet = deepcopy(packet)
    options = packet.setdefault("provider_options", {})
    requested = options.pop("stream", None)
    if requested is not None and type(requested) is not bool:
        raise UnsupportedRequest("stream must be boolean")
    protocol, url, body = prepare(packet, route)
    if protocol not in {"chat", "responses", "anthropic", "gemini"}:
        raise UnsupportedRequest(
            "Streaming supports chat_completions_v1, responses_v1, messages_v1 and generateContent_v1beta"
        )
    if (
        body.get("n", 1) != 1
        or body.get("generationConfig", {}).get("candidateCount", 1) != 1
    ):
        raise UnsupportedRequest("Streaming requires exactly one output candidate")
    if protocol == "gemini":
        if not url.endswith(":generateContent"):
            raise UnsupportedRequest(
                "Gemini streaming requires a generateContent endpoint"
            )
        url = url.removesuffix(":generateContent") + ":streamGenerateContent?alt=sse"
    else:
        body["stream"] = True
        if protocol == "chat":
            body.setdefault("stream_options", {"include_usage": True})
    return protocol, url, body


class SSEDecoder:
    """Incremental UTF-8 SSE decoder, including CR, LF and split CRLF framing."""

    def __init__(self):
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")("strict")
        self.buffer = ""
        self.data = []
        self.event = "message"

    def feed(self, chunk, *, final=False):
        self.buffer += self.decoder.decode(chunk, final=final)
        events = []
        while match := re.search(r"\r\n|\r|\n", self.buffer):
            if match.group() == "\r" and match.end() == len(self.buffer) and not final:
                break
            line, self.buffer = self.buffer[: match.start()], self.buffer[match.end() :]
            if not line:
                if self.data:
                    events.append((self.event, "\n".join(self.data)))
                self.data, self.event = [], "message"
            elif not line.startswith(":"):
                field, sep, value = line.partition(":")
                if sep and value.startswith(" "):
                    value = value[1:]
                if field == "data":
                    self.data.append(value)
                elif field == "event":
                    self.event = value
        # SSE dispatch requires a blank line, including for the final event.
        if final and (self.buffer or self.data):
            raise StreamProtocolError("Unterminated SSE event")
        return events


class ProviderAccumulator:
    """Accumulate native output while exposing visible text only as deltas."""

    def __init__(self, protocol):
        self.protocol = protocol
        self.events = []
        self.terminated = False
        self.finished = False
        self.has_usage = False
        self.tools = {}
        self.blocks = {}
        self.closed_blocks = set()
        self.tool_json = {}
        self.started = False
        if protocol == "chat":
            self.native = {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ]
            }
        elif protocol == "anthropic":
            self.native = {"content": [], "stop_reason": None}
        elif protocol == "responses":
            # the terminal event carries the complete response object; deltas are only provisional text
            self.native = {"output": [], "status": None}
        else:
            self.native = {
                "candidates": [{"index": 0, "content": {"role": "model", "parts": []}}]
            }

    def feed(self, event, payload):
        if self.terminated:
            raise StreamProtocolError("Event after stream termination")
        if payload == "[DONE]":
            if self.protocol != "chat" or not self.finished:
                raise StreamProtocolError("Unexpected stream terminator")
            self.terminated = True
            return []
        try:
            data = strict_json(payload)
        except (ValueError, UnicodeError) as exc:
            raise StreamProtocolError("Invalid provider event JSON") from exc
        if not isinstance(data, dict):
            raise StreamProtocolError("Provider event must be an object")
        self.events.append({"event": event, "data": deepcopy(data)})
        if data.get("error") or event == "error" or data.get("type") == "error":
            raise ProviderStreamError(data)
        out = [{"type": "provider_event", "event": event, "data": deepcopy(data)}]
        texts = getattr(self, "_" + self.protocol)(data)
        out.extend({"type": "text_delta", "text": text} for text in texts if text)
        return out

    def _chat(self, data):
        if isinstance(data.get("model"), str):
            self.native["model"] = data["model"]
        if isinstance(data.get("usage"), dict):
            self.has_usage = True
            self.native["usage"] = deepcopy(data["usage"])
        choices = data.get("choices")
        if not isinstance(choices, list):
            raise StreamProtocolError("Chat event has no choices array")
        if not choices:
            return []
        if (
            len(choices) != 1
            or not isinstance(choices[0], dict)
            or choices[0].get("index", 0) != 0
        ):
            raise StreamProtocolError("Unexpected output candidate")
        choice = choices[0]
        if self.finished:
            raise StreamProtocolError("Chat choice after finish_reason")
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise StreamProtocolError("Chat event has no delta")
        message = self.native["choices"][0]["message"]
        texts = []
        for field in ("content", "refusal"):
            text = delta.get(field)
            if text is not None:
                if not isinstance(text, str):
                    raise StreamProtocolError("Chat text delta must be a string")
                message[field] = message.get(field, "") + text
                if field == "content":
                    texts.append(text)
        calls = delta.get("tool_calls") or []
        if not isinstance(calls, list) or any(
            not isinstance(c, dict) or not isinstance(c.get("function", {}), dict)
            for c in calls
        ):
            raise StreamProtocolError("Invalid tool delta")
        for call in calls:
            index = call.get("index")
            if type(index) is not int or index < 0:
                raise StreamProtocolError("Tool delta requires an index")
            target = self.tools.setdefault(
                index, {"type": "function", "function": {"name": "", "arguments": ""}}
            )
            for field in ("id", "type"):
                if field in call:
                    target[field] = call[field]
            for field in ("name", "arguments"):
                value = (call.get("function") or {}).get(field)
                if value is not None:
                    if not isinstance(value, str):
                        raise StreamProtocolError("Tool delta must be a string")
                    target["function"][field] += value
        if self.tools:
            message["tool_calls"] = [self.tools[i] for i in sorted(self.tools)]
        reason = choice.get("finish_reason")
        if reason is not None:
            if not isinstance(reason, str) or not reason:
                raise StreamProtocolError("Invalid finish_reason")
            self.native["choices"][0]["finish_reason"] = reason
            self.finished = True
        return texts

    def _anthropic(self, data):
        kind = data.get("type")
        if not isinstance(kind, str):
            raise StreamProtocolError("Anthropic event has no type")
        if kind == "message_start":
            if self.started or not isinstance(data.get("message"), dict):
                raise StreamProtocolError("Invalid message_start")
            if data["message"].get("stop_reason") is not None and not isinstance(
                data["message"]["stop_reason"], str
            ):
                raise StreamProtocolError("Invalid stop_reason")
            self.native.update(deepcopy(data["message"]))
            if self.native.get("content") != []:
                raise StreamProtocolError("message_start requires empty content")
            self.started = True
            self.has_usage = isinstance(self.native.get("usage"), dict)
        elif kind == "content_block_start":
            index = data.get("index")
            if (
                not self.started
                or type(index) is not int
                or index < 0
                or index in self.blocks
            ):
                raise StreamProtocolError("Invalid content block index")
            block = deepcopy(data["content_block"])
            if not isinstance(block, dict) or not isinstance(block.get("type"), str):
                raise StreamProtocolError("Invalid content block")
            if any(
                field in block and not isinstance(block[field], str)
                for field in ("text", "thinking", "signature")
            ):
                raise StreamProtocolError("Invalid content block text")
            self.blocks[index] = block
            return [block.get("text", "")] if block.get("type") == "text" else []
        elif kind == "content_block_delta":
            index = data.get("index")
            if index not in self.blocks or index in self.closed_blocks:
                raise StreamProtocolError("Delta outside an open content block")
            block, delta = self.blocks[index], data["delta"]
            dtype = delta.get("type")
            field = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "signature_delta": "signature",
            }.get(dtype)
            if field:
                value = delta[field]
                if not isinstance(value, str):
                    raise StreamProtocolError("Invalid content delta")
                block[field] = block.get(field, "") + value
                return (
                    [value] if field == "text" and block.get("type") == "text" else []
                )
            if dtype == "input_json_delta":
                value = delta["partial_json"]
                if not isinstance(value, str):
                    raise StreamProtocolError("Invalid tool JSON delta")
                self.tool_json[index] = self.tool_json.get(index, "") + value
        elif kind == "content_block_stop":
            index = data.get("index")
            if index not in self.blocks or index in self.closed_blocks:
                raise StreamProtocolError("Invalid content_block_stop")
            self.closed_blocks.add(index)
        elif kind == "message_delta":
            if not self.started:
                raise StreamProtocolError("message_delta before message_start")
            delta = data.get("delta", {})
            if not isinstance(delta, dict) or (
                delta.get("stop_reason") is not None
                and not isinstance(delta["stop_reason"], str)
            ):
                raise StreamProtocolError("Invalid message_delta")
            self.native.update(deepcopy(delta))
            if isinstance(data.get("usage"), dict):
                if not isinstance(self.native.get("usage"), dict):
                    self.native["usage"] = {}
                self.native.setdefault("usage", {}).update(deepcopy(data["usage"]))
                self.has_usage = True
        elif kind == "message_stop":
            if (
                not self.started
                or set(self.blocks) != self.closed_blocks
                or not self.native.get("stop_reason")
            ):
                raise StreamProtocolError("Incomplete Anthropic message")
            self.terminated = self.finished = True
        # Unknown future framing events remain available in provider_data.
        return []

    def _responses(self, data):
        kind = data.get("type")
        if not isinstance(kind, str):
            raise StreamProtocolError("Responses event without a type")
        if kind == "response.output_text.delta":
            delta = data.get("delta")
            if not isinstance(delta, str):
                raise StreamProtocolError("Invalid Responses text delta")
            return [delta]
        if kind in {"response.completed", "response.incomplete", "response.failed"}:
            response = data.get("response")
            if not isinstance(response, dict) or not isinstance(response.get("output", []), list):
                raise StreamProtocolError("Invalid Responses terminal event")
            if kind == "response.failed":
                raise ProviderStreamError({"error": response.get("error") or {"message": "Response failed"}})
            self.native = deepcopy(response)
            self.native.setdefault("output", [])
            self.has_usage = isinstance(response.get("usage"), dict)
            self.finished = self.terminated = True
        return []

    def _gemini(self, data):
        for field in ("usageMetadata", "promptFeedback"):
            if (
                field in data
                and data[field] is not None
                and not isinstance(data[field], dict)
            ):
                raise StreamProtocolError("Invalid Gemini metadata")
        block_reason = (data.get("promptFeedback") or {}).get("blockReason")
        if block_reason is not None and not isinstance(block_reason, str):
            raise StreamProtocolError("Invalid Gemini block reason")
        for field in ("usageMetadata", "modelVersion", "promptFeedback", "responseId"):
            if field in data:
                self.native[field] = deepcopy(data[field])
        self.has_usage |= isinstance(data.get("usageMetadata"), dict)
        if (data.get("promptFeedback") or {}).get("blockReason"):
            self.finished = True
        candidates = data.get("candidates", [])
        if not isinstance(candidates, list) or len(candidates) > 1:
            raise StreamProtocolError("Unexpected Gemini candidates")
        if not candidates:
            if not any(
                k in data
                for k in (
                    "usageMetadata",
                    "promptFeedback",
                    "modelVersion",
                    "responseId",
                )
            ):
                raise StreamProtocolError("Unrecognized Gemini event")
            return []
        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise StreamProtocolError("Invalid Gemini candidate")
        if candidate.get("index", 0) != 0:
            raise StreamProtocolError("Unexpected Gemini candidate index")
        content = candidate.get("content") or {}
        if not isinstance(content, dict):
            raise StreamProtocolError("Invalid Gemini content")
        reason = candidate.get("finishReason")
        if reason is not None and not isinstance(reason, str):
            raise StreamProtocolError("Invalid Gemini finishReason")
        parts = content.get("parts", [])
        if not isinstance(parts, list) or any(
            not isinstance(p, dict)
            or ("text" in p and not isinstance(p["text"], str))
            or ("functionCall" in p and not isinstance(p["functionCall"], dict))
            for p in parts
        ):
            raise StreamProtocolError("Invalid Gemini content parts")
        if self.finished and parts:
            raise StreamProtocolError("Gemini content after finishReason")
        target = self.native["candidates"][0]
        target["content"]["parts"].extend(deepcopy(parts))
        for field, value in candidate.items():
            if field != "content":
                target[field] = deepcopy(value)
        reason = candidate.get("finishReason")
        if reason:
            if not isinstance(reason, str):
                raise StreamProtocolError("Invalid Gemini finishReason")
            self.finished = True
        return [p["text"] for p in parts if "text" in p and not p.get("thought")]

    def result(self, *, partial=False):
        if not partial and not (
            self.finished and (self.protocol == "gemini" or self.terminated)
        ):
            raise StreamProtocolError("Provider stream ended before its terminal event")
        native = deepcopy(self.native)
        if self.protocol == "anthropic":
            native["content"] = [deepcopy(self.blocks[i]) for i in sorted(self.blocks)]
            for index, raw in self.tool_json.items():
                # Retain model-generated arguments verbatim, even if invalid JSON.
                position = sorted(self.blocks).index(index)
                native["content"][position]["input"] = raw
        result = lift(native, self.protocol)
        if not self.has_usage:
            result["usage"] = None
        reason = result.get("finish_reason")
        successful = {
            "chat": {"stop", "tool_calls", "function_call"},
            "anthropic": {"end_turn", "stop_sequence", "tool_use"},
            "gemini": {"STOP"},
            "responses": {"completed"},
        }
        if result["status"] == "completed" and reason not in successful[self.protocol]:
            result["status"] = "incomplete"
        if partial:
            result["status"] = "incomplete"
        result["provider_data"] = {"response": native, "events": deepcopy(self.events)}
        return result
