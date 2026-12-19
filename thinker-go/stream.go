package thinker

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"strings"
)

// StreamEvent describes a text delta or a complete, provisional tool invocation.
// Consumers must validate calls against the final response before taking effects.
type StreamEvent struct {
	Type  string          `json:"type"`
	Text  string          `json:"text,omitempty"`
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
}

func SupportsStreaming(route Route) bool {
	_, err := protocolFor(route)
	return err == nil
}

func streamRequest(protocol, endpoint string, body Packet) (string, error) {
	if protocol == "gemini" {
		u, err := url.Parse(endpoint)
		if err != nil || !strings.HasSuffix(u.Path, ":generateContent") {
			return "", errors.New("invalid Gemini stream endpoint")
		}
		u.Path = strings.TrimSuffix(u.Path, ":generateContent") + ":streamGenerateContent"
		params := u.Query()
		params.Set("alt", "sse")
		u.RawQuery = params.Encode()
		return u.String(), nil
	}
	body["stream"] = true
	if protocol == "chat" && body["stream_options"] == nil {
		body["stream_options"] = Packet{"include_usage": true}
	}
	return endpoint, nil
}

var invalidStream = errors.New("invalid stream")

func readStream(src io.Reader, protocol, requestID string, emit func(StreamEvent) error) (json.RawMessage, error) {
	var messages messageStream
	var chat chatStream
	var gemini geminiStream
	scan := bufio.NewScanner(src)
	scan.Buffer(make([]byte, 4096), 16<<20)
	var data []byte
	for scan.Scan() {
		line := scan.Text()
		if strings.HasPrefix(line, "data:") {
			data = append(data, strings.TrimSpace(line[5:])...)
			data = append(data, '\n')
			continue
		}
		if line != "" || len(data) == 0 {
			continue
		}
		if protocol == "messages" || protocol == "anthropic" {
			final, err := messages.accept(data, emit)
			if err != nil || final != nil {
				return final, err
			}
			data = data[:0]
			continue
		}
		if protocol == "chat" && strings.TrimSpace(string(data)) == "[DONE]" {
			return chat.finish()
		}
		raw, err := decodeJSON(data)
		event := object(raw)
		if err != nil || event == nil || event["error"] != nil {
			return nil, invalidStream
		}
		data = data[:0]
		switch protocol {
		case "responses":
			switch event["type"] {
			case "response.output_text.delta":
				err = emit(StreamEvent{Type: "text", Text: str(event["delta"])})
			case "response.output_item.done":
				item := object(event["item"])
				if item["type"] == "function_call" && item["status"] != "incomplete" {
					err = emitTool(emit, str(item["call_id"]), str(item["name"]), json.RawMessage(str(item["arguments"])))
				}
			case "response.completed", "response.incomplete", "response.failed":
				if object(event["response"]) == nil {
					return nil, invalidStream
				}
				return json.Marshal(event["response"])
			case "error":
				return nil, invalidStream
			}
		case "chat":
			err = chat.accept(event, emit)
		case "gemini":
			err = gemini.accept(event, requestID, emit)
		default:
			return nil, invalidStream
		}
		if err != nil {
			return nil, err
		}
	}
	if err := scan.Err(); err != nil {
		return nil, err
	}
	if protocol == "gemini" && gemini.done {
		return json.Marshal(gemini.final)
	}
	return nil, io.ErrUnexpectedEOF
}

func emitTool(emit func(StreamEvent) error, id, name string, input json.RawMessage) error {
	if id == "" || name == "" || !json.Valid(input) {
		return invalidStream
	}
	return emit(StreamEvent{Type: "tool_use", ID: id, Name: name, Input: input})
}

type chatCall struct {
	id, name string
	args     strings.Builder
}
type chatStream struct {
	text, refusal strings.Builder
	calls         []*chatCall
	finishReason  string
	usage, model  any
}

func (c *chatStream) accept(event Packet, emit func(StreamEvent) error) error {
	if event["usage"] != nil {
		c.usage = event["usage"]
	}
	if event["model"] != nil {
		c.model = event["model"]
	}
	choices := array(event["choices"])
	if len(choices) == 0 {
		return nil
	}
	if c.finishReason != "" || len(choices) != 1 {
		return invalidStream
	}
	choice := object(choices[0])
	delta := object(choice["delta"])
	if text := str(delta["content"]); text != "" {
		c.text.WriteString(text)
		if err := emit(StreamEvent{Type: "text", Text: text}); err != nil {
			return err
		}
	}
	c.refusal.WriteString(str(delta["refusal"]))
	for _, value := range array(delta["tool_calls"]) {
		item := object(value)
		var index int
		if n, ok := item["index"].(json.Number); ok {
			i, err := n.Int64()
			if err != nil || i < 0 || i > int64(len(c.calls)) {
				return invalidStream
			}
			index = int(i)
		} else if item["index"] != nil {
			return invalidStream
		}
		if index == len(c.calls) {
			c.calls = append(c.calls, &chatCall{})
		}
		call := c.calls[index]
		if id := str(item["id"]); id != "" {
			if call.id != "" && call.id != id {
				return invalidStream
			}
			call.id = id
		}
		fn := object(item["function"])
		call.name += str(fn["name"])
		call.args.WriteString(str(fn["arguments"]))
	}
	c.finishReason = str(choice["finish_reason"])
	if c.finishReason == "tool_calls" || c.finishReason == "stop" {
		for _, call := range c.calls {
			if err := emitTool(emit, call.id, call.name, json.RawMessage(call.args.String())); err != nil {
				return err
			}
		}
	}
	return nil
}

func (c *chatStream) finish() (json.RawMessage, error) {
	if c.finishReason == "" {
		return nil, io.ErrUnexpectedEOF
	}
	msg := Packet{"role": "assistant", "content": c.text.String()}
	if c.refusal.Len() > 0 {
		msg["refusal"] = c.refusal.String()
	}
	var calls []any
	if c.finishReason == "tool_calls" || c.finishReason == "stop" {
		for _, call := range c.calls {
			calls = append(calls, Packet{"id": call.id, "type": "function", "function": Packet{"name": call.name, "arguments": call.args.String()}})
		}
	}
	if len(calls) > 0 {
		msg["tool_calls"] = calls
	}
	return json.Marshal(Packet{"model": c.model, "usage": c.usage, "choices": []any{Packet{"message": msg, "finish_reason": c.finishReason}}})
}

type geminiStream struct {
	final, candidate Packet
	parts            []any
	done             bool
	calls            int
}

func (g *geminiStream) accept(event Packet, id string, emit func(StreamEvent) error) error {
	if g.final == nil {
		g.final = Packet{}
		g.candidate = Packet{}
	}
	for _, k := range []string{"usageMetadata", "modelVersion", "promptFeedback"} {
		if event[k] != nil {
			g.final[k] = event[k]
		}
	}
	candidates := array(event["candidates"])
	if len(candidates) == 0 {
		if object(event["promptFeedback"])["blockReason"] != nil {
			g.done = true
		}
		return nil
	}
	if len(candidates) != 1 || g.done {
		return invalidStream
	}
	candidate := object(candidates[0])
	for _, p := range array(object(candidate["content"])["parts"]) {
		part := object(p)
		if part == nil {
			return invalidStream
		}
		if text := str(part["text"]); text != "" && !truthy(part["thought"]) {
			if err := emit(StreamEvent{Type: "text", Text: text}); err != nil {
				return err
			}
		}
		if fn := object(part["functionCall"]); fn != nil {
			g.calls++
			callID := str(fn["id"])
			if callID == "" {
				callID = fmt.Sprintf("%s-call-%d", id, g.calls)
				fn["id"] = callID
			}
			args, err := json.Marshal(fn["args"])
			if err != nil {
				return err
			}
			if err := emitTool(emit, callID, str(fn["name"]), args); err != nil {
				return err
			}
		}
		g.parts = append(g.parts, part)
	}
	g.candidate["content"] = Packet{"role": "model", "parts": g.parts}
	if reason := str(candidate["finishReason"]); reason != "" {
		g.candidate["finishReason"] = reason
		g.done = true
	}
	g.final["candidates"] = []any{g.candidate}
	return nil
}
