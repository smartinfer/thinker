package thinker

import (
	"encoding/json"
	"errors"
	"strings"
)

// Assemble one Messages response from ordered events. Arguments are JSON
// fragments until content_block_stop, even if a prefix happens to parse.
type messageStream struct {
	message map[string]any
	blocks  []any
	block   map[string]any
	delta   strings.Builder
}

func (s *messageStream) accept(data []byte, emit func(StreamEvent) error) (json.RawMessage, error) {
	var e struct {
		Type         string
		Index        int
		Message      map[string]any
		ContentBlock map[string]any `json:"content_block"`
		Delta        map[string]any
		Usage        map[string]any
	}
	invalid := errors.New("invalid Messages stream")
	if json.Unmarshal(data, &e) != nil {
		return nil, invalid
	}
	if e.Type == "ping" {
		return nil, nil
	}
	if e.Type == "message_start" {
		if s.message != nil || e.Message == nil {
			return nil, invalid
		}
		s.message = e.Message
		return nil, nil
	}
	if s.message == nil {
		return nil, invalid
	}
	switch e.Type {
	case "content_block_start":
		if s.block != nil || e.Index != len(s.blocks) || e.ContentBlock == nil {
			return nil, invalid
		}
		s.block = e.ContentBlock
		s.delta.Reset()
	case "content_block_delta":
		if s.block == nil || e.Index != len(s.blocks) {
			return nil, invalid
		}
		switch e.Delta["type"] {
		case "text_delta", "input_json_delta", "thinking_delta":
			field := "text"
			if e.Delta["type"] == "input_json_delta" {
				field = "partial_json"
			}
			if e.Delta["type"] == "thinking_delta" {
				field = "thinking"
			}
			value, ok := e.Delta[field].(string)
			if !ok {
				return nil, invalid
			}
			if field == "text" && value != "" {
				if err := emit(StreamEvent{Type: "text", Text: value}); err != nil {
					return nil, err
				}
			}
			s.delta.WriteString(value)
		case "signature_delta":
			s.block["signature"] = e.Delta["signature"]
		default:
			return nil, invalid
		}
	case "content_block_stop":
		if s.block == nil || e.Index != len(s.blocks) {
			return nil, invalid
		}
		switch s.block["type"] {
		case "tool_use":
			if s.delta.Len() > 0 {
				if !json.Valid([]byte(s.delta.String())) {
					return nil, invalid
				}
				s.block["input"] = json.RawMessage(s.delta.String())
			}
			raw, err := json.Marshal(s.block)
			var b StreamEvent
			if err != nil || json.Unmarshal(raw, &b) != nil {
				return nil, invalid
			}
			b.Type = "tool_use"
			if err := emit(b); err != nil {
				return nil, err
			}
		case "text", "thinking":
			k := s.block["type"].(string)
			prefix, _ := s.block[k].(string)
			s.block[k] = prefix + s.delta.String()
		case "redacted_thinking":
		default:
			return nil, invalid
		}
		s.blocks = append(s.blocks, s.block)
		s.block = nil
	case "message_delta":
		if s.block != nil {
			return nil, invalid
		}
		for _, key := range []string{"stop_reason", "stop_sequence"} {
			if value, ok := e.Delta[key]; ok {
				s.message[key] = value
			}
		}
		usage, _ := s.message["usage"].(map[string]any)
		if usage == nil {
			usage = map[string]any{}
		}
		for k, v := range e.Usage {
			usage[k] = v
		}
		s.message["usage"] = usage
	case "message_stop":
		if s.block != nil || s.message["stop_reason"] == nil {
			return nil, invalid
		}
		s.message["content"] = s.blocks
		return json.Marshal(s.message)
	case "error":
		return nil, errors.New("Messages stream error")
	}
	return nil, nil
}
