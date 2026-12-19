package thinker

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestStreamProtocols(t *testing.T) {
	cases := map[string][]string{
		"chat": {
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"read","arguments":"{"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"finish_reason":"tool_calls"}]}`,
			`{"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":3}}`, "[DONE]"},
		"responses": {
			`{"type":"response.output_item.done","item":{"type":"function_call","name":"read","call_id":"c","arguments":"{}"}}`,
			`{"type":"response.completed","response":{"status":"completed","output":[{"type":"function_call","name":"read","call_id":"c","arguments":"{}"}],"usage":{"input_tokens":50,"output_tokens":3}}}`},
		"anthropic": {
			`{"type":"message_start","message":{"usage":{"input_tokens":50}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"c","name":"read","input":{}}}`,
			`{"type":"content_block_stop","index":0}`,
			`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":3}}`,
			`{"type":"message_stop"}`},
		"gemini": {
			`{"candidates":[{"content":{"parts":[{"functionCall":{"name":"read","args":{}}}]}}]}`,
			`{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":3}}`},
	}
	for kind, events := range cases {
		t.Run(kind, func(t *testing.T) {
			var seen []StreamEvent
			opts := Options{Credentials: func(context.Context, string) (string, error) { return "fixture", nil }, OnStream: func(e StreamEvent) error { seen = append(seen, e); return nil }}
			opts.Client = &http.Client{Transport: transportFunc(func(req *http.Request) (*http.Response, error) {
				var body Packet
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				if kind == "gemini" {
					if req.URL.Query().Get("alt") != "sse" || !strings.HasSuffix(req.URL.Path, ":streamGenerateContent") {
						t.Fatal(req.URL)
					}
				} else if body["stream"] != true {
					t.Fatal(body)
				}
				return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader("data: " + strings.Join(events, "\n\ndata: ") + "\n\n"))}, nil
			})}
			result := ModelCall(context.Background(), testPacket(), testRoute(kind), opts)
			if result["status"] != "completed" || len(seen) != 1 || seen[0].Name != "read" || string(seen[0].Input) != "{}" || len(array(result["tool_calls"])) != 1 || object(array(result["tool_calls"])[0])["call_id"] != seen[0].ID || fmt.Sprint(object(result["usage"])["input_tokens"]) != "50" {
				t.Fatalf("%v %+v", result, seen)
			}
		})
	}
}

func TestUnfinishedStream(t *testing.T) {
	for _, kind := range []string{"chat", "gemini", "responses", "anthropic"} {
		_, err := readStream(strings.NewReader(""), kind, "id", func(StreamEvent) error { t.Fatal("partial call"); return nil })
		if err != io.ErrUnexpectedEOF {
			t.Fatal(kind, err)
		}
	}
}
