package thinker

import (
	"os"
	"testing"
)

func TestModelCatalogSharedSnapshot(t *testing.T) {
	raw, err := os.ReadFile("../spec/fixtures/model-catalog.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseModelCatalog(raw)
	if err != nil {
		t.Fatal(err)
	}
	if c.Revision != digest(raw) {
		t.Fatal("revision mismatch")
	}
	m, err := c.ResolveModel("openai", "gpt-6.1-sol")
	if err != nil {
		t.Fatal(err)
	}
	n, err := m.InputBudget(4096, 512)
	if err != nil || n != 921488 {
		t.Fatalf("budget %d: %v", n, err)
	}
	if err := m.ValidateRequest(4096, 512, "medium", "responses_v1"); err != nil {
		t.Fatal(err)
	}
	if m.ValidateRequest(4096, 512, "ultra", "responses_v1") == nil {
		t.Fatal("unsupported effort accepted")
	}
	if m.ValidateRequest(4096, 512, "medium", "chat_completions_v1") == nil {
		t.Fatal("unsupported protocol accepted")
	}
	if _, err := m.InputBudget(128001, 512); err == nil {
		t.Fatal("output ceiling ignored")
	}
	m.Sources[0].URL = "changed"
	again, _ := c.ResolveModel("openai", "gpt-6.1-sol")
	if again.Sources[0].URL == "changed" {
		t.Fatal("snapshot was mutable through resolved metadata")
	}
	if _, err := c.ResolveModel("openai", "missing"); err == nil {
		t.Fatal("missing model accepted")
	}
	for _, malformed := range [][]byte{append(append([]byte{}, raw...), []byte("{}")...), []byte(`{"schema_version":"future","models":{}}`)} {
		if _, err := ParseModelCatalog(malformed); err == nil {
			t.Fatal("invalid snapshot accepted")
		}
	}
	m.ContextWindowTokens, m.MaxInputTokens, m.MaxOutputTokens = 10000, 0, 1000
	if n, err := m.InputBudget(1000, 512); err != nil || n != 8488 {
		t.Fatalf("small model budget: %d %v", n, err)
	}
}
