package thinker

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"
	"time"
)

const ModelCatalogVersion = "thinker.model-catalog.v1"

type ModelMetadataSource struct {
	URL    string `json:"url"`
	SHA256 string `json:"sha256"`
	Kind   string `json:"kind"`
}

// ModelMetadata contains provider facts, not route defaults or account quotas.
// Missing optional fields mean unknown. Consumers must not infer support.
type ModelMetadata struct {
	Provider            string                `json:"provider"`
	Model               string                `json:"model"`
	ResolvedModel       string                `json:"resolved_model,omitempty"`
	ContextWindowTokens int                   `json:"context_window_tokens"`
	MaxInputTokens      int                   `json:"max_input_tokens,omitempty"`
	MaxOutputTokens     int                   `json:"max_output_tokens"`
	ReasoningEfforts    []string              `json:"reasoning_efforts,omitempty"`
	ToolAPIFormats      []string              `json:"tool_api_formats,omitempty"`
	Capabilities        json.RawMessage       `json:"capabilities,omitempty"`
	Pricing             *ModelPricing         `json:"pricing,omitempty"`
	FetchedAt           string                `json:"fetched_at"`
	Sources             []ModelMetadataSource `json:"sources"`
	FieldSources        map[string][]string   `json:"field_sources,omitempty"`
	MetadataStatus      string                `json:"metadata_status,omitempty"`
	AccessStatus        string                `json:"access_status,omitempty"`
	InferenceStatus     string                `json:"inference_status,omitempty"`
	Warnings            []string              `json:"warnings,omitempty"`
}

// ModelPricing is the provider's published standard price per 1M tokens. Absent means unknown, never zero.
// Conditions are the provider's stated tiers or surcharges, verbatim.
type ModelPricing struct {
	Currency         string   `json:"currency"`
	InputPer1M       float64  `json:"input_per_1m"`
	OutputPer1M      float64  `json:"output_per_1m"`
	CachedInputPer1M *float64 `json:"cached_input_per_1m,omitempty"`
	Conditions       []string `json:"conditions,omitempty"`
}

type ModelCatalog struct {
	SchemaVersion string                   `json:"schema_version"`
	Models        map[string]ModelMetadata `json:"models"`
	Revision      string                   `json:"-"`
}

var modelIdentity = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,199}$`)

// Together model ids carry an organization ("zai-org/GLM-5.3"): one optional "/" in the model part.
var providerModelIdentity = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}(/[a-zA-Z0-9][a-zA-Z0-9._-]{0,99})?$`)

func (m ModelMetadata) Validate() error {
	if !modelIdentity.MatchString(m.Provider) || !providerModelIdentity.MatchString(m.Model) {
		return fmt.Errorf("invalid model metadata identity")
	}
	if m.ContextWindowTokens <= 512 || m.ContextWindowTokens > 100000000 || m.MaxOutputTokens <= 0 || m.MaxOutputTokens > m.ContextWindowTokens || m.MaxInputTokens < 0 || m.MaxInputTokens > m.ContextWindowTokens || (m.MaxInputTokens > 0 && m.MaxInputTokens <= 512) {
		return fmt.Errorf("invalid model metadata token limits")
	}
	if p := m.Pricing; p != nil && (p.Currency != "USD" || p.InputPer1M < 0 || p.OutputPer1M < 0 || (p.CachedInputPer1M != nil && *p.CachedInputPer1M < 0)) {
		return fmt.Errorf("invalid model pricing")
	}
	if _, err := time.Parse(time.RFC3339, m.FetchedAt); err != nil || len(m.Sources) == 0 {
		return fmt.Errorf("model metadata requires timestamp and sources")
	}
	for _, s := range m.Sources {
		if s.URL == "" || s.Kind == "" || len(s.SHA256) != 64 || strings.Trim(s.SHA256, "0123456789abcdef") != "" {
			return fmt.Errorf("invalid model metadata provenance")
		}
	}
	return nil
}

// InputBudget is pure arithmetic against a pinned model record. It neither
// estimates request tokens nor discovers metadata. Output includes reasoning.
func (m ModelMetadata) InputBudget(output, safety int) (int, error) {
	if err := m.Validate(); err != nil {
		return 0, err
	}
	if output <= 0 || output > m.MaxOutputTokens || safety < 0 || safety >= m.ContextWindowTokens {
		return 0, fmt.Errorf("invalid output or safety budget")
	}
	input := m.ContextWindowTokens - output
	if m.MaxInputTokens > 0 && m.MaxInputTokens < input {
		input = m.MaxInputTokens
	}
	input -= safety
	if input <= 0 {
		return 0, fmt.Errorf("no input capacity remains")
	}
	return input, nil
}

func (m ModelMetadata) ValidateRequest(output, safety int, effort, format string) error {
	if _, err := m.InputBudget(output, safety); err != nil {
		return err
	}
	contains := func(values []string, value string) bool {
		for _, candidate := range values {
			if candidate == value {
				return true
			}
		}
		return false
	}
	if effort != "" && len(m.ReasoningEfforts) > 0 && !contains(m.ReasoningEfforts, effort) {
		return fmt.Errorf("reasoning effort is not supported by model metadata")
	}
	if len(m.ToolAPIFormats) > 0 && !contains(m.ToolAPIFormats, format) {
		return fmt.Errorf("tool API format is not supported by model metadata")
	}
	return nil
}

func ParseModelCatalog(raw []byte) (*ModelCatalog, error) {
	if len(raw) > 16<<20 {
		return nil, fmt.Errorf("model catalog exceeds size limit")
	}
	var catalog ModelCatalog
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&catalog); err != nil {
		return nil, fmt.Errorf("invalid model catalog: %w", err)
	}
	var extra any
	if dec.Decode(&extra) != io.EOF || catalog.SchemaVersion != ModelCatalogVersion || catalog.Models == nil {
		return nil, fmt.Errorf("invalid model catalog schema")
	}
	for key, metadata := range catalog.Models {
		if key != metadata.Provider+"/"+metadata.Model {
			return nil, fmt.Errorf("model catalog identity mismatch")
		}
		if err := metadata.Validate(); err != nil {
			return nil, fmt.Errorf("model %s: %w", key, err)
		}
	}
	sum := sha256.Sum256(raw)
	catalog.Revision = hex.EncodeToString(sum[:])
	return &catalog, nil
}

func LoadModelCatalog(path string) (*ModelCatalog, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	raw, err := io.ReadAll(io.LimitReader(file, (16<<20)+1))
	if err != nil {
		return nil, err
	}
	return ParseModelCatalog(raw)
}

func (c *ModelCatalog) ResolveModel(provider, model string) (ModelMetadata, error) {
	m, ok := c.Models[provider+"/"+model]
	if !ok {
		return ModelMetadata{}, fmt.Errorf("model is not registered: %s/%s; run thinker model register", provider, model)
	}
	// Return a deep copy so application configuration cannot mutate the snapshot.
	raw, _ := json.Marshal(m)
	var copy ModelMetadata
	if err := json.Unmarshal(raw, &copy); err != nil {
		return ModelMetadata{}, err
	}
	return copy, nil
}
