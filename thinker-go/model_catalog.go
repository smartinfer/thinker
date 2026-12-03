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

const ModelCatalogVersion = "thinker.model-catalog.v2"

// v2 adds tiered prices, cache writes, long-context prices and reasoning_default. A v1 snapshot is a valid v2 one.
const modelCatalogVersionV1 = "thinker.model-catalog.v1"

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
	ReasoningDefault    string                `json:"reasoning_default,omitempty"`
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

// PriceBlock is one set of published prices per 1M tokens. CacheWritePer1M is keyed by cache duration ("5m",
// "1h", "30m", "12h"). LongContext holds the higher prices for prompts above AboveInputTokens.
type PriceBlock struct {
	InputPer1M       float64            `json:"input_per_1m"`
	OutputPer1M      float64            `json:"output_per_1m"`
	CachedInputPer1M *float64           `json:"cached_input_per_1m,omitempty"`
	CacheWritePer1M  map[string]float64 `json:"cache_write_per_1m,omitempty"`
	LongContext      *LongContextPrice  `json:"long_context,omitempty"`
	Conditions       []string           `json:"conditions,omitempty"`
}

type LongContextPrice struct {
	AboveInputTokens int                `json:"above_input_tokens"`
	InputPer1M       float64            `json:"input_per_1m"`
	OutputPer1M      float64            `json:"output_per_1m"`
	CachedInputPer1M *float64           `json:"cached_input_per_1m,omitempty"`
	CacheWritePer1M  map[string]float64 `json:"cache_write_per_1m,omitempty"`
	Conditions       []string           `json:"conditions,omitempty"`
}

// ModelPricing is the provider's published standard price per 1M tokens, plus processing tiers ("batch", "flex",
// "fast", "priority", "ultrafast"), each a PriceBlock. Absent means unknown, never zero. Conditions are the
// provider's stated tiers or surcharges, verbatim.
type ModelPricing struct {
	Currency string `json:"currency"`
	PriceBlock
	Tiers map[string]PriceBlock `json:"tiers,omitempty"`
}

var tierName = regexp.MustCompile(`^[a-z][a-z0-9_]{0,31}$`)
var cacheDuration = regexp.MustCompile(`^[0-9]+[mh]$`)

func validPrices(input, output float64, cached *float64, writes map[string]float64) bool {
	if input < 0 || output < 0 || (cached != nil && *cached < 0) {
		return false
	}
	for k, v := range writes {
		if !cacheDuration.MatchString(k) || v < 0 {
			return false
		}
	}
	return true
}

func (b PriceBlock) valid() bool {
	if !validPrices(b.InputPer1M, b.OutputPer1M, b.CachedInputPer1M, b.CacheWritePer1M) {
		return false
	}
	if l := b.LongContext; l != nil && (l.AboveInputTokens <= 0 || !validPrices(l.InputPer1M, l.OutputPer1M, l.CachedInputPer1M, l.CacheWritePer1M)) {
		return false
	}
	return true
}

func (p ModelPricing) valid() bool {
	if p.Currency != "USD" || !p.PriceBlock.valid() {
		return false
	}
	for name, tier := range p.Tiers {
		if !tierName.MatchString(name) || !tier.valid() {
			return false
		}
	}
	return true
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
	if p := m.Pricing; p != nil && !p.valid() {
		return fmt.Errorf("invalid model pricing")
	}
	if m.ReasoningDefault != "" && len(m.ReasoningEfforts) > 0 {
		found := false
		for _, e := range m.ReasoningEfforts {
			found = found || e == m.ReasoningDefault
		}
		if !found {
			return fmt.Errorf("invalid reasoning default")
		}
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
	if dec.Decode(&extra) != io.EOF || (catalog.SchemaVersion != ModelCatalogVersion && catalog.SchemaVersion != modelCatalogVersionV1) || catalog.Models == nil {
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
