"""Google and Together acquisition, official prices, documentation discovery and catalog-driven routes.
Synthetic fixtures in each provider's source format; no network."""
import json
from pathlib import Path
import tempfile
import unittest

from thinker.registry.model_catalog import (discover, ensure_model, lookup, model_key, route_call_id, route_entry,
                                            write_route)
from thinker.registry.model_metadata import (
    ANTHROPIC_DOCS, GOOGLE_PRICING, TOGETHER_DOCS, MetadataError, anthropic_document_ids, parse_anthropic_pricing,
    parse_google_api, parse_google_pricing, parse_openai_pricing, parse_together_document, refresh,
)
from thinker.registry.schema import RegistryCall

OPENAI_PAGE = b"""# Example
Model ID: `ex-6`
`reasoning.effort` supports `low`, `medium`, and `high`.
## Model details
- 1,050,000 context window
- Maximum input tokens: 922,000
- 128,000 max output tokens
## Pricing

Prices are per 1M tokens.

### Text tokens

| Metric | Price | Unit |
| --- | ---: | --- |
| Input | $2 | 1M tokens |
| Cached input | $0.1 | 1M tokens |
| Output | $10 | 1M tokens |

- For requests with more than 272K input tokens, input and cache rates double.

## Endpoints
"""
ANTHROPIC_PAGE = b"""| Feature | Claude One | Claude Two |
| :---- | :---- | :---- |
| [Pricing](https://example.invalid) | $8 / input MTok, $40 / output MTok | From $0.10 / input MTok, From $0.50 / output MTok |
| Claude API ID | `claude-one` | `claude-two` |
| [Context window](https://example.invalid) | 1M tokens | 1M tokens |
| Max output | 128K tokens | 128K tokens |
"""
GOOGLE_PAGE = b"""## Gemini Ex Pro  {% id="gemini-ex-pro" %}

{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Not available
  * $2.00, prompts <= 200k tokens
  $4.00, prompts > 200k tokens

  ---

  * Output price (including thinking tokens)
  * Not available
  * $12.00, prompts <= 200k tokens
  $18.00, prompts > 200k

  ---

  * Context caching price
  * Not available
  * $0.20, prompts <= 200k tokens
  {% /table %}

## Gemini Ex Flash  {% id="gemini-ex-flash" %}
"""
GOOGLE_API = {"name": "models/gemini-ex-pro", "version": "ex-pro-01", "inputTokenLimit": 1048576,
              "outputTokenLimit": 65536, "thinking": True, "supportedGenerationMethods": ["generateContent"]}
TOGETHER_PAGE = b"""| Organization | Model name | API model string | Context length | Input pricing (per 1M tokens) | Cached input pricing (per 1M tokens) | Output pricing (per 1M tokens) | Quantization | Function calling | Structured outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z.ai | GLM-9 | zai-org/GLM-9 | 1048575 | \\$1.40 | \\$0.26 | \\$4.40 | FP4 | Yes | Yes |
| Qwen | Qwen9 Max | Qwen/Qwen9-Max | - | \\$2.50 | \\$0.50 | \\$7.50 | - | Yes | Yes |
"""


def fake(pages):
    def fetcher(url, headers):
        for prefix, body in pages.items():
            if url.startswith(prefix):
                if isinstance(body, Exception):
                    raise body
                return body if isinstance(body, bytes) else json.dumps(body).encode()
        raise MetadataError("Metadata source returned HTTP 404")
    return fetcher


class Prices(unittest.TestCase):
    def test_openai_standard_text_prices_and_their_stated_conditions(self):
        p = parse_openai_pricing(OPENAI_PAGE)
        self.assertEqual((p["input_per_1m"], p["cached_input_per_1m"], p["output_per_1m"]), (2.0, 0.1, 10.0))
        self.assertIn("272K", p["conditions"][0])
        self.assertIsNone(parse_openai_pricing(b"# no pricing here\n"))      # unknown, not zero

    def test_anthropic_exact_column_and_no_lower_bound_prices(self):
        self.assertEqual(parse_anthropic_pricing(ANTHROPIC_PAGE, "claude-one")["output_per_1m"], 40.0)
        self.assertIsNone(parse_anthropic_pricing(ANTHROPIC_PAGE, "claude-two"))   # "From $..." is not a price
        self.assertEqual(anthropic_document_ids(ANTHROPIC_PAGE), ["claude-one", "claude-two"])

    def test_google_first_tier_is_the_price_and_tiers_are_conditions(self):
        p = parse_google_pricing(GOOGLE_PAGE, "gemini-ex-pro")
        self.assertEqual((p["input_per_1m"], p["output_per_1m"], p["cached_input_per_1m"]), (2.0, 12.0, 0.2))
        self.assertIn("input: $4.00, prompts > 200k tokens", p["conditions"])
        self.assertIsNone(parse_google_pricing(GOOGLE_PAGE, "gemini-ex-flash"))     # section without a table
        self.assertIsNone(parse_google_pricing(GOOGLE_PAGE, "gemini-absent"))

    def test_together_row_context_prices_and_capabilities(self):
        r = parse_together_document(TOGETHER_PAGE, "zai-org/GLM-9")
        self.assertEqual(r["context_window_tokens"], 1048575)
        self.assertEqual((r["pricing"]["input_per_1m"], r["pricing"]["output_per_1m"]), (1.4, 4.4))
        self.assertTrue(r["capabilities"]["function calling"])
        with self.assertRaises(MetadataError):
            parse_together_document(TOGETHER_PAGE, "Qwen/Qwen9-Max")                # no context length: refused
        self.assertEqual(parse_together_document(TOGETHER_PAGE), ["Qwen/Qwen9-Max", "zai-org/GLM-9"])


class Acquisition(unittest.TestCase):
    def test_google_limits_from_its_api_then_price_from_the_pricing_page(self):
        api = "https://generativelanguage.googleapis.com/v1beta/models/gemini-ex-pro"
        r = refresh("google", "gemini-ex-pro", api_key="k", fetcher=fake({api: GOOGLE_API, GOOGLE_PRICING: GOOGLE_PAGE}))
        self.assertEqual((r["context_window_tokens"], r["max_output_tokens"]), (1048576, 65536))
        self.assertEqual(r["pricing"]["input_per_1m"], 2.0)
        self.assertEqual(r["access_status"], "verified")
        with self.assertRaises(MetadataError):
            refresh("google", "gemini-ex-pro", api_key=None, fetcher=fake({GOOGLE_PRICING: GOOGLE_PAGE}))
        with self.assertRaises(MetadataError):
            parse_google_api({**GOOGLE_API, "name": "models/other"}, "gemini-ex-pro")

    def test_together_from_its_public_table_with_a_shared_window(self):
        r = refresh("together", "zai-org/GLM-9", fetcher=fake({TOGETHER_DOCS: TOGETHER_PAGE}))
        self.assertEqual(r["max_output_tokens"], r["context_window_tokens"])
        self.assertTrue(any("shared context" in w for w in r["warnings"]))
        self.assertEqual(model_key("together", "zai-org/GLM-9"), "together/zai-org/GLM-9")

    def test_a_missing_price_stays_absent_with_a_warning(self):
        page = OPENAI_PAGE.split(b"## Pricing")[0]
        r = refresh("openai", "ex-6", fetcher=fake({"https://developers.openai.com/api/docs/models/ex-6.md": page}))
        self.assertNotIn("pricing", r)
        self.assertTrue(any("unknown (not zero)" in w for w in r["warnings"]))


class Discovery(unittest.TestCase):
    def test_documentation_fallback_when_the_credential_is_refused_or_absent(self):
        refused = MetadataError("Metadata source returned HTTP 401")
        d = discover("anthropic", "bad", fetcher=fake({"https://api.anthropic.com": refused,
                                                         ANTHROPIC_DOCS: ANTHROPIC_PAGE}), detailed=True)
        self.assertEqual(d["models"], ["claude-one", "claude-two"])
        self.assertIn("401", d["warning"])
        self.assertEqual(discover("together", None, fetcher=fake({TOGETHER_DOCS: TOGETHER_PAGE})),
                         ["Qwen/Qwen9-Max", "zai-org/GLM-9"])
        with self.assertRaises(MetadataError):
            discover("openai", None, fetcher=fake({}))

    def test_google_api_lists_generate_content_models_only(self):
        listing = {"models": [GOOGLE_API, {"name": "models/embed-x", "supportedGenerationMethods": ["embedContent"]}]}
        self.assertEqual(discover("google", "k", fetcher=fake({"https://generativelanguage.googleapis.com": listing})),
                         ["gemini-ex-pro"])


class Routes(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.catalog = self.dir / "catalog.json"

    def register(self, provider, model, pages, key=None):
        ensure_model(provider, model, catalog_path=self.catalog, api_key=key, fetcher=fake(pages), mode="refresh")
        return lookup(self.catalog, provider, model)[0]

    def test_a_route_is_priced_from_the_catalog_and_loads_as_a_registry_call(self):
        rec = self.register("openai", "ex-6", {"https://developers.openai.com/api/docs/models/ex-6.md": OPENAI_PAGE})
        entry = route_entry(rec, call_id="openai:ex-6-medium.chat", reasoning_effort="medium")
        import yaml
        call = RegistryCall(**yaml.safe_load("calls:\n" + entry)["calls"][0])
        self.assertEqual((call.price.input_per_1k, call.price.output_per_1k), (0.002, 0.01))
        self.assertEqual((call.limits.max_input_tokens, call.limits.max_output_tokens), (922000, 128000))
        self.assertEqual(call.reasoning_effort, "medium")
        with self.assertRaises(MetadataError):
            route_entry(rec, reasoning_effort="xhigh")                        # not a listed effort

    def test_no_route_without_an_official_price_and_together_needs_an_output_cap(self):
        page = OPENAI_PAGE.split(b"## Pricing")[0]
        rec = self.register("openai", "ex-6", {"https://developers.openai.com/api/docs/models/ex-6.md": page})
        with self.assertRaises(MetadataError):
            route_entry(rec)
        tog = self.register("together", "zai-org/GLM-9", {TOGETHER_DOCS: TOGETHER_PAGE})
        with self.assertRaises(MetadataError):
            route_entry(tog)
        self.assertIn("max_output_tokens: 32768 }", route_entry(tog, max_output_tokens=32768))
        self.assertEqual(route_call_id("together", "zai-org/GLM-9"), "together:glm-9.chat")

    def test_write_route_replaces_by_call_id_and_keeps_hand_comments(self):
        registry = self.dir / "registry.yaml"
        registry.write_text('version: "1"\ncalls:\n  # hand-written section note\n  - call_id: "together:glm-9.chat"\n'
                            '    provider: "together"\n    model_id: "zai-org/GLM-9"\n')
        tog = self.register("together", "zai-org/GLM-9", {TOGETHER_DOCS: TOGETHER_PAGE})
        write_route(registry, route_entry(tog, max_output_tokens=4096))
        write_route(registry, route_entry(tog, max_output_tokens=8192))          # idempotent replacement
        text = registry.read_text()
        self.assertEqual(text.count('call_id: "together:glm-9.chat"'), 1)
        self.assertIn("# hand-written section note", text)
        self.assertIn("max_output_tokens: 8192 }", text)


if __name__ == "__main__":
    unittest.main()
