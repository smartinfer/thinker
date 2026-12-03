"""Tiered prices, cache writes, long-context prices and reasoning levels from each provider's official pages.
Synthetic fixtures in each provider's source format; no network."""
import json
from pathlib import Path
import tempfile
import unittest

from thinker.registry.model_catalog import VERSION, lookup, publish, read_snapshot
from thinker.registry.model_metadata import (
    ANTHROPIC_DOCS, ANTHROPIC_EFFORT, ANTHROPIC_PRICING, OPENAI_PRICING, TOGETHER_BATCH, TOGETHER_DOCS, MetadataError,
    anthropic_overview_facts, openai_full_pricing, parse_anthropic_efforts, parse_anthropic_prices,
    parse_google_pricing, parse_google_thinking, parse_openai_pricing, parse_openai_tiers, refresh,
    together_batch_tier, validate,
)
from thinker.tests.test_model_catalog_providers import OPENAI_PAGE, TOGETHER_PAGE, fake

OVERVIEW = b"""| Feature | Claude Big | Claude Small |
| :---- | :---- | :---- |
| Model page | [Claude Big 9](https://example.invalid) | [Claude Small 9](https://example.invalid) |
| [Pricing](https://example.invalid) | $4 / input MTok, $20 / output MTok | From $0.10 / input MTok, From $0.50 / output MTok |
| Claude API ID | `claude-big-9` | `claude-small-9` |
| [Default effort](https://example.invalid) | `medium` | `high` |
| [Context window](https://example.invalid) | 1M tokens | 1M tokens |
| Max output | 128K tokens | 128K tokens |
"""
PRICING = b"""## Model pricing

| Model | Base input tokens | 5m cache writes | 1h cache writes | Cache hits and refreshes | Output tokens |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Claude Big 9 | $4 / MTok | $5 / MTok | $8 / MTok | $0.20 / MTok<sup>2</sup> | $20 / MTok |
| Claude Big 9.1 ([limited availability](https://example.invalid)) | $9 / MTok | $9 / MTok | $9 / MTok | $9 / MTok | $9 / MTok |
| Claude Small 9 (for prompts up to 100,000 tokens) | $0.10 / MTok | $0.125 / MTok | $0.20 / MTok | $0.01 / MTok | $0.50 / MTok |
| Claude Small 9 (for prompts over 100,000 tokens) | $0.50 / MTok | $0.625 / MTok | $1 / MTok | $0.05 / MTok | $2.50 / MTok |

### Data residency pricing

For Claude 4.6 and later models, specifying US-only inference through the `inference_geo` parameter incurs a 1.1x multiplier on all token pricing categories, including input tokens.

### Fast mode pricing

| Model | Input | Output |
| ----- | ----- | ----- |
| Claude Big 9 | $8 USD / MTok | $40 USD / MTok |

* [Prompt caching multipliers](https://example.invalid) apply on top of fast mode pricing.

### Batch processing

| Model | Batch input | Batch output |
| :---- | :---- | :---- |
| Claude Big 9 | $2 / MTok | $10 / MTok |
| Claude Small 9 (for prompts up to 100,000 tokens) | $0.05 / MTok | $0.25 / MTok |
| Claude Small 9 (for prompts over 100,000 tokens) | $0.25 / MTok | $1.25 / MTok |
"""
EFFORT = b"""| Level | Description | Typical use case |
| ----- | ----- | ----- |
| `max` | Absolute maximum. Available on Claude Big 9 and Claude Huge 9. | deepest |
| `xhigh` | Extended capability. Available on Claude Huge 9. | long |
| `high` | Spends as many tokens as needed. The default on every model. | complex |
| `medium` | Balanced. | agentic |
| `low` | Most efficient. | simple |

| Status | Cloud platforms | Models |
| ----- | ----- | ----- |
| Available | All supported platforms | [Claude Big 9](https://example.invalid), [Claude Huge 9](https://example.invalid) |
"""
OPENAI_TIERS = b"""# Pricing

### Standard pricing data

| Model | Short context input | Short context output | Short context cached input | Short context 30m write | Short context 12h write | Long context input | Long context output | Long context cached input | Long context 30m write | Long context 12h write |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ex-6 | $2.00 | $10.00 | $0.10 | $2.50 | $5.00 | $4.00 | $15.00 | $0.20 | $5.00 | $10.00 |

| Model | Input | Output | Cached input |
| --- | --- | --- | --- |
| ex-5 (<272K context length) | $1.25 | $10.00 | - |

### Fast pricing data

| Model | Short context input | Short context output | Short context cached input | Short context 30m write | Short context 12h write | Long context input | Long context output | Long context cached input | Long context 30m write | Long context 12h write |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ex-6 | $4.00 | $20.00 | $0.20 | $5.00 | $10.00 | - | - | - | - | - |

Short context: \xe2\x89\xa4272K input tokens. Long context: >272K input tokens.

### Grouped Pricing Table data

| Model | Input | Output | Cached input |
| --- | --- | --- | --- |
| ex-6 | $99 | $99 | $99 |
"""
GOOGLE_TABS = b"""## Gemini Ex  {% id="gemini-ex" %}

{% tabs %}
  {% tab title="Standard" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Not available
  * $3.00

  ---

  * Output price (including thinking tokens)
  * Not available
  * $15.00

  ---

  * Context caching price
  * Not available
  * $0.15
  {% /table %}
  {% /tab %}

  {% tab title="Batch" %}
  {% table %}
  * Feature
  * Free Tier
  * Paid Tier, per 1M tokens in USD

  ---

  * Input price
  * Not available
  * $1.50

  ---

  * Output price (including thinking tokens)
  * Not available
  * $7.50
  {% /table %}
  {% /tab %}
{% /tabs %}
"""
GOOGLE_THINKING = b"""| Model | Default Thinking | Levels Supported |
| --- | --- | --- |
| gemini-ex | On (high) | low, medium, high, xhigh |
| gemini-old | Off | low, medium, high |
"""
TOGETHER_BATCH_PAGE = b"""### Discounted models

Selected serverless models run at 50% off batch rates:

| Model ID |
| - |
| `zai-org/GLM-9` |

Models not listed run at standard rates.

## Run your first batch job
"""


class Anthropic(unittest.TestCase):
    def test_overview_gives_display_name_and_default_effort(self):
        self.assertEqual(anthropic_overview_facts(OVERVIEW, "claude-big-9"),
                         {"name": "Claude Big 9", "reasoning_default": "medium"})

    def test_pricing_page_cache_writes_tiers_and_conditions(self):
        p = parse_anthropic_prices(PRICING, "Claude Big 9")
        self.assertEqual((p["input_per_1m"], p["output_per_1m"], p["cached_input_per_1m"]), (4.0, 20.0, 0.2))
        self.assertEqual(p["cache_write_per_1m"], {"5m": 5.0, "1h": 8.0})
        self.assertEqual((p["tiers"]["batch"]["input_per_1m"], p["tiers"]["fast"]["output_per_1m"]), (2.0, 40.0))
        self.assertIn("1.1x", p["conditions"][0])
        self.assertIn("on top of fast mode", p["tiers"]["fast"]["conditions"][0])
        self.assertIsNone(parse_anthropic_prices(PRICING, "Claude Absent 9"))

    def test_prompt_length_rows_become_long_context(self):
        p = parse_anthropic_prices(PRICING, "Claude Small 9")
        self.assertEqual((p["input_per_1m"], p["long_context"]["above_input_tokens"]), (0.1, 100000))
        self.assertEqual((p["long_context"]["input_per_1m"], p["long_context"]["cache_write_per_1m"]["1h"]), (0.5, 1.0))
        self.assertEqual(p["tiers"]["batch"]["input_per_1m"], 0.05)
        self.assertNotIn("fast", p["tiers"])

    def test_effort_levels_per_model(self):
        self.assertEqual(parse_anthropic_efforts(EFFORT, "Claude Big 9"), ["low", "medium", "high", "max"])
        self.assertEqual(parse_anthropic_efforts(EFFORT, "Claude Huge 9"), ["low", "medium", "high", "xhigh", "max"])
        self.assertIsNone(parse_anthropic_efforts(EFFORT, "Claude Small 9"))    # not an effort model

    def test_refresh_combines_overview_pricing_and_effort(self):
        r = refresh("anthropic", "claude-big-9", fetcher=fake(
            {ANTHROPIC_DOCS: OVERVIEW, ANTHROPIC_PRICING: PRICING, ANTHROPIC_EFFORT: EFFORT}))
        self.assertEqual(r["pricing"]["tiers"]["fast"]["input_per_1m"], 8.0)
        self.assertEqual((r["reasoning_efforts"][-1], r["reasoning_default"]), ("max", "medium"))
        self.assertIn(ANTHROPIC_PRICING, r["field_sources"]["pricing"])
        self.assertEqual(len(r["sources"]), 3)

    def test_disagreeing_pages_leave_the_price_unknown(self):
        page = PRICING.replace(b"| Claude Big 9 | $4 / MTok", b"| Claude Big 9 | $5 / MTok")
        r = refresh("anthropic", "claude-big-9", fetcher=fake(
            {ANTHROPIC_DOCS: OVERVIEW, ANTHROPIC_PRICING: page, ANTHROPIC_EFFORT: EFFORT}))
        self.assertNotIn("pricing", r)
        self.assertTrue(any("disagree" in w for w in r["warnings"]))

    def test_a_missing_enrichment_page_keeps_the_overview_price(self):
        r = refresh("anthropic", "claude-big-9", fetcher=fake({ANTHROPIC_DOCS: OVERVIEW}))
        self.assertEqual(r["pricing"], {"currency": "USD", "input_per_1m": 4.0, "output_per_1m": 20.0})
        self.assertNotIn("reasoning_efforts", r)
        self.assertTrue(any("HTTP 404" in w for w in r["warnings"]))


class OpenAI(unittest.TestCase):
    def test_tier_tables_with_cache_writes_and_long_context(self):
        tiers = parse_openai_tiers(OPENAI_TIERS, "ex-6")
        self.assertEqual(sorted(tiers), ["fast", "standard"])                  # "Grouped" tables are not tiers
        std = tiers["standard"]
        self.assertEqual(std["cache_write_per_1m"], {"30m": 2.5, "12h": 5.0})
        self.assertEqual(std["long_context"]["above_input_tokens"], 272000)
        self.assertNotIn("long_context", tiers["fast"])                          # "-" is unknown, not zero
        self.assertEqual(parse_openai_tiers(OPENAI_TIERS, "ex-5")["standard"], {"input_per_1m": 1.25, "output_per_1m": 10.0})

    def test_stated_multipliers_fill_tiers_without_a_table(self):
        page = parse_openai_pricing(OPENAI_PAGE.replace(
            b"- For requests", b"- Fast mode prices are 2x Standard. Batch and Flex prices are 50% lower than Standard.\n- For requests"))
        pricing, warnings = openai_full_pricing(page, parse_openai_tiers(OPENAI_TIERS, "ex-6"))
        self.assertEqual(warnings, [])
        self.assertEqual(pricing["tiers"]["fast"]["input_per_1m"], 4.0)          # the table wins over the sentence
        self.assertNotIn("conditions", pricing["tiers"]["fast"])
        self.assertEqual(pricing["tiers"]["batch"]["cache_write_per_1m"]["12h"], 2.5)
        self.assertIn("derived from the model page", pricing["tiers"]["flex"]["conditions"][0])

    def test_a_disagreeing_pricing_page_is_not_merged(self):
        page = parse_openai_pricing(OPENAI_PAGE)
        pricing, warnings = openai_full_pricing(page, parse_openai_tiers(OPENAI_TIERS.replace(b"| ex-6 | $2.00", b"| ex-6 | $3.00"), "ex-6"))
        self.assertNotIn("cache_write_per_1m", pricing)
        self.assertTrue(warnings)

    def test_refresh_records_the_default_effort_and_the_pricing_page(self):
        page = OPENAI_PAGE.replace(b"`medium`, and", b"`medium` (default), and")
        r = refresh("openai", "ex-6", fetcher=fake({"https://developers.openai.com/api/docs/models/ex-6.md": page,
                                                    OPENAI_PRICING: OPENAI_TIERS}))
        self.assertEqual(r["reasoning_default"], "medium")
        self.assertEqual(r["pricing"]["long_context"]["output_per_1m"], 15.0)
        self.assertIn(OPENAI_PRICING, r["field_sources"]["pricing"])


class GoogleAndTogether(unittest.TestCase):
    def test_google_tabs_become_tiers(self):
        p = parse_google_pricing(GOOGLE_TABS, "gemini-ex")
        self.assertEqual((p["input_per_1m"], p["tiers"]["batch"]["output_per_1m"]), (3.0, 7.5))
        self.assertNotIn("cached_input_per_1m", p["tiers"]["batch"])

    def test_google_thinking_levels_and_default(self):
        self.assertEqual(parse_google_thinking(GOOGLE_THINKING, "gemini-ex"),
                         {"reasoning_efforts": ["low", "medium", "high", "xhigh"], "reasoning_default": "high"})
        self.assertEqual(parse_google_thinking(GOOGLE_THINKING, "gemini-old"),
                         {"reasoning_efforts": ["low", "medium", "high"]})       # "Off" is not a level
        self.assertEqual(parse_google_thinking(GOOGLE_THINKING, "gemini-absent"), {})

    def test_together_batch_discount_or_standard_rates(self):
        standard = {"currency": "USD", "input_per_1m": 1.4, "output_per_1m": 4.4}
        self.assertEqual(together_batch_tier(TOGETHER_BATCH_PAGE, "zai-org/GLM-9", standard)["input_per_1m"], 0.7)
        other = together_batch_tier(TOGETHER_BATCH_PAGE, "Qwen/Qwen9", standard)
        self.assertEqual(other["output_per_1m"], 4.4)
        self.assertIn("standard rates", other["conditions"][0])
        self.assertIsNone(together_batch_tier(b"# nothing stated\n", "Qwen/Qwen9", standard))

    def test_together_refresh_adds_the_batch_tier(self):
        r = refresh("together", "zai-org/GLM-9", fetcher=fake({TOGETHER_DOCS: TOGETHER_PAGE, TOGETHER_BATCH: TOGETHER_BATCH_PAGE}))
        self.assertEqual(r["pricing"]["tiers"]["batch"]["output_per_1m"], 2.2)


class Contract(unittest.TestCase):
    def record(self, **pricing):
        return {"provider": "openai", "model": "ex-6", "context_window_tokens": 400000, "max_output_tokens": 128000,
                "fetched_at": "2026-12-03T00:00:00Z", "sources": [{"url": "https://x", "sha256": "a" * 64, "kind": "official_docs"}],
                "pricing": {"currency": "USD", "input_per_1m": 2.0, "output_per_1m": 10.0, **pricing}}

    def test_validation_of_tiers_writes_and_long_context(self):
        validate(self.record(cache_write_per_1m={"5m": 2.5}, tiers={"batch": {"input_per_1m": 1, "output_per_1m": 5}},
                             long_context={"above_input_tokens": 272000, "input_per_1m": 4, "output_per_1m": 15}), "openai", "ex-6")
        for bad in ({"tiers": {"Batch!": {"input_per_1m": 1, "output_per_1m": 5}}},
                    {"tiers": {"batch": {"input_per_1m": 1}}},
                    {"cache_write_per_1m": {"forever": 1.0}},
                    {"long_context": {"input_per_1m": 4, "output_per_1m": 15}},
                    {"tiers": {"batch": {"input_per_1m": -1, "output_per_1m": 5}}}):
            with self.assertRaises(MetadataError):
                validate(self.record(**bad), "openai", "ex-6")
        with self.assertRaises(MetadataError):
            validate({**self.record(), "reasoning_efforts": ["low"], "reasoning_default": "high"}, "openai", "ex-6")

    def test_v1_snapshots_read_and_publishing_writes_v2(self):
        path = Path(tempfile.mkdtemp()) / "catalog.json"
        path.write_text(json.dumps({"schema_version": "thinker.model-catalog.v1", "models": {"openai/ex-6": self.record()}}))
        snapshot, _ = read_snapshot(path)
        publish(path, snapshot)
        self.assertEqual(json.loads(path.read_text())["schema_version"], VERSION)
        self.assertEqual(VERSION, "thinker.model-catalog.v2")
        self.assertEqual(lookup(path, "openai", "ex-6")[0]["pricing"]["input_per_1m"], 2.0)


if __name__ == "__main__":
    unittest.main()
