from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest

from thinker.registry.model_metadata import (
    MetadataError, parse_anthropic_document, parse_model_api, parse_openai_document,
    refresh, token_count,
)


# Minimal synthetic source-format fixtures, not copies of provider pages.
OPENAI = b'''# Example
Model ID: `example-model`
`reasoning.effort` supports `low`, `medium` (default), and `high`.
Tool calling requires the Responses API.
## Model details
- 1,050,000 context window
- Maximum input tokens: 922,000
- 128,000 max output tokens
## Pricing
- App default: 500,000 context window
'''
ANTHROPIC = b'''| Feature | One | Two |
| :--- | :--- | :--- |
| Claude API ID | `claude-one` | `claude-two` |
| [Context window](https://example.invalid) | 1M tokens | 200K tokens |
| Max output | 128K tokens | 64K tokens |
'''


class MetadataTests(unittest.TestCase):
    def test_openai_exact_identity_limits_and_restrictions(self):
        parsed = parse_openai_document(OPENAI, "example-model")
        self.assertEqual(parsed["context_window_tokens"], 1050000)
        self.assertEqual(parsed["max_input_tokens"], 922000)
        self.assertEqual(parsed["max_output_tokens"], 128000)
        self.assertIn("medium", parsed["reasoning_efforts"])
        self.assertEqual(parsed["tool_api_formats"], ["responses_v1", "openai_responses_v1"])
        with self.assertRaisesRegex(MetadataError, "exact"):
            parse_openai_document(OPENAI, "example-model-2026")

    def test_conflicting_missing_and_changed_document_fail_closed(self):
        for content in (OPENAI.replace(b"## Model details", b"## New layout"),
                        OPENAI.replace(b"- 1,050,000 context window", b"- 1,050,000 context window\n- 200,000 context window"),
                        OPENAI.replace(b"- 128,000 max output tokens", b"unknown")):
            with self.assertRaises(MetadataError):
                parse_openai_document(content, "example-model")

    def test_anthropic_columns_do_not_mix_models(self):
        self.assertEqual(parse_anthropic_document(ANTHROPIC, "claude-two"),
                         {"context_window_tokens": 200000, "max_output_tokens": 64000})
        with self.assertRaises(MetadataError):
            parse_anthropic_document(ANTHROPIC, "claude-two-20261124")
        with self.assertRaises(MetadataError):
            parse_anthropic_document(ANTHROPIC.replace(b"200K tokens", b"200K tokens (1M beta)"), "claude-two")

    def test_anthropic_api_alias_capabilities_and_limits(self):
        parsed = parse_model_api({"id": "claude-one-20260101", "max_input_tokens": 200000,
                                  "max_tokens": 64000, "capabilities": {"effort": {"medium": {"supported": True}}}},
                                 "anthropic", "claude-one")
        self.assertEqual(parsed["resolved_model"], "claude-one-20260101")
        self.assertEqual(parsed["context_window_tokens"], 200000)
        self.assertEqual(parsed["reasoning_efforts"], ["medium"])

    def test_openai_api_omission_uses_document_not_guessed_window(self):
        calls = []
        def fetcher(url, headers):
            calls.append((url, headers))
            return json.dumps({"id": "example-model"}).encode() if "/v1/models/" in url else OPENAI
        result = refresh("openai", "example-model", api_key="credential-must-not-persist", fetcher=fetcher)
        self.assertEqual(result["context_window_tokens"], 1050000)
        self.assertEqual(len(result["sources"]), 2)
        self.assertNotIn("credential-must-not-persist", json.dumps(result))
        self.assertIsNone(calls[1][1])

    def test_api_document_conflict_rejected(self):
        def fetcher(url, headers):
            return json.dumps({"id": "example-model", "context_window_tokens": 200000}).encode() if "/v1/models/" in url else OPENAI
        with self.assertRaisesRegex(MetadataError, "conflict"):
            refresh("openai", "example-model", api_key="test", fetcher=fetcher)

    def test_api_failure_can_use_official_public_docs(self):
        def fetcher(url, headers):
            if "/v1/models/" in url:
                raise MetadataError("Metadata source returned HTTP 401")
            return ANTHROPIC
        result = refresh("anthropic", "claude-one", api_key="test", fetcher=fetcher)
        self.assertEqual(result["context_window_tokens"], 1000000)
        self.assertIn("401", result["warnings"][0])

    def test_anthropic_complete_api_needs_no_scraping(self):
        # Limits never come from the docs when the API is complete; the docs are read only for the price, and an
        # unavailable docs page leaves the price unknown (absent), not zero.
        def fetcher(url, headers):
            if "/v1/models/" not in url:
                raise MetadataError("Metadata source returned HTTP 503")
            return json.dumps({"id": "claude-one", "max_input_tokens": 1000000, "max_tokens": 128000}).encode()
        result = refresh("anthropic", "claude-one", api_key="test", fetcher=fetcher)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["field_sources"]["context_window_tokens"], ["https://api.anthropic.com/v1/models/claude-one"])
        self.assertNotIn("pricing", result)
        self.assertTrue(any("price" in w for w in result["warnings"]))


    def test_invalid_numeric_values_and_unknown_providers(self):
        for value in (True, 0, -1, 3.5, "0", "128K beta", "NaN", "999999999999"):
            with self.subTest(value=value), self.assertRaises(MetadataError):
                token_count(value)
        for model in ("../other", "x?token=secret"):
            with self.assertRaises(MetadataError):
                refresh("openai", model)
        with self.assertRaises(MetadataError):
            refresh("unrecognized", "example-model")


if __name__ == "__main__":
    unittest.main()
