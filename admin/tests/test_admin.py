"""Thinker admin: the data join and the read-only loopback service. Synthetic registry and catalog; no network."""
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

from thinker_admin import data, server

REGISTRY = """version: "1"
calls:
  - call_id: "openai:ex-6.chat"
    provider: "openai"
    model_id: "ex-6"
    kind: "chat"
    modality: "text"
    caps: ["model_turn_v1","tools"]
    limits: { max_input_tokens: 922000, max_output_tokens: 128000 }
    price: { input_per_1k: 0.002, output_per_1k: 0.01 }
    adapter: "openai"
    payload_style: "chat_completions_v1"
    reasoning_effort: "medium"
    aliases: ["openai:ex"]
  - call_id: "gemini:gem-x.chat"
    provider: "gemini"
    model_id: "gem-x"
    kind: "chat"
    modality: "text"
    limits: { max_input_tokens: 1048576, max_output_tokens: 65536 }
    price: { input_per_1k: 0.0, output_per_1k: 0.0 }
    adapter: "gemini"
    payload_style: "generateContent_v1beta"
"""


def record(provider, model, pricing=None):
    r = {"provider": provider, "model": model, "context_window_tokens": 1050000, "max_output_tokens": 128000,
         "fetched_at": "2026-12-03T00:00:00Z", "metadata_status": "verified", "access_status": "verified",
         "inference_status": "untested", "sources": [{"url": "https://example.invalid/m", "sha256": "a" * 64,
                                                       "kind": "official_docs"}]}
    if pricing:
        r["pricing"] = pricing
    return r


class AdminTests(unittest.TestCase):
    def setUp(self):
        d = Path(tempfile.mkdtemp())
        self.registry = d / "registry.yaml"
        self.registry.write_text(REGISTRY)
        self.catalog = d / "catalog.json"
        models = {"openai/ex-6": record("openai", "ex-6", {"currency": "USD", "input_per_1m": 2.0, "output_per_1m": 10.0}),
                  "google/gem-x": record("google", "gem-x"),
                  "together/zai-org/GLM-9": record("together", "zai-org/GLM-9",
                                                   {"currency": "USD", "input_per_1m": 1.4, "output_per_1m": 4.4})}
        self.catalog.write_text(json.dumps({"schema_version": "thinker.model-catalog.v1", "models": models}))

    def test_routes_join_the_catalog_and_gaps_are_flagged(self):
        view = data.load(self.registry, self.catalog)
        by = {m["model"]: m for m in view["models"]}
        self.assertEqual(by["ex-6"]["flags"], [])
        self.assertEqual(by["ex-6"]["routes"][0]["price_input_per_1m"], 2.0)
        self.assertEqual(by["gem-x"]["provider"], "google")                       # route provider gemini -> google
        self.assertIn("price unknown", by["gem-x"]["flags"])
        self.assertIn("gemini:gem-x.chat: priced at zero", by["gem-x"]["flags"])
        self.assertEqual(by["zai-org/GLM-9"]["flags"], ["registered, not routed"])
        self.assertEqual([p["name"] for p in view["providers"]], ["google", "openai", "together"])

    def test_a_missing_catalog_is_reported_not_fatal(self):
        view = data.load(self.registry, self.catalog.with_name("absent.json"))
        self.assertIn("no model catalog", view["catalog"]["error"])
        self.assertTrue(all("no catalog metadata" in m["flags"] for m in view["models"]))   # paid chat routes

    def test_the_service_is_loopback_read_only_and_never_leaks_environment(self):
        os.environ["OPENAI_API_KEY"] = "sk-admin-test-secret"
        srv = server.serve(0, self.registry, self.catalog)
        port = srv.server_address[1]
        self.assertEqual(srv.server_address[0], "127.0.0.1")
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            def get(path, host=f"127.0.0.1:{port}", method="GET"):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                c.request(method, path, headers={"Host": host})
                r = c.getresponse()
                return r.status, r.read(), r.getheader("Content-Security-Policy")
            status, body, csp = get("/")
            self.assertEqual(status, 200)
            self.assertIn(b"Thinker Models", body)
            self.assertIn("default-src 'none'", csp)
            status, body, _ = get("/api/catalog")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["registry"]["routes"], 2)
            self.assertNotIn(b"sk-admin-test-secret", body)
            self.assertEqual(get("/app.js")[0], 200)
            self.assertEqual(get("/", host="evil.example:80")[0], 421)                # DNS rebinding
            self.assertEqual(get("/api/catalog", method="POST")[0], 405)
            self.assertEqual(get("/nope")[0], 404)
        finally:
            srv.shutdown()
            srv.server_close()
            os.environ.pop("OPENAI_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
