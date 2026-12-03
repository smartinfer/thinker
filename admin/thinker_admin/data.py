"""Read-only view of what Thinker has registered: route catalog (spec/registry.yaml) joined with the model
metadata catalog (~/.cache/thinker/models/catalog.json). Uses Thinker's public loaders, so the admin sees exactly
what Thinker validates. Never reads credentials or environment variables."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from thinker.registry.loader import load_catalog
from thinker.registry.model_catalog import DEFAULT_PATH as CATALOG_PATH, read_snapshot

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "spec" / "registry.yaml"
PROVIDER_ALIASES = {"gemini": "google"}          # route provider name -> model catalog provider name
UNPAID = {"local", "mlx", "fake", "ollama"}       # providers that do not bill


def _per_1m(per_1k):
    return None if per_1k is None else round(per_1k * 1000, 6)


def _route(call) -> dict:
    return {"call_id": call.call_id, "kind": call.kind, "modality": call.modality, "adapter": call.adapter,
            "payload_style": call.payload_style, "endpoint": call.endpoint, "caps": list(call.caps),
            "aliases": list(call.aliases), "max_input_tokens": call.limits.max_input_tokens,
            "max_output_tokens": call.limits.max_output_tokens, "default_output_tokens": call.max_output_tokens,
            "reasoning_effort": call.reasoning_effort, "token_limit_field": call.token_limit_field,
            "price_input_per_1m": _per_1m(call.price.input_per_1k),
            "price_output_per_1m": _per_1m(call.price.output_per_1k)}


def _flags(provider: str, meta: dict | None, routes: list[dict]) -> list[str]:
    flags = []
    # the model catalog covers paid text models: local/MLX models and image or embedding routes have no vendor facts
    if meta is None and provider not in UNPAID and any(r["kind"] == "chat" for r in routes):
        flags.append("no catalog metadata")
    if not routes:
        flags.append("registered, not routed")
    pricing = (meta or {}).get("pricing")
    if meta is not None and not pricing:
        flags.append("price unknown")
    for r in routes:
        if r["kind"] != "chat":
            continue
        if provider not in UNPAID and not r["price_input_per_1m"] and not r["price_output_per_1m"]:
            flags.append(f"{r['call_id']}: priced at zero")
        elif pricing and (abs((r["price_input_per_1m"] or 0) - pricing["input_per_1m"]) > 1e-6
                          or abs((r["price_output_per_1m"] or 0) - pricing["output_per_1m"]) > 1e-6):
            flags.append(f"{r['call_id']}: route price differs from catalog")
    return flags


def load(registry_path: Path = REGISTRY_PATH, catalog_path: Path = CATALOG_PATH) -> dict:
    registry_path, catalog_path = Path(registry_path), Path(catalog_path)
    routes = load_catalog(str(registry_path))[0].calls
    catalog, revision, catalog_error = {}, None, None
    if catalog_path.exists():
        try:
            snapshot, revision = read_snapshot(catalog_path)
            catalog = snapshot["models"]
        except Exception as exc:  # noqa: BLE001 - shown on the page, never fatal
            catalog_error = str(exc)
    else:
        catalog_error = "no model catalog yet (run: thinker model register ...)"

    models: dict[str, dict] = {}
    for call in routes:
        provider = PROVIDER_ALIASES.get(call.provider, call.provider)
        key = f"{provider}/{call.model_id}"
        entry = models.setdefault(key, {"provider": provider, "model": call.model_id, "metadata": catalog.get(key),
                                        "routes": []})
        entry["routes"].append(_route(call))
    for key, record in catalog.items():
        models.setdefault(key, {"provider": record["provider"], "model": record["model"], "metadata": record,
                                "routes": []})
    for entry in models.values():
        entry["flags"] = _flags(entry["provider"], entry["metadata"], entry["routes"])

    providers: dict[str, dict] = {}
    for entry in models.values():
        p = providers.setdefault(entry["provider"], {"name": entry["provider"], "models": 0, "routes": 0,
                                                     "registered": 0, "flagged": 0})
        p["models"] += 1
        p["routes"] += len(entry["routes"])
        p["registered"] += entry["metadata"] is not None
        p["flagged"] += bool(entry["flags"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "registry": {"path": str(registry_path), "sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
                     "routes": len(routes)},
        "catalog": {"path": str(catalog_path), "revision": revision, "models": len(catalog), "error": catalog_error},
        "providers": sorted(providers.values(), key=lambda p: p["name"]),
        "models": sorted(models.values(), key=lambda m: (m["provider"], m["model"])),
    }
