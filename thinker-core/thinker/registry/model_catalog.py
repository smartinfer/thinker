"""Persistent model facts shared by Python and Go consumers.

Registration is explicit; ensure() is a caller-owned initialization fallback.
Inference never invokes discovery. Existing snapshots remain usable offline.
"""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import re
import urllib.parse

from .model_metadata import (MetadataError, API_ROOTS, ANTHROPIC_DOCS, GOOGLE_PRICING, MODEL_ID, PROVIDER_MODEL_ID,
                             TOGETHER_DOCS, anthropic_document_ids, auth_headers, fetch, google_document_ids,
                             parse_together_document, refresh, validate)

VERSION = "thinker.model-catalog.v2"
# v2 adds tiered prices, cache writes, long-context prices and reasoning_default; a v1 snapshot is a valid v2 one
READABLE_VERSIONS = ("thinker.model-catalog.v1", VERSION)
DEFAULT_PATH = Path.home() / ".cache/thinker/models/catalog.json"


def model_key(provider, model):
    if not isinstance(provider, str) or not MODEL_ID.fullmatch(provider) or not isinstance(model, str) or not PROVIDER_MODEL_ID.fullmatch(model):
        raise MetadataError("Invalid provider/model identity")
    return f"{provider}/{model}"


def validate_snapshot(data):
    if not isinstance(data, dict) or set(data) != {"schema_version", "models"} or data["schema_version"] not in READABLE_VERSIONS or not isinstance(data["models"], dict):
        raise MetadataError("Invalid Thinker model catalog schema")
    for key, record in data["models"].items():
        if not isinstance(record, dict) or key != model_key(record.get("provider"), record.get("model")):
            raise MetadataError("Model catalog identity mismatch")
        validate(record, record["provider"], record["model"])
    return data


def read_snapshot(path):
    try:
        raw = Path(path).read_bytes()
        if len(raw) > 16 * 1024 * 1024:
            raise MetadataError("Model catalog exceeds size limit")
        data = validate_snapshot(json.loads(raw))
    except (OSError, ValueError, TypeError) as exc:
        raise MetadataError(f"Cannot load Thinker model catalog: {exc}") from None
    return data, hashlib.sha256(raw).hexdigest()


def atomic_write(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def catalog_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(path, data):
    data = {**data, "schema_version": VERSION}
    validate_snapshot(data)
    raw = (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    revision = hashlib.sha256(raw).hexdigest()
    history = Path(path).parent / "snapshots" / (revision + ".json")
    # Never modify an existing immutable revision.
    if history.exists():
        if history.read_bytes() != raw:
            raise MetadataError("Snapshot revision collision")
    else:
        atomic_write(history, raw)
    atomic_write(path, raw)
    return revision


def lookup(path, provider, model):
    snapshot, revision = read_snapshot(path)
    key = model_key(provider, model)
    if key not in snapshot["models"]:
        raise MetadataError(f"Model is not registered: {key}; run thinker model register")
    return deepcopy(snapshot["models"][key]), revision


def input_budget(record, output, safety=512):
    validate(record, record["provider"], record["model"])
    if type(output) is not int or type(safety) is not int or not 0 < output <= record["max_output_tokens"] or safety < 0:
        raise MetadataError("Invalid output or safety budget")
    remaining = min(record["context_window_tokens"] - output,
                    record.get("max_input_tokens") or record["context_window_tokens"]) - safety
    if remaining <= 0:
        raise MetadataError("No input capacity remains")
    return remaining


def validate_request(record, output, *, safety=512, effort="", api_format=""):
    input_budget(record, output, safety)
    if effort and record.get("reasoning_efforts") and effort not in record["reasoning_efforts"]:
        raise MetadataError("Reasoning effort is not supported by model metadata")
    if record.get("tool_api_formats") and api_format not in record["tool_api_formats"]:
        raise MetadataError("Tool API format is not supported by model metadata")


def ensure_model(provider, model, *, catalog_path=DEFAULT_PATH, api_key=None, mode="auto", fetcher=fetch, explicit=None):
    """Return an existing record, or register once under an interprocess lock.

    auto uses even an old valid snapshot; refresh is explicit; offline never
    performs discovery. A failed refresh leaves the published catalog intact.
    """
    if mode not in ("auto", "refresh", "offline"):
        raise MetadataError("Invalid model metadata mode")
    key = model_key(provider, model)
    path = Path(catalog_path)
    # Read-only consumers need neither a writable catalog nor a lock.
    if explicit is None and mode != "refresh" and path.exists():
        snapshot, _ = read_snapshot(path)
        if key in snapshot["models"]:
            return deepcopy(snapshot["models"][key])
    if mode == "offline":
        raise MetadataError(f"Model is not registered in the offline catalog: {key}")
    with catalog_lock(path):
        snapshot = read_snapshot(path)[0] if path.exists() else {"schema_version": VERSION, "models": {}}
        if explicit is None and mode == "auto" and key in snapshot["models"]:
            return deepcopy(snapshot["models"][key])
        record = validate(deepcopy(explicit), provider, model) if explicit is not None else refresh(provider, model, api_key=api_key, fetcher=fetcher)
        snapshot["models"][key] = record
        publish(path, snapshot)
        return deepcopy(record)


def refresh_registered(path, *, credentials=None, fetcher=fetch):
    credentials = credentials or {}
    with catalog_lock(path):
        snapshot, _ = read_snapshot(path)
        for key, record in snapshot["models"].items():
            if record.get("metadata_status") == "explicit":
                continue  # An explicit deployment override is not a vendor fact.
            snapshot["models"][key] = refresh(record["provider"], record["model"], api_key=credentials.get(record["provider"]), fetcher=fetcher)
        return publish(path, snapshot)


def inspect_model(path, provider, model):
    record, revision = lookup(path, provider, model)
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(record["fetched_at"].replace("Z", "+00:00"))).total_seconds()
    return {"metadata": record, "catalog_revision": revision, "age_seconds": max(0, age), "refresh_recommended": age > 86400}


def discover(provider, api_key, *, fetcher=fetch, detailed=False):
    """List accessible candidates without inventing metadata or activating routes.

    With a working credential the provider API is the source. Without one (or when it is refused), Anthropic,
    Google and Together fall back to their official public documentation, and the result says so."""
    if provider not in API_ROOTS:
        raise MetadataError("Discovery supports openai, anthropic, google and together")
    warning = None
    if api_key:
        try:
            models = _discover_api(provider, api_key, fetcher)
            return {"models": models, "source": API_ROOTS[provider]} if detailed else models
        except MetadataError as exc:
            if provider == "openai":
                raise
            warning = f"{exc}; listed from public documentation instead"
    elif provider == "openai":
        raise MetadataError("OpenAI discovery requires OPENAI_API_KEY")
    url = {"anthropic": ANTHROPIC_DOCS, "google": GOOGLE_PRICING, "together": TOGETHER_DOCS}[provider]
    raw = fetcher(url, None)
    models = {"anthropic": anthropic_document_ids, "google": google_document_ids,
              "together": lambda r: parse_together_document(r)}[provider](raw)
    if not detailed:
        return models
    return {"models": models, "source": url, **({"warning": warning} if warning else {
        "warning": "no credential: listed from public documentation"})}


def _discover_api(provider, api_key, fetcher):
    headers = auth_headers(provider, api_key)
    result, seen = [], set()
    if provider == "together":                       # one unpaginated list of every model type
        page = json.loads(fetcher(API_ROOTS[provider], headers))
        items = page if isinstance(page, list) else page.get("data", [])
        return sorted({item["id"] for item in items if isinstance(item, dict) and item.get("type") == "chat"})
    if provider == "google":
        url = API_ROOTS[provider] + "?pageSize=1000"
        for _ in range(100):
            page = json.loads(fetcher(url, headers))
            for item in page.get("models", []):
                name = item.get("name", "").removeprefix("models/")
                if "generateContent" in (item.get("supportedGenerationMethods") or []) and name not in seen:
                    model_key(provider, name)
                    result.append(name)
                    seen.add(name)
            if not page.get("nextPageToken"):
                return sorted(result)
            url = API_ROOTS[provider] + "?pageSize=1000&" + urllib.parse.urlencode({"pageToken": page["nextPageToken"]})
        raise MetadataError("Model discovery exceeded page limit")
    url = API_ROOTS[provider] + "?limit=100" if provider == "anthropic" else API_ROOTS[provider]
    for _ in range(100):
        try:
            page = json.loads(fetcher(url, headers))
            for item in page["data"]:
                name = item["id"]
                model_key(provider, name)
                if name not in seen:
                    result.append(name)
                    seen.add(name)
            if not page.get("has_more"):
                return sorted(result)
            cursor = page["last_id"] if provider == "anthropic" else page["data"][-1]["id"]
            next_url = API_ROOTS[provider] + "?limit=100&" + urllib.parse.urlencode({"after_id" if provider == "anthropic" else "after": cursor})
            if next_url == url:
                raise MetadataError("Model discovery pagination did not advance")
            url = next_url
        except MetadataError:
            raise                                    # the source's own failure (e.g. HTTP 401), not a parse error
        except (KeyError, TypeError, ValueError) as exc:
            raise MetadataError("Invalid provider model list") from exc
    raise MetadataError("Model discovery exceeded page limit")


# --- routes from registered metadata --------------------------------------------------------------------------
_ROUTE_SHAPE = {   # provider -> (route provider, adapter, payload style, endpoint, base capabilities)
    "openai": ("openai", "openai", "chat_completions_v1", None,
               ["model_turn_v1", "json_mode", "json_schema", "tools", "multiple_tool_calls",
                "tool_result_continuation", "provider_continuation", "streaming", "prompt_caching"]),
    "anthropic": ("anthropic", "anthropic", "messages_v1", None,
                  ["model_turn_v1", "json_mode", "json_schema", "tools", "multiple_tool_calls",
                   "tool_result_continuation", "streaming", "prompt_caching"]),
    "google": ("gemini", "gemini", "generateContent_v1beta", None,
               ["model_turn_v1", "json_mode", "json_schema", "tools", "multiple_tool_calls",
                "tool_result_continuation", "provider_continuation", "streaming", "prompt_caching"]),
    "together": ("together", "openai_compatible", "chat_completions_v1", "https://api.together.xyz/v1",
                 ["model_turn_v1", "multiple_tool_calls", "tool_result_continuation"]),
}


def route_call_id(provider, model, suffix=""):
    slug = model.split("/")[-1].lower().replace(".", "-")
    return f"{_ROUTE_SHAPE[provider][0]}:{slug}{suffix}.chat"


#: The provider API that carries a catalog model's reasoning effort (registry.schema.REASONING_APIS).
REASONING_API = {"openai": "openai_effort", "anthropic": "anthropic_effort", "google": "gemini_level"}


def reasoning_block(record):
    """The route `reasoning` line for a catalog model: the levels it accepts and the API that carries them, with no
    default (a call that names none sends nothing, the provider's own behaviour). None when the catalog lists no
    levels for it or the provider has no mapped API."""
    efforts, api = record.get("reasoning_efforts") or [], REASONING_API.get(record["provider"])
    if not efforts or not api:
        return None
    return "    reasoning: { efforts: [" + ", ".join(efforts) + f"], api: {api} }}"


def route_entry(record, *, call_id=None, reasoning_effort=None, max_output_tokens=None, aliases=()):
    """A registry route for a registered model: limits and price from the catalog record. A model without an
    exact official price gets no route (an unknown price is never written as zero)."""
    provider, model = record["provider"], record["model"]
    if provider not in _ROUTE_SHAPE:
        raise MetadataError(f"No route shape for provider {provider}")
    pricing = record.get("pricing")
    if not pricing:
        raise MetadataError(f"{provider}/{model} has no official price; a route cannot be priced (unknown is not zero)")
    route_provider, adapter, payload, endpoint, caps = _ROUTE_SHAPE[provider]
    caps = list(caps)
    if provider == "together":
        found = record.get("capabilities") or {}
        if found.get("function calling"):
            caps.insert(1, "tools")
        if found.get("structured outputs") or found.get("json mode"):
            caps.insert(1, "json_mode")
    out_limit = record["max_output_tokens"]
    if provider == "together":
        # Together publishes one shared window and no separate output cap: the route's output limit is the
        # operating cap (--max-output-tokens), never the whole window
        if not max_output_tokens:
            raise MetadataError("Together publishes no output cap: give the route's --max-output-tokens")
        out_limit = min(int(max_output_tokens), record["max_output_tokens"])
    efforts = record.get("reasoning_efforts") or []
    if provider == "openai" and efforts:
        caps.append("reasoning_effort")
    if reasoning_effort and reasoning_effort not in efforts:
        raise MetadataError(f"{model} does not list reasoning effort {reasoning_effort!r}")
    lines = [f'  - call_id: "{call_id or route_call_id(provider, model)}"',
             f'    provider: "{route_provider}"', f'    model_id: "{model}"', '    kind: "chat"',
             '    modality: "text"', "    caps: [" + ",".join(f'"{c}"' for c in caps) + "]",
             f"    limits: {{ max_input_tokens: {record.get('max_input_tokens') or record['context_window_tokens']}, "
             f"max_output_tokens: {out_limit} }}",
             f"    price: {{ input_per_1k: {pricing['input_per_1m'] / 1000:g}, output_per_1k: {pricing['output_per_1m'] / 1000:g} }}",
             f'    adapter: "{adapter}"']
    if endpoint:
        lines.append(f'    endpoint: "{endpoint}"')
    lines.append(f'    payload_style: "{payload}"')
    if provider == "openai":
        lines.append('    token_limit_field: "max_completion_tokens"')
    if reasoning_effort:
        lines.append(f'    reasoning_effort: "{reasoning_effort}"')
    if reasoning_block(record):
        lines.append(reasoning_block(record))
    if max_output_tokens:
        lines.append(f"    max_output_tokens: {int(max_output_tokens)}")
    if aliases:
        lines.append("    aliases: [" + ",".join(f'"{a}"' for a in aliases) + "]")
    note = [f"  # {provider}/{model}: catalog-verified limits and price (fetched {record['fetched_at'][:10]})"]
    note += [f"  #   price condition: {c}" for c in (pricing.get("conditions") or [])]
    return "\n".join(note + lines) + "\n"


def write_route(registry_path, entry):
    """Insert `entry` into a registry file, replacing the route with the same call_id; comments elsewhere stay."""
    path = Path(registry_path)
    text = path.read_text()
    call_id = re.search(r'call_id: "([^"]+)"', entry).group(1)
    # only this generator's own note lines go with the route; hand-written comments above it stay
    note = r'(?:^  # (?:[a-z]+/\S+: catalog-verified|  price condition:)[^\n]*\n)*'
    block = re.compile(note + r'^  - call_id: "' + re.escape(call_id) + r'"\n(?:^    [^\n]*\n)*', re.M)
    if block.search(text):
        text = block.sub(lambda _m: entry, text, count=1)
    else:
        text = text.rstrip("\n") + "\n\n" + entry
    atomic_write(path, text.encode())
    return call_id
