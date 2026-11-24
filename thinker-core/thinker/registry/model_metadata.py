"""Refresh model limits from official sources; never use a guessed model family.

This host-side preflight is also usable without Harbor. No inference requests,
LLM extraction, third-party model tables, or credentials in persisted records.
"""

from datetime import datetime, timezone
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request


OPENAI_DOCS = "https://developers.openai.com/api/docs/models/"
ANTHROPIC_DOCS = "https://platform.claude.com/docs/en/models/overview"
API_ROOTS = {"openai": "https://api.openai.com/v1/models", "anthropic": "https://api.anthropic.com/v1/models"}
OFFICIAL_HOSTS = {"api.openai.com", "developers.openai.com", "api.anthropic.com", "platform.claude.com"}
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,199}\Z")
LIMIT = 100_000_000
MAX_AGE = 86400


class MetadataError(ValueError):
    pass


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urlparse(newurl)
        origin = urllib.parse.urlparse(req.full_url)
        if target.scheme != "https" or target.hostname not in OFFICIAL_HOSTS or target.hostname != origin.hostname:
            raise MetadataError("Metadata redirect left its official source host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url: str, headers: dict | None = None) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in OFFICIAL_HOSTS or parsed.username or parsed.password:
        raise MetadataError("Metadata requests must use an official HTTPS source")
    request = urllib.request.Request(url, headers={"User-Agent": "ThinkerModelCatalog/1.0",
                                                  "Accept": "text/markdown,application/json,text/html", **(headers or {})})
    try:
        with urllib.request.build_opener(SafeRedirect).open(request, timeout=20) as response:
            body = response.read(3_000_001)
        if len(body) > 3_000_000:
            raise MetadataError("Metadata document exceeds size limit")
        return body
    except urllib.error.HTTPError as exc:
        raise MetadataError(f"Metadata source returned HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        # Do not leak authorization headers, response bodies, or URL credentials.
        raise MetadataError("Metadata source could not be reached") from None


def token_count(value) -> int:
    if isinstance(value, bool):
        raise MetadataError("Invalid token limit")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9][0-9,]*(?:\.[0-9]+)?[kKmM]?", value.strip()):
        raw = value.strip().replace(",", "")
        factor = {"k": 1000, "m": 1000000}.get(raw[-1].lower(), 1)
        number = float(raw[:-1] if factor != 1 else raw) * factor
        if not number.is_integer():
            raise MetadataError("Token limit is not an integer")
        number = int(number)
    else:
        raise MetadataError("Invalid token limit")
    if not 0 < number <= LIMIT:
        raise MetadataError("Token limit is outside supported bounds")
    return number


def source(url, raw, kind):
    return {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "kind": kind}


def _one(values, label, required=True):
    parsed = {token_count(value) for value in values}
    if len(parsed) > 1:
        raise MetadataError(f"Conflicting {label} values in official source")
    if not parsed and required:
        raise MetadataError(f"Official source does not provide an unambiguous {label}")
    return next(iter(parsed)) if parsed else None


def parse_openai_document(raw: bytes, model: str) -> dict:
    text = raw.decode("utf-8")
    # Pin identity, then parse ONLY the model-details section. Pricing/app
    # defaults and compare-model cards must never become the model's API limits.
    if f"Model ID: `{model}`" not in text:
        raise MetadataError("OpenAI documentation does not identify the exact requested model")
    match = re.search(r"^## Model details\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not match:
        raise MetadataError("OpenAI model-details section is unavailable")
    details = match.group(1)
    count = r"([0-9][0-9,]*(?:\.[0-9]+)?[kKmM]?)"
    result = {
        "context_window_tokens": _one(re.findall(r"^- " + count + r" context window\s*$", details, re.M | re.I), "context window"),
        "max_output_tokens": _one(re.findall(r"^- " + count + r" max output tokens\s*$", details, re.M | re.I), "maximum output"),
    }
    input_limit = _one(re.findall(r"^- Maximum input tokens:\s*" + count + r"\s*$", details, re.M | re.I), "maximum input", required=False)
    if input_limit:
        result["max_input_tokens"] = input_limit
    # Only recognize an explicitly listed reasoning.effort support sentence.
    effort = re.search(r"`reasoning\.effort` supports ([^.]+)\.", text, re.S)
    if effort:
        result["reasoning_efforts"] = re.findall(r"`([a-z]+)`", effort.group(1))
    if "Tool calling requires the Responses API." in text:
        result["tool_api_formats"] = ["responses_v1", "openai_responses_v1"]
    return result


def parse_anthropic_document(raw: bytes, model: str) -> dict:
    text = raw.decode("utf-8")
    # Official overview tables bind the API-ID row to context and max-output
    # rows. Exact IDs only: no deriving aliases by stripping date suffixes.
    candidates = []
    for table in re.findall(r"(?:^\|[^\n]*\n?)+", text, re.M):
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in table.splitlines()]
        ids = next((r for r in rows if r and re.search(r"Claude API (?:ID|alias)", r[0], re.I)), None)
        if ids is None:
            continue
        for index, cell in enumerate(ids[1:], start=1):
            if f"`{model}`" not in cell:
                continue
            context = next((r[index] for r in rows if len(r) > index and "Context window" in r[0]), "")
            output = next((r[index] for r in rows if len(r) > index and r[0] == "Max output"), "")
            # Reject footnoted/conditional variants instead of picking the largest.
            def cell_limit(value):
                m = re.fullmatch(r"([\d,.]+[kKmM]?) tokens", value)
                if not m:
                    raise MetadataError("Anthropic documentation limit is conditional or ambiguous")
                return token_count(m.group(1))
            candidates.append({"context_window_tokens": cell_limit(context), "max_output_tokens": cell_limit(output)})
    if not candidates or any(value != candidates[0] for value in candidates):
        raise MetadataError("Anthropic documentation has no unique limits for the exact model ID")
    return candidates[0]


def parse_model_api(data: dict, provider: str, model: str) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("id"), str):
        raise MetadataError("Invalid model API response")
    if provider == "openai" and data["id"] != model:
        raise MetadataError("OpenAI model API returned a different model")
    result = {"resolved_model": data["id"]}
    if provider == "anthropic":
        if data.get("max_input_tokens"):
            result["context_window_tokens"] = token_count(data["max_input_tokens"])
            result["max_input_tokens"] = result["context_window_tokens"]
        if data.get("max_tokens"):
            result["max_output_tokens"] = token_count(data["max_tokens"])
        capabilities = data.get("capabilities")
        if isinstance(capabilities, dict):
            result["capabilities"] = capabilities
            effort = capabilities.get("effort") or {}
            if not isinstance(effort, dict):
                raise MetadataError("Invalid effort capabilities")
            supported = [name for name in ("low", "medium", "high", "xhigh", "max")
                         if isinstance(effort.get(name), dict) and effort[name].get("supported") is True]
            if supported:
                result["reasoning_efforts"] = supported
    else:
        for field in ("context_window_tokens", "max_input_tokens", "max_output_tokens"):
            if data.get(field) is not None:
                result[field] = token_count(data[field])
    return result


def validate(record: dict, provider: str, model: str) -> dict:
    if not isinstance(record, dict):
        raise MetadataError("Model metadata must be an object")
    if record.get("provider") != provider or record.get("model") != model:
        raise MetadataError("Cached model metadata identity mismatch")
    allowed = {"provider", "model", "resolved_model", "context_window_tokens", "max_input_tokens", "max_output_tokens", "reasoning_efforts", "tool_api_formats", "capabilities", "fetched_at", "sources", "field_sources", "metadata_status", "access_status", "inference_status", "warnings"}
    if set(record) - allowed:
        raise MetadataError("Unknown model metadata fields")
    for field in ("context_window_tokens", "max_output_tokens", "max_input_tokens"):
        if field in record and (type(record[field]) is not int or record[field] < 0):
            raise MetadataError("Stored token limits must be integers")
    for field in ("reasoning_efforts", "tool_api_formats", "warnings"):
        if field in record and (not isinstance(record[field], list) or any(not isinstance(v, str) for v in record[field])):
            raise MetadataError("Invalid model metadata list")
    window = token_count(record.get("context_window_tokens"))
    output = token_count(record.get("max_output_tokens"))
    input_limit = token_count(record["max_input_tokens"]) if record.get("max_input_tokens") else window
    if output > window or input_limit > window or min(input_limit, window) <= 512:
        raise MetadataError("Inconsistent model token limits")
    try:
        when = datetime.fromisoformat(record["fetched_at"].replace("Z", "+00:00"))
        if when.tzinfo is None:
            raise ValueError()
        sources = record["sources"]
        if not sources or any(not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) or not item["url"] or not item["kind"] for item in sources):
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        raise MetadataError("Invalid metadata timestamp or source provenance") from None
    return record


def refresh(provider: str, model: str, *, api_key=None, fetcher=fetch) -> dict:
    if provider not in API_ROOTS or not MODEL_ID.fullmatch(model):
        raise MetadataError("Automatic metadata refresh supports exact OpenAI and Anthropic model IDs")
    record = {"provider": provider, "model": model, "sources": [], "warnings": [],
              "field_sources": {}, "metadata_status": "verified", "access_status": "unknown",
              "inference_status": "untested",
              "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}
    if api_key:
        headers = {"Authorization": "Bearer " + api_key} if provider == "openai" else {
            "x-api-key": api_key, "anthropic-version": "2023-06-01"}
        url = API_ROOTS[provider] + "/" + urllib.parse.quote(model, safe="")
        try:
            raw = fetcher(url, headers)
        except MetadataError as exc:
            record["warnings"].append(str(exc) + "; trying public documentation")
        else:
            try:
                details = parse_model_api(json.loads(raw), provider, model)
                record.update(details)
                record["field_sources"].update({key: [url] for key in details})
                record["access_status"] = "verified"
            except (ValueError, TypeError) as exc:
                raise MetadataError("Invalid official model API metadata") from exc
            record["sources"].append(source(url, raw, "provider_api"))
    # OpenAI's API currently identifies models but omits limits; always inspect
    # its model page for limits and explicit effort/tool-transport restrictions.
    if provider == "openai" or not all(record.get(k) for k in ("context_window_tokens", "max_output_tokens")):
        url = OPENAI_DOCS + model + ".md" if provider == "openai" else ANTHROPIC_DOCS
        raw = fetcher(url, None)
        details = parse_openai_document(raw, model) if provider == "openai" else parse_anthropic_document(raw, model)
        for key, value in details.items():
            if key in record and record[key] != value:
                raise MetadataError(f"Official API/documentation conflict for {key}; no value selected")
            record[key] = value
            record["field_sources"].setdefault(key, []).append(url)
        record["sources"].append(source(url, raw, "official_docs"))
    return validate(record, provider, model)


def explicit_metadata(provider, model, context_window, max_output):
    limits = {"context_window_tokens": token_count(context_window), "max_output_tokens": token_count(max_output)}
    raw = json.dumps(limits, sort_keys=True).encode()
    return validate({"provider": provider, "model": model, **limits,
                     "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                     "metadata_status": "explicit", "access_status": "unknown", "inference_status": "untested",
                     "field_sources": {key: ["user:explicit-model-limits"] for key in limits},
                     "sources": [source("user:explicit-model-limits", raw, "explicit_override")]}, provider, model)

