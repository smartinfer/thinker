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
GOOGLE_PRICING = "https://aistudio.google.com/docs/pricing.md.txt"   # moved from ai.google.dev (301)
TOGETHER_DOCS = "https://docs.together.ai/docs/serverless-models.md"
API_ROOTS = {"openai": "https://api.openai.com/v1/models", "anthropic": "https://api.anthropic.com/v1/models",
             "google": "https://generativelanguage.googleapis.com/v1beta/models",
             "together": "https://api.together.xyz/v1/models"}
OFFICIAL_HOSTS = {"api.openai.com", "developers.openai.com", "api.anthropic.com", "platform.claude.com",
                  "generativelanguage.googleapis.com", "ai.google.dev", "aistudio.google.com", "api.together.xyz", "docs.together.ai"}
PROVIDERS = ("openai", "anthropic", "google", "together")
#: Where each provider's credential is read from (first present wins). Never stored.
KEY_ENV = {"openai": ("OPENAI_API_KEY",), "anthropic": ("ANTHROPIC_API_KEY",),
           "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "together": ("TOGETHER_API_KEY",)}
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,199}\Z")
# Together model ids carry an organization ("zai-org/GLM-5.3"); the catalog key stays provider/model.
PROVIDER_MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}(?:/[a-zA-Z0-9][a-zA-Z0-9._-]{0,99})?\Z")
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


def parse_google_api(data: dict, model: str) -> dict:
    """GET models/{model}: separate input and output limits. The context window recorded is the input limit, so
    the input allowance never overstates (output is bounded separately by outputTokenLimit)."""
    if not isinstance(data, dict) or data.get("name") != f"models/{model}":
        raise MetadataError("Google model API returned a different model")
    if "generateContent" not in (data.get("supportedGenerationMethods") or []):
        raise MetadataError("Google model does not support generateContent")
    result = {"resolved_model": data.get("version") or model,
              "context_window_tokens": token_count(data.get("inputTokenLimit")),
              "max_input_tokens": token_count(data.get("inputTokenLimit")),
              "max_output_tokens": token_count(data.get("outputTokenLimit")),
              "capabilities": {"thinking": data.get("thinking") is True,
                               "supported_generation_methods": list(data.get("supportedGenerationMethods") or [])}}
    if result["max_output_tokens"] > result["context_window_tokens"]:
        raise MetadataError("Google model limits are inconsistent")
    return result


def parse_model_api(data: dict, provider: str, model: str) -> dict:
    if provider == "google":
        return parse_google_api(data, model)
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


def auth_headers(provider: str, api_key: str) -> dict:
    if provider == "anthropic":
        return {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    if provider == "google":
        return {"x-goog-api-key": api_key}
    return {"Authorization": "Bearer " + api_key}


_USD = re.compile(r"\\?\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")


def _usd(cell: str) -> float | None:
    """The single dollar amount a price cell states, or None (absent, "From ...", or several amounts)."""
    if re.search(r"\bfrom\b", cell, re.I):
        return None                                 # a lower bound is not a price
    amounts = _USD.findall(cell)
    return float(amounts[0].replace(",", "")) if len(amounts) == 1 else None


def _pricing(input_price, output_price, cached=None, conditions=()) -> dict | None:
    if input_price is None or output_price is None:
        return None                                 # unknown, never zero
    out = {"currency": "USD", "input_per_1m": input_price, "output_per_1m": output_price}
    if cached is not None:
        out["cached_input_per_1m"] = cached
    if conditions:
        out["conditions"] = [c for c in conditions if c]
    return out


def parse_openai_pricing(raw: bytes) -> dict | None:
    """The model page's Standard text-token table (per 1M tokens); its stated surcharges become conditions."""
    text = raw.decode("utf-8")
    match = re.search(r"^### Text tokens\s*\n(.*?)(?=^#{2,3} |\Z)", text, re.M | re.S)
    if not match:
        return None
    rows = {cells[0].lower(): cells[1] for cells in
            ([c.strip() for c in line.strip().strip("|").split("|")] for line in match.group(1).splitlines()
             if line.strip().startswith("|")) if len(cells) >= 2}
    notes = [line.strip("- ").strip() for line in match.group(1).splitlines() if line.strip().startswith("- ")]
    return _pricing(_usd(rows.get("input", "")), _usd(rows.get("output", "")),
                    _usd(rows["cached input"]) if "cached input" in rows else None, notes)


def parse_anthropic_pricing(raw: bytes, model: str) -> dict | None:
    """The overview table's Pricing row, in the exact model's column ("$4 / input MTok, $20 / output MTok")."""
    text = raw.decode("utf-8")
    for table in re.findall(r"(?:^\|[^\n]*\n?)+", text, re.M):
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in table.splitlines()]
        ids = next((r for r in rows if r and re.search(r"Claude API (?:ID|alias)", r[0], re.I)), None)
        price = next((r for r in rows if r and re.search(r"pricing", r[0], re.I)), None)
        if ids is None or price is None:
            continue
        for index, cell in enumerate(ids[1:], start=1):
            if f"`{model}`" in cell and len(price) > index:
                m = re.fullmatch(r"\$([0-9.]+) / input MTok, \$([0-9.]+) / output MTok", price[index])
                return _pricing(float(m.group(1)), float(m.group(2))) if m else None
    return None


def anthropic_document_ids(raw: bytes) -> list[str]:
    """Current model ids from the overview's "Claude API ID" row (public documentation, no credential)."""
    text = raw.decode("utf-8")
    for table in re.findall(r"(?:^\|[^\n]*\n?)+", text, re.M):
        for line in table.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells and re.search(r"Claude API ID", cells[0], re.I):
                return sorted({m for cell in cells[1:] for m in re.findall(r"`([a-z0-9][a-z0-9.-]*)`", cell)})
    raise MetadataError("Anthropic documentation lists no Claude API IDs")


def _markdoc_rows(section: str) -> list[list[str]]:
    """Rows of the first markdoc {% table %} in `section`; each row's cells are its "* " items."""
    start = section.find("{% table %}")
    end = section.find("{% /table %}", start)
    if start < 0 or end < 0:
        return []
    rows = []
    for block in re.split(r"^\s*---\s*$", section[start + len("{% table %}"):end], flags=re.M):
        cells = []
        for line in block.splitlines():
            if re.match(r"^\s*\* ", line):
                cells.append(line.strip()[2:].strip())
            elif cells and line.strip():
                cells[-1] += "\n" + line.strip()
        if cells:
            rows.append(cells)
    return rows


def parse_google_pricing(raw: bytes, model: str) -> dict | None:
    """The model's section of the official pricing page: Standard tab, paid tier, per 1M tokens. The first amount
    of each cell is the price; tiers by prompt size or date are kept verbatim as conditions."""
    text = raw.decode("utf-8")
    match = re.search(r'\{% id="' + re.escape(model) + r'" %\}(.*?)(?=^## |\Z)', text, re.M | re.S)
    if not match:
        return None
    rows = {r[0].split("(")[0].strip().lower(): r[-1] for r in _markdoc_rows(match.group(1)) if len(r) >= 3}
    def first(cell):
        line = (cell or "").splitlines()[0] if cell else ""
        amounts = _USD.findall(line)
        return float(amounts[0].replace(",", "")) if amounts else None
    tiers = lambda cell: [line.strip() for line in (cell or "").splitlines()] if cell and "\n" in cell else []
    inp, out, cache = rows.get("input price"), rows.get("output price"), rows.get("context caching price")
    return _pricing(first(inp), first(out), first(cache) if cache else None,
                    [f"input: {t}" for t in tiers(inp)] + [f"output: {t}" for t in tiers(out)])


def google_document_ids(raw: bytes) -> list[str]:
    return sorted(set(re.findall(r'\{% id="(gemini-[a-z0-9.-]+)" %\}', raw.decode("utf-8"))))


def parse_together_document(raw: bytes, model: str | None = None):
    """The serverless-models tables. With `model`: its context length, prices and capabilities (the context is a
    shared input+output window: max output is bounded by it, stated as a warning). Without: every chat model id."""
    text = raw.decode("utf-8").replace("\\$", "$")
    found, ids = [], set()
    for table in re.findall(r"(?:^\|[^\n]*\n?)+", text, re.M):
        lines = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table.splitlines()]
        header = [h.lower() for h in lines[0]] if lines else []
        api_col = next((i for i, h in enumerate(header) if "api" in h and "string" in h), None)
        if api_col is None or "context length" not in header:
            continue
        col = {name: header.index(name) for name in header}
        for row in lines[2:]:
            if len(row) != len(header):
                continue
            api = row[api_col].strip("`")
            ids.add(api)
            if model is None or api != model:
                continue
            context = row[col["context length"]]
            if not re.fullmatch(r"[0-9][0-9,]*", context):
                raise MetadataError("Together documentation gives no context length for the exact model")
            cached = next((row[i] for name, i in col.items() if name.startswith("cached input")), None)
            inp = next((row[i] for name, i in col.items() if name.startswith("input pricing")), "")
            out = next((row[i] for name, i in col.items() if name.startswith("output pricing")), "")
            caps = {name: row[i] == "Yes" for name, i in col.items() if row[i] in ("Yes", "No")}
            found.append({"context_window_tokens": token_count(context.replace(",", "")),
                          "max_output_tokens": token_count(context.replace(",", "")),
                          "capabilities": caps,
                          "pricing": _pricing(_usd(inp), _usd(out), _usd(cached) if cached and cached != "-" else None)})
    if model is None:
        return sorted(ids)
    if not found or any(f["context_window_tokens"] != found[0]["context_window_tokens"] for f in found):
        raise MetadataError("Together documentation has no unique entry for the exact model")
    return found[0]


def validate(record: dict, provider: str, model: str) -> dict:
    if not isinstance(record, dict):
        raise MetadataError("Model metadata must be an object")
    if record.get("provider") != provider or record.get("model") != model:
        raise MetadataError("Cached model metadata identity mismatch")
    allowed = {"provider", "model", "resolved_model", "context_window_tokens", "max_input_tokens", "max_output_tokens", "reasoning_efforts", "tool_api_formats", "capabilities", "pricing", "fetched_at", "sources", "field_sources", "metadata_status", "access_status", "inference_status", "warnings"}
    if set(record) - allowed:
        raise MetadataError("Unknown model metadata fields")
    for field in ("context_window_tokens", "max_output_tokens", "max_input_tokens"):
        if field in record and (type(record[field]) is not int or record[field] < 0):
            raise MetadataError("Stored token limits must be integers")
    for field in ("reasoning_efforts", "tool_api_formats", "warnings"):
        if field in record and (not isinstance(record[field], list) or any(not isinstance(v, str) for v in record[field])):
            raise MetadataError("Invalid model metadata list")
    pricing = record.get("pricing")
    if pricing is not None:
        if (not isinstance(pricing, dict) or pricing.get("currency") != "USD"
                or set(pricing) - {"currency", "input_per_1m", "output_per_1m", "cached_input_per_1m", "conditions"}
                or any(not isinstance(pricing.get(k), (int, float)) or isinstance(pricing.get(k), bool) or pricing[k] < 0
                       for k in ("input_per_1m", "output_per_1m"))
                or not isinstance(pricing.get("conditions", []), list)):
            raise MetadataError("Invalid model pricing")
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
    """One model's facts from official sources only: the provider API when a credential is available, then the
    official documentation (limits where the API omits them, and prices). Conflicts and ambiguity fail closed;
    a price that cannot be read exactly is left absent (unknown), never zero."""
    if provider not in PROVIDERS or not PROVIDER_MODEL_ID.fullmatch(model) or ("/" in model) != (provider == "together"):
        raise MetadataError("Automatic metadata refresh supports exact OpenAI, Anthropic, Google and Together model IDs")
    record = {"provider": provider, "model": model, "sources": [], "warnings": [],
              "field_sources": {}, "metadata_status": "verified", "access_status": "unknown",
              "inference_status": "untested",
              "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}

    def take(details, url, raw, kind):
        for key, value in details.items():
            if value is None:
                continue
            if key in record and key not in ("capabilities",) and record[key] != value:
                raise MetadataError(f"Official API/documentation conflict for {key}; no value selected")
            record[key] = value
            record["field_sources"].setdefault(key, []).append(url)
        record["sources"].append(source(url, raw, kind))

    if api_key and provider != "together":
        url = API_ROOTS[provider] + "/" + urllib.parse.quote(model, safe="")
        try:
            raw = fetcher(url, auth_headers(provider, api_key))
        except MetadataError as exc:
            record["warnings"].append(str(exc) + "; trying public documentation")
        else:
            try:
                details = parse_model_api(json.loads(raw), provider, model)
            except (ValueError, TypeError) as exc:
                raise MetadataError("Invalid official model API metadata") from exc
            take(details, url, raw, "provider_api")
            record["access_status"] = "verified"
    if provider == "openai":
        url = OPENAI_DOCS + model + ".md"
        raw = fetcher(url, None)
        take({**parse_openai_document(raw, model), "pricing": parse_openai_pricing(raw)}, url, raw, "official_docs")
    elif provider == "anthropic":
        complete = all(record.get(k) for k in ("context_window_tokens", "max_output_tokens"))
        try:
            raw = fetcher(ANTHROPIC_DOCS, None)
        except MetadataError as exc:
            if not complete:
                raise
            record["warnings"].append(f"{exc}; the price stays unknown")   # limits came from the API
        else:
            details = {"pricing": parse_anthropic_pricing(raw, model)}
            if not complete:
                details.update(parse_anthropic_document(raw, model))
            take(details, ANTHROPIC_DOCS, raw, "official_docs")
    elif provider == "google":
        if not record.get("context_window_tokens"):
            raise MetadataError("Google publishes model limits through its API only; a GEMINI_API_KEY is required")
        raw = fetcher(GOOGLE_PRICING, None)
        take({"pricing": parse_google_pricing(raw, model)}, GOOGLE_PRICING, raw, "official_docs")
    else:
        raw = fetcher(TOGETHER_DOCS, None)
        take(parse_together_document(raw, model), TOGETHER_DOCS, raw, "official_docs")
        record["warnings"].append("Together publishes one shared context length: input and output share it, so "
                                  "max_output_tokens is that window, not a separate output cap")
    if record.get("pricing") is None:
        record.pop("pricing", None)
        record["warnings"].append("No exact official price was found: the price is unknown (not zero)")
    if provider == "google":
        record["warnings"].append("Google reports separate input and output limits; context_window_tokens is the "
                                  "input limit")
    return validate(record, provider, model)


def explicit_metadata(provider, model, context_window, max_output):
    limits = {"context_window_tokens": token_count(context_window), "max_output_tokens": token_count(max_output)}
    raw = json.dumps(limits, sort_keys=True).encode()
    return validate({"provider": provider, "model": model, **limits,
                     "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                     "metadata_status": "explicit", "access_status": "unknown", "inference_status": "untested",
                     "field_sources": {key: ["user:explicit-model-limits"] for key in limits},
                     "sources": [source("user:explicit-model-limits", raw, "explicit_override")]}, provider, model)

