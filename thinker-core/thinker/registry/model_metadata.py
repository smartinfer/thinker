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
OPENAI_PRICING = "https://developers.openai.com/api/docs/pricing.md"
ANTHROPIC_DOCS = "https://platform.claude.com/docs/en/models/overview"
ANTHROPIC_PRICING = "https://platform.claude.com/docs/en/about-claude/pricing"
ANTHROPIC_EFFORT = "https://platform.claude.com/docs/en/build-with-claude/effort"
GOOGLE_PRICING = "https://aistudio.google.com/docs/pricing.md.txt"   # moved from ai.google.dev (301)
GOOGLE_THINKING = "https://aistudio.google.com/docs/thinking.md"
TOGETHER_DOCS = "https://docs.together.ai/docs/serverless-models.md"
TOGETHER_BATCH = "https://docs.together.ai/docs/inference/batch/overview.md"
EFFORT_ORDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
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
        default = re.search(r"`([a-z]+)` \(default\)", effort.group(1))
        if default:
            result["reasoning_default"] = default.group(1)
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


def _block(input_price, output_price, cached=None, conditions=(), *, writes=None, long_context=None) -> dict | None:
    """One price block per 1M tokens: input, output, cached input (cache hit), cache writes by cache duration
    ("5m", "1h", "30m", "12h"), and the higher long-context prices above a prompt size."""
    if input_price is None or output_price is None:
        return None                                 # unknown, never zero
    out = {"input_per_1m": input_price, "output_per_1m": output_price}
    if cached is not None:
        out["cached_input_per_1m"] = cached
    writes = {k: v for k, v in (writes or {}).items() if v is not None}
    if writes:
        out["cache_write_per_1m"] = writes
    if long_context:
        out["long_context"] = long_context
    conditions = [c for c in conditions if c]
    if conditions:
        out["conditions"] = conditions
    return out


def _pricing(input_price, output_price, cached=None, conditions=(), *, writes=None, long_context=None,
             tiers=None) -> dict | None:
    """The standard price block plus processing tiers ("batch", "flex", "fast", "priority", "ultrafast"), each a
    price block of its own. Absent means unknown, never zero."""
    base = _block(input_price, output_price, cached, conditions, writes=writes, long_context=long_context)
    if base is None:
        return None
    tiers = {name: block for name, block in (tiers or {}).items() if block}
    return {"currency": "USD", **base, **({"tiers": tiers} if tiers else {})}


def _scaled(block: dict, factor: float, note: str) -> dict:
    """A block derived from a stated multiplier of another block (e.g. "Batch prices are 50% lower")."""
    scale = lambda v: round(v * factor, 6)
    out = {k: scale(block[k]) for k in ("input_per_1m", "output_per_1m", "cached_input_per_1m") if k in block}
    if block.get("cache_write_per_1m"):
        out["cache_write_per_1m"] = {k: scale(v) for k, v in block["cache_write_per_1m"].items()}
    if block.get("long_context"):
        long = block["long_context"]
        out["long_context"] = {"above_input_tokens": long["above_input_tokens"],
                               **{k: scale(v) for k, v in long.items() if k.endswith("_per_1m") and k != "cache_write_per_1m"}}
        if long.get("cache_write_per_1m"):
            out["long_context"]["cache_write_per_1m"] = {k: scale(v) for k, v in long["cache_write_per_1m"].items()}
    out["conditions"] = [note]
    return out


def _md_tables(text: str):
    """Every pipe table in `text` as (header cells, data rows)."""
    for table in re.findall(r"(?:^\|[^\n]*\n?)+", text, re.M):
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in table.splitlines()]
        if len(rows) >= 2:
            yield rows[0], [r for r in rows[2:] if len(r) == len(rows[0])]


def _sections(text: str) -> dict:
    """Heading title -> its text (up to the next heading of any level)."""
    parts = re.split(r"^(#{2,4} .+)$", text, flags=re.M)
    return {re.sub(r"^#+\s*|\s*\{%.*", "", parts[i]).strip().lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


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


def _openai_row_block(header: list[str], row: list[str], long_above: int | None) -> dict | None:
    """A pricing-page row: either Input/Output/Cached input, or the short/long context form with cache writes."""
    col = {h.lower(): row[i] for i, h in enumerate(header)}
    price = lambda key: _usd(col.get(key, "")) if col.get(key, "-") != "-" else None
    if "input" in col:
        return _block(price("input"), price("output"), price("cached input"))
    writes = lambda prefix: {m.group(1): price(k) for k in col
                             for m in [re.fullmatch(prefix + r" ([0-9]+[mh]) write", k)] if m}
    long = None
    if long_above and price("long context input") is not None:
        long = {"above_input_tokens": long_above, "input_per_1m": price("long context input"),
                "output_per_1m": price("long context output")}
        if price("long context cached input") is not None:
            long["cached_input_per_1m"] = price("long context cached input")
        if any(v is not None for v in writes("long context").values()):
            long["cache_write_per_1m"] = {k: v for k, v in writes("long context").items() if v is not None}
        if long["output_per_1m"] is None:
            long = None
    return _block(price("short context input"), price("short context output"), price("short context cached input"),
                  writes=writes("short context"), long_context=long)


def parse_openai_tiers(raw: bytes, model: str) -> dict:
    """The pricing page's per-tier tables ("### Standard pricing data", "### Flex pricing data", ...) for the exact
    model: tier name -> price block. Rows labelled "model (<272K context length)" are the same model."""
    text = raw.decode("utf-8")
    above = re.search(r"Short context: ≤\s*([0-9]+)K input tokens", text)
    long_above = int(above.group(1)) * 1000 if above else None
    promo = re.search(r"^[^\n]*Ultrafast costs[^\n]*", text, re.M)
    tiers = {}
    for title, body in _sections(text).items():
        name = re.fullmatch(r"([a-z ]+) pricing data", title)
        if not name:
            continue
        for header, rows in _md_tables(body):
            if not header or header[0].lower() != "model":
                continue
            for row in rows:
                if re.sub(r"\s*\(.*\)$", "", row[0]).strip() == model:
                    block = _openai_row_block(header, row, long_above)
                    if block:
                        tiers.setdefault(name.group(1).replace(" ", "_"), block)
    if "ultrafast" not in tiers and "ultrafast_list" in tiers:
        tiers["ultrafast"] = tiers.pop("ultrafast_list")
        if "ultrafast_promotion" in tiers and promo:
            tiers["ultrafast"]["conditions"] = ["list price; " + promo.group(0).strip()]
    tiers.pop("ultrafast_list", None)
    if "ultrafast_promotion" in tiers and promo:
        tiers["ultrafast_promotion"]["conditions"] = [promo.group(0).strip()]
    return tiers


def openai_stated_multipliers(notes: list[str]) -> dict:
    """Tier multipliers the model page states in words: "Fast mode prices are 2x Standard", "Batch and Flex prices
    are 50% lower than Standard". Tier name -> (factor, the sentence)."""
    found = {}
    for note in notes:
        m = re.search(r"^(.*?) prices are ([0-9.]+)% lower than Standard", note)
        if m:
            for tier in re.findall(r"Batch|Flex|Fast|Ultrafast", m.group(1)):
                found[tier.lower()] = (1 - float(m.group(2)) / 100, note)
        m = re.search(r"^(.*?) prices are ([0-9.]+)x Standard", note)
        if m:
            for tier in re.findall(r"Batch|Flex|Ultrafast|Fast", m.group(1)):
                found[tier.lower()] = (float(m.group(2)), note)
    return found


def openai_full_pricing(page_pricing: dict | None, tiers: dict) -> tuple[dict | None, list[str]]:
    """The model page's standard price, enriched from the pricing page (cache writes, long context, tiers), and
    tiers the model page states as multipliers when the pricing page has no table for them. Returns warnings."""
    if not page_pricing:
        return page_pricing, []
    warnings, pricing = [], dict(page_pricing)
    standard = tiers.pop("standard", None)
    if standard:
        if (standard["input_per_1m"], standard["output_per_1m"]) == (pricing["input_per_1m"], pricing["output_per_1m"]):
            for key in ("cache_write_per_1m", "long_context"):
                if key in standard:
                    pricing[key] = standard[key]
        else:
            warnings.append("OpenAI pricing page and model page disagree on the standard price; "
                            "kept the model page and left cache writes and long-context prices out")
    base = {k: v for k, v in pricing.items() if k not in ("currency", "conditions", "tiers")}
    for tier, (factor, sentence) in openai_stated_multipliers(pricing.get("conditions", [])).items():
        if tier not in tiers:
            tiers[tier] = _scaled(base, factor, f"derived from the model page: {sentence}")
    if tiers:
        pricing["tiers"] = dict(sorted(tiers.items()))
    return pricing, warnings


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


def anthropic_overview_facts(raw: bytes, model: str) -> dict:
    """From the overview table, in the exact model's column: its display name ("Claude Opus 5.5", from the "Model
    page" row) and its default effort."""
    text = raw.decode("utf-8")
    for header, rows in _md_tables(text):
        table = [header] + rows
        ids = next((r for r in table if re.search(r"Claude API ID", r[0], re.I)), None)
        if ids is None:
            continue
        for index, cell in enumerate(ids[1:], start=1):
            if f"`{model}`" not in cell:
                continue
            out = {}
            page = next((r[index] for r in table if re.search(r"Model page", r[0], re.I)), "")
            name = re.match(r"\[([^\]]+)\]", page)
            if name:
                out["name"] = name.group(1)
            default = next((r[index] for r in table if re.search(r"Default effort", r[0], re.I)), "")
            if re.fullmatch(r"`[a-z]+`", default):
                out["reasoning_default"] = default.strip("`")
            return out
    return {}


def _anthropic_rows(section: str, name: str):
    """Rows of `section`'s tables whose model cell is exactly `name` (an optional parenthetical is allowed)."""
    for header, rows in _md_tables(section):
        if header and header[0].lower() == "model":
            for row in rows:
                label = re.match(r"(.*?)\s*(\(.*\))?$", row[0])
                if label.group(1).strip() == name:
                    yield header, row, label.group(2) or ""


def parse_anthropic_prices(raw: bytes, name: str) -> dict | None:
    """The pricing page, for the model's display name: base input, cache writes (5m, 1h), cache hits, output; a
    prompt-length tier ("for prompts over N tokens") becomes long_context; the Batch and Fast mode tables become
    tiers. Stated multipliers (data residency, caching on top of fast mode) are kept as conditions."""
    text = raw.decode("utf-8")
    sections = _sections(text)
    standard, long = None, None
    for header, row, note in _anthropic_rows(sections.get("model pricing", ""), name):
        col = {h.lower(): _usd(row[i]) for i, h in enumerate(header)}
        writes = {m.group(1): v for h, v in col.items() for m in [re.fullmatch(r"([0-9]+[mh]) cache writes", h)] if m}
        block = dict(inp=col.get("base input tokens"), out=col.get("output tokens"),
                     cached=col.get("cache hits and refreshes"), writes=writes)
        over = re.search(r"over ([0-9,]+) tokens", note)
        if over:
            long = {"above_input_tokens": int(over.group(1).replace(",", "")), **block}
        elif standard is None:
            standard = block
    if standard is None:
        return None
    long_block = None
    if long and long["inp"] is not None and long["out"] is not None:
        long_block = {"above_input_tokens": long["above_input_tokens"], "input_per_1m": long["inp"],
                      "output_per_1m": long["out"]}
        if long["cached"] is not None:
            long_block["cached_input_per_1m"] = long["cached"]
        if long["writes"]:
            long_block["cache_write_per_1m"] = long["writes"]
    tiers = {}
    for tier, title, cols in (("batch", "batch processing", ("batch input", "batch output")),
                              ("fast", "fast mode pricing", ("input", "output"))):
        base, over_block = None, None
        for header, row, note in _anthropic_rows(sections.get(title, ""), name):
            col = {h.lower(): _usd(row[i]) for i, h in enumerate(header)}
            over = re.search(r"over ([0-9,]+) tokens", note)
            if over and col.get(cols[0]) is not None and col.get(cols[1]) is not None:
                over_block = {"above_input_tokens": int(over.group(1).replace(",", "")),
                              "input_per_1m": col[cols[0]], "output_per_1m": col[cols[1]]}
            elif not over and base is None:
                base = (col.get(cols[0]), col.get(cols[1]))
        if base:
            tiers[tier] = _block(*base, long_context=over_block)
    conditions = []
    residency = re.search(r"incurs a ([0-9.]+)x multiplier on all token pricing categories", text)
    if residency:
        conditions.append(f"US-only inference (inference_geo) costs {residency.group(1)}x on every token price")
    if tiers.get("fast") and re.search(r"Prompt caching multipliers.*apply on top of fast mode pricing", text):
        tiers["fast"]["conditions"] = ["prompt caching multipliers apply on top of fast mode prices"]
    if tiers.get("batch") and re.search(r"multipliers stack with other pricing modifiers, including the Batch API", text):
        tiers["batch"]["conditions"] = ["prompt caching multipliers apply on top of batch prices"]
    return _pricing(standard["inp"], standard["out"], standard["cached"], conditions, writes=standard["writes"],
                    long_context=long_block, tiers=tiers)


def parse_anthropic_efforts(raw: bytes, name: str) -> list[str] | None:
    """The effort page: the models that support effort, and per level the models it is "Available on" (a level
    without such a list applies to every model that supports effort)."""
    text = raw.decode("utf-8")
    names = lambda cell: set(re.findall(r"Claude [A-Z][a-z]+(?: Preview| [0-9]+(?:\.[0-9]+)?)?", cell))
    supported = None
    for header, rows in _md_tables(text):
        if header[:2] == ["Status", "Cloud platforms"]:
            row = next((r for r in rows if r[0] == "Available" and "All supported platforms" in r[1]), None)
            if row:
                supported = names(row[2])
                break
    if not supported or name not in supported:
        return None
    levels = {}
    for header, rows in _md_tables(text):
        if header[:2] == ["Level", "Description"]:
            for row in rows:
                level = row[0].strip("`")
                listed = re.search(r"Available on (.+?)\.(?:\s|$)", row[1])
                levels[level] = name in names(listed.group(1)) if listed else True
    efforts = [e for e in EFFORT_ORDER if levels.get(e)]
    return efforts or None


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
    section = match.group(1)
    tabs = re.findall(r'\{% tab title="([^"]+)" %\}(.*?)\{% /tab %\}', section, re.S)
    blocks = {title.strip().lower(): _google_block(body) for title, body in tabs} if tabs else {}
    standard = blocks.pop("standard", None) if tabs else _google_block(section)
    if not standard:
        return None
    return {"currency": "USD", **standard, **({"tiers": {k: v for k, v in blocks.items() if v}}
                                               if any(blocks.values()) else {})}


def _google_block(body: str) -> dict | None:
    rows = {r[0].split("(")[0].strip().lower(): r[-1] for r in _markdoc_rows(body) if len(r) >= 3}
    def first(cell):
        line = (cell or "").splitlines()[0] if cell else ""
        amounts = _USD.findall(line)
        return float(amounts[0].replace(",", "")) if amounts else None
    tiers = lambda cell: [line.strip() for line in (cell or "").splitlines()] if cell and "\n" in cell else []
    inp, out, cache = rows.get("input price"), rows.get("output price"), rows.get("context caching price")
    terms = []
    if re.search(r"invite-only", body.split("{% table %}")[0]):
        terms.append("invite-only private preview")
    if re.match(r"\[Yes\]", rows.get("used to improve our products", "")):
        terms.append("prompts and responses are used to improve Google's products")
    return _block(first(inp), first(out), first(cache) if cache else None,
                  terms + [f"input: {t}" for t in tiers(inp)] + [f"output: {t}" for t in tiers(out)]
                  + [f"context caching: {t}" for t in tiers(cache)])


def parse_google_thinking(raw: bytes, model: str) -> dict:
    """The thinking page's "Model | Default Thinking | Levels Supported" table, exact model row."""
    for header, rows in _md_tables(raw.decode("utf-8")):
        if [h.lower() for h in header[:3]] != ["model", "default thinking", "levels supported"]:
            continue
        for row in rows:
            if row[0].strip("`") == model:
                levels = [lv.strip() for lv in row[2].split(",") if lv.strip()]
                if not all(re.fullmatch(r"[a-z]+", lv) for lv in levels):
                    return {}
                out = {"reasoning_efforts": levels}
                default = re.fullmatch(r"On \(([a-z]+)\)", row[1].strip())
                if default and default.group(1) in levels:
                    out["reasoning_default"] = default.group(1)
                return out
    return {}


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


def together_batch_tier(raw: bytes, model: str, standard: dict) -> dict | None:
    """The batch page lists the few discounted models ("run at N% off"); "Models not listed run at standard rates".
    Returns the model's batch block, or None when the page states neither."""
    text = raw.decode("utf-8")
    section = _sections(text).get("discounted models", "")
    off = re.search(r"([0-9]+)% off", section)
    listed = set(re.findall(r"`([^`]+)`", section))
    base = {k: v for k, v in standard.items() if k not in ("currency", "tiers", "conditions")}
    if off and model in listed:
        return _scaled(base, 1 - int(off.group(1)) / 100, f"Together batch discount: {off.group(1)}% off")
    if "Models not listed run at standard rates" in section:
        return {**base, "conditions": ["Together bills batch jobs for this model at standard rates"]}
    return None


def _valid_block(block, *, long=False) -> bool:
    price = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
    allowed = {"input_per_1m", "output_per_1m", "cached_input_per_1m", "cache_write_per_1m",
               "above_input_tokens" if long else "long_context", "conditions"}
    if not isinstance(block, dict) or set(block) - allowed:
        return False
    if not price(block.get("input_per_1m")) or not price(block.get("output_per_1m")):
        return False
    if "cached_input_per_1m" in block and not price(block["cached_input_per_1m"]):
        return False
    writes = block.get("cache_write_per_1m", {})
    if not isinstance(writes, dict) or any(not re.fullmatch(r"[0-9]+[mh]", k) or not price(v) for k, v in writes.items()):
        return False
    conditions = block.get("conditions", [])
    if not isinstance(conditions, list) or any(not isinstance(c, str) for c in conditions):
        return False
    if long:
        above = block.get("above_input_tokens")
        return type(above) is int and above > 0
    return "long_context" not in block or _valid_block(block["long_context"], long=True)


def validate(record: dict, provider: str, model: str) -> dict:
    if not isinstance(record, dict):
        raise MetadataError("Model metadata must be an object")
    if record.get("provider") != provider or record.get("model") != model:
        raise MetadataError("Cached model metadata identity mismatch")
    allowed = {"provider", "model", "resolved_model", "context_window_tokens", "max_input_tokens", "max_output_tokens", "reasoning_efforts", "reasoning_default", "tool_api_formats", "capabilities", "pricing", "fetched_at", "sources", "field_sources", "metadata_status", "access_status", "inference_status", "warnings"}
    if set(record) - allowed:
        raise MetadataError("Unknown model metadata fields")
    for field in ("context_window_tokens", "max_output_tokens", "max_input_tokens"):
        if field in record and (type(record[field]) is not int or record[field] < 0):
            raise MetadataError("Stored token limits must be integers")
    for field in ("reasoning_efforts", "tool_api_formats", "warnings"):
        if field in record and (not isinstance(record[field], list) or any(not isinstance(v, str) for v in record[field])):
            raise MetadataError("Invalid model metadata list")
    default = record.get("reasoning_default")
    if default is not None and (not isinstance(default, str)
                                or (record.get("reasoning_efforts") and default not in record["reasoning_efforts"])):
        raise MetadataError("Invalid reasoning default")
    pricing = record.get("pricing")
    if pricing is not None:
        tiers = pricing.get("tiers", {}) if isinstance(pricing, dict) else None
        if (not isinstance(pricing, dict) or pricing.get("currency") != "USD"
                or not _valid_block({k: v for k, v in pricing.items() if k not in ("currency", "tiers")})
                or not isinstance(tiers, dict)
                or any(not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", k) or not _valid_block(v) for k, v in tiers.items())):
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
    def optional(url, what):
        """An enrichment page: its failure leaves those facts unknown with a warning, never fails registration."""
        try:
            return fetcher(url, None)
        except MetadataError as exc:
            record["warnings"].append(f"{exc}; {what} unknown")
            return None

    def enrich(url, raw, field):
        record["sources"].append(source(url, raw, "official_docs"))
        record["field_sources"].setdefault(field, []).append(url)

    if provider == "openai":
        url = OPENAI_DOCS + model + ".md"
        raw = fetcher(url, None)
        details = parse_openai_document(raw, model)
        pricing = parse_openai_pricing(raw)
        tiers_raw = optional(OPENAI_PRICING, "cache-write, long-context and tier prices") if pricing else None
        if tiers_raw is not None:
            pricing, notes = openai_full_pricing(pricing, parse_openai_tiers(tiers_raw, model))
            record["warnings"].extend(notes)
        take({**details, "pricing": pricing}, url, raw, "official_docs")
        if tiers_raw is not None:
            enrich(OPENAI_PRICING, tiers_raw, "pricing")
    elif provider == "anthropic":
        complete = all(record.get(k) for k in ("context_window_tokens", "max_output_tokens"))
        try:
            raw = fetcher(ANTHROPIC_DOCS, None)
        except MetadataError as exc:
            if not complete:
                raise
            record["warnings"].append(f"{exc}; the price stays unknown")   # limits came from the API
        else:
            overview_price = parse_anthropic_pricing(raw, model)
            facts = anthropic_overview_facts(raw, model)
            details = {"pricing": overview_price}
            if not complete:
                details.update(parse_anthropic_document(raw, model))
            if facts.get("reasoning_default") and not record.get("reasoning_default"):
                details["reasoning_default"] = facts["reasoning_default"]
            name = facts.get("name")
            prices_raw = optional(ANTHROPIC_PRICING, "cache, batch and fast-mode prices") if name else None
            full = parse_anthropic_prices(prices_raw, name) if prices_raw is not None else None
            if full and overview_price and (full["input_per_1m"], full["output_per_1m"]) != (
                    overview_price["input_per_1m"], overview_price["output_per_1m"]):
                record["warnings"].append("Anthropic pricing page and models overview disagree on the price; "
                                          "the price is left unknown")
                details["pricing"], full = None, None
            elif full:
                details["pricing"] = full
            effort_raw = None
            if name and not record.get("reasoning_efforts"):
                effort_raw = optional(ANTHROPIC_EFFORT, "reasoning efforts")
                efforts = parse_anthropic_efforts(effort_raw, name) if effort_raw is not None else None
                if efforts:
                    details["reasoning_efforts"] = efforts
            take(details, ANTHROPIC_DOCS, raw, "official_docs")
            if full:
                enrich(ANTHROPIC_PRICING, prices_raw, "pricing")
            if details.get("reasoning_efforts"):
                enrich(ANTHROPIC_EFFORT, effort_raw, "reasoning_efforts")
            if record.get("reasoning_default") and record.get("reasoning_efforts") \
                    and record["reasoning_default"] not in record["reasoning_efforts"]:
                record.pop("reasoning_default")
    elif provider == "google":
        if not record.get("context_window_tokens"):
            raise MetadataError("Google publishes model limits through its API only; a GEMINI_API_KEY is required")
        raw = fetcher(GOOGLE_PRICING, None)
        take({"pricing": parse_google_pricing(raw, model)}, GOOGLE_PRICING, raw, "official_docs")
        thinking_raw = optional(GOOGLE_THINKING, "thinking levels")
        thinking = parse_google_thinking(thinking_raw, model) if thinking_raw is not None else {}
        if thinking:
            take(thinking, GOOGLE_THINKING, thinking_raw, "official_docs")
    else:
        raw = fetcher(TOGETHER_DOCS, None)
        details = parse_together_document(raw, model)
        batch_raw = optional(TOGETHER_BATCH, "batch prices") if details.get("pricing") else None
        batch = together_batch_tier(batch_raw, model, details["pricing"]) if batch_raw is not None else None
        if batch:
            details["pricing"] = {**details["pricing"], "tiers": {"batch": batch}}
        take(details, TOGETHER_DOCS, raw, "official_docs")
        if batch:
            enrich(TOGETHER_BATCH, batch_raw, "pricing")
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

