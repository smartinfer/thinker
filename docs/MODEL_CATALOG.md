# Model registration and metadata

Thinker owns provider model facts. Route catalogs still own endpoint, credentials,
protocol selection, aliases, and generation defaults. Registration does not add
routes, select defaults, perform paid inference, or grant qualification.

## Commands

```sh
thinker model discover --provider openai            # also: anthropic, google, together
thinker model register --provider openai --model gpt-6.1-sol
thinker model register --provider together --model zai-org/GLM-5.3
thinker model inspect --provider openai --model gpt-6.1-sol
thinker model route --provider openai --model gpt-6.1-sol \
    --call-id openai:gpt-6-1-sol-medium.chat --reasoning-effort medium --registry spec/registry.yaml
thinker catalog refresh --registered
thinker catalog export --output ./models.json
```

## Providers, sources and credentials

| Provider | Discovery | Limits | Price | Reasoning | Credential |
|---|---|---|---|---|---|
| openai | `GET /v1/models` | model page (`developers.openai.com/api/docs/models/<id>.md`) | the model page's Standard text-token table (stated surcharges kept as conditions); the pricing page (`/api/docs/pricing.md`) adds cache writes (30m, 12h), long-context prices (>272K) and the Batch, Flex, Fast and Ultrafast tables; a tier the model page states only in words ("Batch and Flex prices are 50% lower than Standard") is derived and labelled as derived | the model page's `reasoning.effort` sentence and its `(default)` | `OPENAI_API_KEY` (discovery needs it) |
| anthropic | `GET /v1/models`, else the official overview's "Claude API ID" row | API `max_input_tokens`/`max_tokens`, else the overview table | the overview's Pricing row in the model's exact column ("From $…" is not a price); the pricing page adds cache writes (5m, 1h), cache hits, prompt-length prices, Batch and Fast mode; it must agree with the overview or the price stays unknown | the API's effort capabilities, else the effort page (levels "Available on" the model's display name); default effort from the overview | `ANTHROPIC_API_KEY` (optional) |
| google | `GET /v1beta/models` (generateContent models), else the pricing page's model sections | API `inputTokenLimit`/`outputTokenLimit` (required: Google publishes limits through its API only) | `aistudio.google.com/docs/pricing.md.txt`, paid tier: the Standard tab is the price and every other tab (Batch, Flex, Priority, Contributor) a tier; the first amount is the price, prompt-size or date tiers and the tier's terms are kept as conditions | the thinking page's "Levels Supported" and "Default Thinking" | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| together | `GET /v1/models` (chat), else the serverless-models table | the table's context length: one shared input+output window (recorded as both, with a warning) | the table's input / cached input / output prices; Batch from the batch page (its discounted models, otherwise standard rates) | not published | `TOGETHER_API_KEY` (optional) |
Together model ids keep their organization (`together/zai-org/GLM-5.3`). A documentation fallback is reported in
the discovery result (`source`, `warning`).

**Prices.** `pricing` is the standard price block plus `currency: "USD"` and optional `tiers`:

```json
{"currency": "USD", "input_per_1m": 2, "output_per_1m": 10, "cached_input_per_1m": 0.1,
 "cache_write_per_1m": {"30m": 2.5, "12h": 5},
 "long_context": {"above_input_tokens": 272000, "input_per_1m": 4, "output_per_1m": 15},
 "conditions": ["..."],
 "tiers": {"batch": {"input_per_1m": 1, "output_per_1m": 5}, "fast": {"input_per_1m": 4, "output_per_1m": 20}}}
```

Every block (standard or tier) has input and output per 1M tokens and optionally a cached-input (cache hit) price,
cache-write prices by cache duration, a `long_context` block for prompts above a size, and the provider's stated
conditions verbatim. Tier names are the provider's own (`batch`, `flex`, `fast`, `priority`, `ultrafast`,
`contributor`, ...). Everything is read only from the provider's official pages for the exact model. A price that
cannot be read exactly is **absent** (unknown, with a warning), never zero; a missing enrichment page leaves only
those facts unknown.

**Reasoning.** `reasoning_efforts` lists the levels the provider documents for the model, in increasing order, and
`reasoning_default` the level used when none is given. Absent means the provider does not publish them.
A generated route carries `reasoning: {efforts, api}` from these levels, without a default: the provider's own
default is not written as Thinker's (see the route reasoning metadata in GO_USER_MANUAL.md).

**Routes.** `thinker model route` renders a registry route from a registered record: limits and price from the
catalog, the provider's adapter and payload style, reasoning effort only if the model lists it. It refuses a
model without an official price, and for Together requires `--max-output-tokens` (the operating output cap; the
published window is shared). `--registry PATH` replaces the route with the same `call_id` (only the generator's
own note lines go with it) or appends it.

All commands except discovery accept `--catalog PATH`. The default is
`~/.cache/thinker/models/catalog.json`. `model ensure` is an initialization helper:
it reuses registered metadata, and registers a missing model once under a file
lock. `--offline` prohibits registration and accepts existing valid snapshots,
including old ones. An invalid existing catalog fails rather than being replaced.

`register` explicitly refreshes one model. `catalog refresh --registered` refreshes
all non-override entries and publishes only if every refresh succeeds. It does
not discover or activate additional models. Refresh is operator-controlled;
inspection recommends refresh after 24 hours, but no scheduler is installed.
Concurrent registrations share a lock. Every publication retains a copy under
`snapshots/<sha256>.json`; exports can be pinned for reproducible jobs. The revision
is SHA-256 of the complete file bytes, so consumers can verify it without relying
on JSON serialization conventions. Failed refreshes leave the current file intact.

Private deployments can register explicit limits:

```sh
thinker model register --provider private --model my-model \
  --context-window-tokens 32000 --max-output-tokens 4096
```

Those records are labelled `explicit`, are not overwritten by bulk refresh, and
do not claim vendor verification. Account quotas, prices, and deployment-specific
restrictions are not inferred (prices come only from the official
pages above). Use a distinct deployment identity or an explicit
route override when a proxy imposes smaller limits than the upstream model.

## Sources and admission

Automatic acquisition supports OpenAI, Anthropic, Google and Together text/tool models. It first
uses explicit API fields and fills missing facts from official documentation.
OpenAI model pages are also checked for explicit tool API restrictions and
reasoning settings. API/document conflicts or unparseable limits fail closed.
No family-name guesses, LLM extraction, or third-party metadata feeds are used.
The current parsers intentionally reject conditional/ambiguous documented limits.

Records preserve context, input and output ceilings separately, optional reasoning
settings/protocol restrictions, raw structured capabilities when available, source
hashes, per-field source URLs, and acquisition time. Absent optional fields mean
unknown, not unsupported. `metadata_status`, `access_status`, and `inference_status`
are independent: an authenticated model lookup verifies metadata access only;
it does not prove successful inference or qualification. A public-doc fallback
after an API failure records the failure and leaves access unknown.

Credentials come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`; they are never stored
in snapshots. Retrieval allows only official HTTPS hosts and same-host redirects.
Provider metadata fetches are bounded and make GET requests only.

## Python and Go contract

The snapshot shape is `{"schema_version":"thinker.model-catalog.v2","models":{...}}`. v2 added tiered prices,
cache writes, long-context prices and `reasoning_default`; readers accept v1 snapshots (a v1 snapshot is a valid v2
one) and writers publish v2. A reader that only knows v1 refuses a v2 snapshot.
Keys are exact `provider/model` identities. Model aliases keep both the requested
identity and provider-resolved model ID when available; an alias refresh can create
a new revision. Pin exact model IDs when stable provider execution is required.

Python: `read_snapshot`, `lookup`, `ensure_model`, `input_budget`, and
`validate_request` live in `thinker.registry.model_catalog`. For existing routes,
`RegistryStore.load_model_catalog(path)` pins a snapshot and
`resolve_route_with_metadata(call_id)` returns the route, detached metadata, and
revision. `Thinker.from_files(..., model_catalog_path=...)` exposes the same path.
Legacy route files remain compatible; they do not trigger network discovery.

Go: `LoadModelCatalog` / `ParseModelCatalog`, `ResolveModel`,
`ModelMetadata.ValidateRequest`, and `InputBudget` provide the same offline
contract. Loading and resolving never run Python or contact a provider. A caller
may explicitly invoke `thinker model ensure` at initialization, then load the
result. Python and Go tests read `spec/fixtures/model-catalog.json` and verify the
same revision, identity, ceilings, and budget. Returned records are detached.

For shared-context models the input allowance is
`min(context - reserved_output, max_input_if_known) - safety`. Output includes
reasoning tokens. This is capacity arithmetic, not a tokenizer. Harnesses retain
control of token estimation, compaction, and additional application caps. Legacy
inference paths continue using their existing route limits unless the application
opts into this metadata contract; the catalog does not silently rewrite routes.

## Validation

The regression suite covers official-source parsing, source conflicts, exact model
identity, discovery pagination, concurrent ensure, offline use, failed refresh
preservation, immutable revisions, overrides, decimal model IDs, and Go/Python
snapshot consumption. Live registration is optional and separate from inference.
