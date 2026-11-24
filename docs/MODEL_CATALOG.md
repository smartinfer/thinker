# Model registration and metadata

Thinker owns provider model facts. Route catalogs still own endpoint, credentials,
protocol selection, aliases, and generation defaults. Registration does not add
routes, select defaults, perform paid inference, or grant qualification.

## Commands

```sh
thinker model discover --provider openai
thinker model register --provider openai --model gpt-6.1-sol
thinker model inspect --provider openai --model gpt-6.1-sol
thinker catalog refresh --registered
thinker catalog export --output ./models.json
```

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
restrictions are not inferred. Use a distinct deployment identity or an explicit
route override when a proxy imposes smaller limits than the upstream model.

## Sources and admission

Automatic acquisition supports OpenAI and Anthropic text/tool models. It first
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

The snapshot shape is `{"schema_version":"thinker.model-catalog.v1","models":{...}}`.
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
