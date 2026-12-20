# VESPER Model Registry

## Purpose and architecture

IA-03 extends the existing runtime model state rather than introducing a second routing authority. `RuntimeStateManager` in `app/core/runtime_state.py` remains the authoritative in-process inventory and active-model state. `ModelManager` in `app/llm/model_manager.py` owns configured-model registration, provider discovery, availability probes, refresh, and capability checks. `ModelCatalog` in `app/llm/model_catalog.py` stores advertised and verified capability evidence. Existing inference continues through `OllamaClient` and `OnlineLLMClient`; this registry does not select or route requests.

The existing `CapabilityDiscoveryEngine` is for tools and extensions. Model entries are not mixed into that tool capability namespace.

## Registry responsibilities

- Keep configured models distinct from discovered models. Discovered cloud catalog entries that are not configured are inspectable but `configured=False`, so existing explicit model switching cannot accidentally select them.
- Track provider/runtime, local/cloud location, install/authentication/reachability/inference state, metadata, and active model status.
- Refresh discovery explicitly via `ModelManager.refresh_inventory()`. Refresh is read-only: it lists metadata, does not download models, alter the active route, or perform inference.
- Keep model selection/adaptive routing for later phases.

## Provider interfaces

Provider discovery is currently implemented in `ModelManager` using bounded standard-library HTTP calls:

- **Ollama:** `GET /api/tags` discovers installed local tags. Returned details include family, parameter size, and quantization where the runtime provides them. The configured `OLLAMA_MODEL` is separately registered as a selectable model.
- **OpenAI-compatible cloud endpoint (currently named `groq` in the existing code):** the configured endpoint's `/models` response is read when credentials and URL exist.
- **Gemini:** the authenticated models endpoint is read when a key is configured.

Cloud discovery does not imply the model is configured for VESPER or usable for inference. Existing `is_available()` probes and `note_inference_result()` continue to report operational outcomes. Network and provider adapters can be replaced or expanded behind these provider-specific discovery branches in a future change without changing the descriptor contract.

## Model metadata

`ModelDescriptor` captures stable identity (`provider:model`), display name, local/cloud status, configured/installed/authenticated/reachable/inference-verified state, runtime, optional context capacity, modalities, and provider-supplied hardware details. Unknown values remain `None`, empty, or `unknown`; the registry does not estimate tokenizer-specific context sizes or infer host hardware needs from model names.

Two additional fields record where metadata came from and whether streaming is supported:

- `metadata_source` — the live provider API the descriptor was last learned from (for example `"ollama:api_tags"`, `"groq:models"`, `"gemini:models"`), or `"configured:default"` when it was only registered from settings and never refreshed from a live provider API. Empty means the origin is not recorded.
- `supports_streaming` — whether the model supports streaming, set only when a live provider API reports it. Unknown stays `False`.

`RuntimeStateManager.describe()` exposes the model inventory and refresh timestamp alongside existing active/previous model and provider-health state. `ModelManager.describe_runtime()` adds per-model capability evidence. Health timestamps and errors are process-local operational state, not durable telemetry.

## Advertised and verified capabilities

`ModelCatalog` stores `advertised` and `verified` maps separately. Provider-family defaults are not treated as model evidence. A `verified` entry appears only after an explicit check; `False` means the check failed or the adapter does not support that check, and is not equivalent to a provider's advertised claim.

`verify_capability()` supports a harmless named-function probe for current Ollama, OpenAI-compatible, and Gemini adapters. It asks for a side-effect-free `registry_probe` call and records whether that call was returned; it never executes the returned function. Structured output currently has no constrained-output mode in the production adapters, so it is recorded unsupported by the verifier. Reasoning and coding quality are not mechanically verified in IA-03.

These checks send a real prompt to the configured model and may consume provider resources. Callers should invoke them explicitly, not on every refresh. No probe sends tool calls to the application executor.

## Discovery, refresh, availability, and health

Construction performs the existing configured inventory initialization and active-model availability checks. `refresh_inventory()` refreshes provider catalogs; it does not imply inference health. `is_available()` probes a provider/model using existing semantics. Successful inference is recorded through existing `note_inference_result()` callbacks. The meanings remain distinct: discovered, configured, installed, authenticated, reachable, and inference-verified are not interchangeable.

### Discovery cache

`refresh_inventory(force=False)` caches its result for a TTL (60 seconds by default). Repeated refreshes within the TTL reuse the cached result instead of re-probing every provider, so ordinary conversations and repeated status checks do not burn network round trips. Pass `force=True` to bypass the cache and re-probe all providers. Because discovery is read-only (it never alters the active route or performs inference), a stale cache only delays visibility of newly installed or removed models, never correctness of routing.

### Added and removed models

Each refresh reports `added` and `removed` model keys compared with the previous refresh, so callers can detect newly installed local models and models that disappeared from a provider catalog. Stale unconfigured rows are removed by `remove_discovered()` while configured entries are always retained.

## Configuration

Existing settings remain authoritative: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `ONLINE_API_BASE_URL`, `ONLINE_API_KEY`, `ONLINE_MODEL`, `GEMINI_API_KEY`, and `GEMINI_MODEL`. No new package or paid provider is required. Cloud requests occur only when the corresponding provider is configured. Refresh does not pull models.

## Security and limitations

- Credentials are read from existing settings and are never included in descriptors or snapshots.
- Provider catalog responses are treated as untrusted metadata; they cannot change permissions, tools, or the active model.
- Capability probes use fixed prompts and a fixed inert function declaration. Returned arguments are ignored and not executed.
- Provider model lists and metadata vary; fields may be absent and cloud catalogs may list models unusable by the configured account.
- Runtime inventory, verification evidence, and health are in-memory only. Model latency/resource benchmarking belongs to IA-04.
- Live provider availability depends on the machine's current network and runtime. Unit tests mock endpoints and do not establish provider functionality.
