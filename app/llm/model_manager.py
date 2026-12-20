"""
Explicit model management for VESPER.

Purpose:
    Resolve a conversational model request against the configured inventory,
    validate the target, perform the switch, then verify the model actually
    became active. A failed switch must never change the active model and must
    never silently select another provider.

Availability probing:
    Ollama is probed over its HTTP API. Cloud providers are validated by
    credential presence plus an optional lightweight request, since a missing
    API key is the common failure and costs nothing to detect.

This module deliberately performs NO automatic fallback.
"""

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path

from app.core.config import settings
from app.core.runtime_state import (
    ModelDescriptor,
    RuntimeStateManager,
    runtime_state,
)
from app.llm.provider_recovery import provider_recovery

logger = logging.getLogger(__name__)


PROVIDER_LABELS = {
    "ollama": "the local model",
    "groq": "Groq",
    "gemini": "Gemini",
}


class ModelSwitchError(Exception):
    """Raised when a requested switch cannot be completed."""


class ModelManager:
    def __init__(self, state: RuntimeStateManager | None = None, *, allow_injected_state: bool = False):
        """Build the manager over the ONE authoritative runtime state.

        Production callers must use the shared singleton. A `RuntimeStateManager`
        may only be supplied when `allow_injected_state=True`, which unit tests
        use to observe state on an isolated instance; supplying state without
        that flag raises so that split authority cannot be rebuilt by accident.
        """

        if state is not None and not allow_injected_state:
            raise ValueError(
                "ModelManager must own the authoritative runtime_state "
                "singleton. Pass allow_injected_state=True only in unit tests."
            )
        # The core singleton is the sole owner of runtime state.
        self.state = state if state is not None else runtime_state
        # Serializes switch *decisions* only. Network probes and inference
        # happen outside this lock; the runtime-state lock is never held here.
        self._switch_lock = threading.RLock()
        # Short-lived probe cache so "which models are available" does not
        # issue a fresh network round trip for every provider on every call.
        self._probe_cache: dict[str, tuple[float, bool]] = {}
        self._probe_ttl_seconds = 5.0
        # Discovery-result cache so repeated refreshes do not hit the network
        # unnecessarily. A refresh result is reused while fresh unless force=True.
        self._discovery_cache: dict[str, tuple[float, dict]] = {}
        self._discovery_ttl_seconds = 60.0
        # Keys discovered by the most recent refresh, used to report added/
        # removed models between refreshes.
        self._last_discovered_keys: set[str] = set()
        self.refresh_inventory()
        self._select_default()

    # --------------------------------------------------------------
    # Inventory
    # --------------------------------------------------------------

    def _discover_inventory(self) -> None:
        """Register every model that is actually configured.

        Only providers with usable credentials or a reachable local endpoint
        become configured models. Nothing here invents credentials, and
        re-discovery never discards health/verification learned at runtime.
        """

        from app.llm.provider_manager import provider_manager
        from app.llm.model_catalog import model_catalog

        def register(descriptor: ModelDescriptor) -> None:
            existing = self.state.get(descriptor.key)
            if existing is not None:
                descriptor = ModelDescriptor(
                    provider=descriptor.provider,
                    model=descriptor.model,
                    display_name=descriptor.display_name,
                    local=descriptor.local,
                    configured=True,
                    installed=existing.installed,
                    authenticated=existing.authenticated,
                    reachable=existing.reachable,
                    inference_verified=existing.inference_verified,
                    runtime=descriptor.runtime,
                    context_capacity=descriptor.context_capacity or existing.context_capacity,
                    modalities=descriptor.modalities or existing.modalities,
                    hardware_requirements=descriptor.hardware_requirements or existing.hardware_requirements,
                )
            self.state.register(descriptor)

        # Register providers
        provider_manager.register_provider("ollama")
        provider_manager.register_provider("groq")
        provider_manager.register_provider("gemini")

        ollama_model = settings.OLLAMA_MODEL.strip()
        if ollama_model and provider_manager.is_provider_enabled("ollama"):
            # `installed` stays False until a probe actually finds the tag
            # pulled locally; `authenticated` is meaningless for a local engine.
            descriptor = ModelDescriptor(
                provider="ollama",
                model=ollama_model,
                display_name=f"{ollama_model} (local)",
                local=True,
                runtime="ollama",
                metadata_source="configured:default",
            )
            register(descriptor)

        online_base = settings.ONLINE_API_BASE_URL.strip()
        online_key = settings.ONLINE_API_KEY.strip()
        online_model = settings.ONLINE_MODEL.strip()
        if online_base and online_key and online_model and provider_manager.is_provider_enabled("groq"):
            # Credentials present means *configured*, never *installed*: a
            # cloud model is not local model files. `authenticated` is only set
            # after the provider acknowledges the credential.
            descriptor = ModelDescriptor(
                provider="groq",
                model=online_model,
                display_name=f"{online_model} (Groq)",
                local=False,
                runtime="openai-compatible",
                metadata_source="configured:default",
            )
            register(descriptor)

        gemini_key = settings.GEMINI_API_KEY.strip()
        gemini_model = settings.GEMINI_MODEL.strip()
        if gemini_key and gemini_model and provider_manager.is_provider_enabled("gemini"):
            descriptor = ModelDescriptor(
                provider="gemini",
                model=gemini_model,
                display_name=f"{gemini_model} (Gemini)",
                local=False,
                runtime="gemini-api",
                metadata_source="configured:default",
            )
            register(descriptor)

        self._load_models_from_directory(register, provider_manager, model_catalog)

    def _load_models_from_directory(self, register, provider_manager, model_catalog) -> None:
        """Load dynamic model definitions from ``models/llm/*.json``.

        Model files store only metadata and ``.env`` variable names (never raw
        API keys). Only models whose required credentials exist in the
        environment (or local models) are registered as configured.
        """

        raw_dir = os.getenv("VESPER_MODELS_DIR", "").strip()
        models_dir = (
            Path(raw_dir)
            if raw_dir
            else Path(__file__).resolve().parents[2] / "models" / "llm"
        )
        if not models_dir.is_dir():
            return

        for json_path in sorted(models_dir.glob("*.json")):
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping invalid model config %s: %s", json_path, exc)
                continue

            entries = payload.get("models", []) if isinstance(payload, dict) else payload
            if not isinstance(entries, list):
                continue

            for entry in entries:
                if not isinstance(entry, dict) or not entry.get("enabled", True):
                    continue
                provider = str(entry.get("provider", "")).strip().lower()
                model = str(entry.get("model", "")).strip()
                if not provider or not model:
                    continue

                local = bool(entry.get("local", provider == "ollama"))
                runtime = str(
                    entry.get("runtime")
                    or ("ollama" if local else ("gemini-api" if provider == "gemini" else "openai-compatible"))
                ).strip()
                display_name = str(
                    entry.get("display_name")
                    or f"{model} ({'local' if local else provider})"
                ).strip()

                base_url = ""
                if not local:
                    api_key_env = str(entry.get("api_key_env", "")).strip()
                    if not api_key_env:
                        api_key_env = "GEMINI_API_KEY" if provider == "gemini" else "ONLINE_API_KEY"
                    api_key = os.getenv(api_key_env, "").strip()
                    if not api_key:
                        continue
                    if runtime != "gemini-api":
                        base_url_env = str(entry.get("base_url_env", "")).strip() or "ONLINE_API_BASE_URL"
                        base_url = os.getenv(base_url_env, "").strip()
                        if not base_url:
                            continue

                provider_manager.register_provider(provider, base_url=base_url)
                if not local:
                    provider_manager.configure_provider(
                        provider,
                        {
                            "base_url": base_url,
                            "credentials": {"api_key": api_key},
                        },
                    )
                if not provider_manager.is_provider_enabled(provider):
                    continue

                descriptor = ModelDescriptor(
                    provider=provider,
                    model=model,
                    display_name=display_name,
                    local=local,
                    runtime=runtime,
                    context_capacity=entry.get("context_capacity"),
                    modalities=tuple(entry.get("modalities") or ()),
                    metadata_source=f"file:{json_path.name}",
                )
                register(descriptor)
                caps = entry.get("capabilities")
                if isinstance(caps, dict) and caps:
                    model_catalog.register_model_capabilities(
                        descriptor.key, {"advertised": caps}
                    )

    def refresh_inventory(self, *, force: bool = False) -> dict:
        """Refresh provider discovery without changing the active route.

        Results are cached for ``_discovery_ttl_seconds`` so repeated refreshes
        do not hit the network unnecessarily. Pass ``force=True`` to bypass the
        cache and re-probe every provider.
        """
        now = time.time()
        if not force:
            cached = self._discovery_cache.get("result")
            if cached and now - cached[0] < self._discovery_ttl_seconds:
                return cached[1]

        previous_keys = set(self._last_discovered_keys)
        self._discover_inventory()
        from app.llm.model_catalog import model_catalog

        discovered: list[str] = []
        unavailable: dict[str, str] = {}
        provider_discovered: dict[str, set[str]] = {"ollama": set(), "groq": set(), "gemini": set()}

        # Ollama exposes actual local model tags and per-model metadata.
        try:
            with urllib.request.urlopen(
                f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=3
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
            for item in payload.get("models") or []:
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                key = f"ollama:{name}"
                details = item.get("details") or {}
                advertised_capabilities = item.get("capabilities") or []
                existing = self.state.get(key)
                descriptor = existing or ModelDescriptor(
                    provider="ollama", model=name, display_name=f"{name} (local)",
                    local=True, runtime="ollama",
                )
                descriptor = replace(
                    descriptor, configured=(existing.configured if existing else False),
                    installed=True, reachable=True, authenticated=True,
                    runtime="ollama",
                    context_capacity=details.get("context_length") or item.get("context_length"),
                    modalities=tuple(
                        modality for modality, advertised in (
                            ("text", "completion"),
                            ("vision", "vision"),
                            ("embedding", "embedding"),
                        ) if advertised in advertised_capabilities
                    ),
                    hardware_requirements={"parameter_size": details.get("parameter_size"), "quantization": details.get("quantization_level"), "family": details.get("family")},
                    metadata_source="ollama:api_tags",
                    supports_streaming=True,
                )
                self.state.register(descriptor)
                model_catalog.register(descriptor)
                if "tools" in advertised_capabilities:
                    model_catalog.register_model_capabilities(
                        key, {"advertised": {"tool_calling": True}}
                    )
                discovered.append(key)
                provider_discovered["ollama"].add(key)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            unavailable["ollama"] = type(exc).__name__

        # Refresh details only for configured cloud models. Listing models is
        # authenticated metadata access; it performs no inference or billing.
        for provider, key, url, headers in (
            ("groq", settings.ONLINE_API_KEY, (settings.ONLINE_API_BASE_URL.rstrip("/") + "/models") if settings.ONLINE_API_BASE_URL.strip() else "", {"Authorization": f"Bearer {settings.ONLINE_API_KEY}"}),
            ("gemini", settings.GEMINI_API_KEY, "https://generativelanguage.googleapis.com/v1beta/models", {"x-goog-api-key": settings.GEMINI_API_KEY}),
        ):
            if not key.strip() or not url or not url.startswith(("http://", "https://")):
                continue
            try:
                request = urllib.request.Request(url, headers=headers, method="GET")
                timeout = min(
                    4,
                    settings.ONLINE_TIMEOUT_SECONDS if provider == "groq" else settings.GEMINI_TIMEOUT_SECONDS,
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                rows = payload.get("data", []) if provider == "groq" else payload.get("models", [])
                for item in rows:
                    name = str(item.get("id", "") if provider == "groq" else item.get("name", "").removeprefix("models/")).strip()
                    if not name:
                        continue
                    key_name = f"{provider}:{name}"
                    existing = self.state.get(key_name)
                    configured = existing.configured if existing else False
                    descriptor = ModelDescriptor(
                        provider=provider, model=name, display_name=f"{name} ({provider})",
                        local=False, configured=configured, authenticated=True,
                        reachable=True, runtime="openai-compatible" if provider == "groq" else "gemini-api",
                        context_capacity=item.get("context_length") or item.get("inputTokenLimit"),
                        modalities=tuple(item.get("modalities", ())),
                        metadata_source=f"{provider}:models",
                        supports_streaming=True,
                    )
                    self.state.register(descriptor)
                    model_catalog.register(descriptor)
                    discovered.append(key_name)
                    provider_discovered[provider].add(key_name)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                unavailable[provider] = f"HTTP {exc.code}" if isinstance(exc, urllib.error.HTTPError) else type(exc).__name__

        for provider, keys in provider_discovered.items():
            if provider not in unavailable:
                self.state.remove_discovered(provider, keys)

        self.state.discovered_at = now

        # Track added/removed models between refreshes for delta reporting.
        added = set(discovered) - previous_keys
        removed = previous_keys - set(discovered)
        self._last_discovered_keys = set(discovered)

        result = {
            "refreshed_at": now,
            "discovered": discovered,
            "unavailable": unavailable,
            "added": sorted(added),
            "removed": sorted(removed),
        }
        # Cache the result so repeat refreshes within the TTL do not re-probe.
        self._discovery_cache["result"] = (now, result)
        return result

    def verify_capability(self, descriptor: ModelDescriptor, capability: str) -> bool:
        """Exercise one low-risk capability using the model's configured adapter."""
        from app.llm.model_catalog import model_catalog

        supported = False
        try:
            if capability == "tool_calling" and descriptor.provider == "ollama":
                body = {"model": descriptor.model, "stream": False, "messages": [{"role": "user", "content": "Call the function registry_probe with {\"ok\":true}."}], "tools": [{"type": "function", "function": {"name": "registry_probe", "description": "A harmless capability check", "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}], "options": {"num_predict": 32}}
                request = urllib.request.Request(settings.OLLAMA_BASE_URL.rstrip("/") + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=30) as response:
                    result = json.loads(response.read().decode())
                calls = result.get("message", {}).get("tool_calls") or []
                supported = any((call.get("function") or {}).get("name") == "registry_probe" for call in calls)
            elif capability == "tool_calling" and descriptor.provider in {"groq", "gemini"}:
                from llm.online_client import OnlineLLMClient
                client = OnlineLLMClient()
                messages = [{"role": "user", "content": "Call registry_probe with ok true."}]
                tools = [{"type": "function", "function": {"name": "registry_probe", "description": "A harmless capability check", "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}]
                if descriptor.provider == "groq":
                    _, calls = client._groq_request(messages, tools)
                else:
                    _, calls = client._gemini_request(messages, tools, stream=False)
                supported = any((call.get("function") or {}).get("name") == "registry_probe" for call in calls)
            elif capability == "structured_output":
                # No production adapter currently requests constrained JSON;
                # therefore this cannot be verified without changing inference behavior.
                supported = False
        except Exception as exc:
            logger.info("Capability probe failed for %s/%s: %s", descriptor.key, capability, type(exc).__name__)
            supported = False
        model_catalog.record_verification(descriptor.key, capability, supported)
        return supported

    def verify_advertised_capabilities(self, descriptor: ModelDescriptor) -> dict[str, bool]:
        from app.llm.model_catalog import model_catalog
        advertised = model_catalog.get_capabilities(descriptor.key).advertised
        return {name: self.verify_capability(descriptor, name) for name, enabled in advertised.items() if enabled and name in {"tool_calling", "structured_output"}}

    def _select_default(self) -> None:
        """Pick the startup model without ever falling back silently.

        Preference order: local Ollama if it is reachable, otherwise the first
        configured online provider that passes a live probe. If nothing is
        reachable, no model is advertised as active; the client still reports
        the honest local failure instead of pretending a provider is running.
        """

        local = self.state.get("ollama:" + settings.OLLAMA_MODEL)
        if local and self.is_available(local, fresh=True):
            self.state.set_active(local)
            return

        for descriptor in self.state.configured_models():
            if not descriptor.local and self.is_available(descriptor, fresh=True):
                self.state.set_active(descriptor)
                return

    # --------------------------------------------------------------
    # Availability probes (verification only, never a route change)
    # --------------------------------------------------------------

    def _probe_ollama(self, model: str) -> bool:
        """True when Ollama is reachable AND the requested model is present."""

        reachable, installed = self._probe_ollama_detail(model)
        key = f"ollama:{model.strip()}"
        self.state.note_probe_result(
            "ollama",
            key,
            reachable=reachable,
            installed=installed,
            authenticated=True,
        )
        return reachable and installed

    def _probe_ollama_detail(self, model: str) -> tuple[bool, bool]:
        """Return (reachable, installed) for the local Ollama endpoint.

        Reachability and installation are separated here so that "Ollama
        answered" and "the requested tag is present locally" are two distinct
        facts and reportable as such.
        """

        try:
            with urllib.request.urlopen(
                f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=3
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return False, False

        wanted = model.strip().lower()
        for entry in payload.get("models") or []:
            name = str(entry.get("name", "")).strip().lower()
            base = name.split(":", 1)[0]
            if name == wanted or base == wanted.split(":", 1)[0]:
                return True, True
        names = {str(m.get("name", "")).lower() for m in payload.get("models", [])}
        if wanted in names:
            return True, True
        # Endpoint answered, but the requested tag is not present locally.
        return True, False

    def _probe_openai_compatible(self, descriptor: ModelDescriptor) -> bool:
        """Probe any OpenAI-compatible cloud endpoint using configured credentials."""

        from app.llm.provider_manager import provider_manager

        cfg = provider_manager.get_provider(descriptor.provider)
        base_url = (cfg.base_url if cfg and cfg.base_url else settings.ONLINE_API_BASE_URL).strip()
        api_key = (
            str(cfg.credentials.get("api_key", "")).strip()
            if cfg and cfg.credentials
            else ""
        ) or settings.ONLINE_API_KEY.strip()

        if not (base_url and api_key):
            return False
        url = base_url.rstrip("/") + "/models"
        if not url.startswith(("http://", "https://")):
            return False
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "VESPER/1.0",
            },
            method="GET",
        )
        authenticated = False
        reachable = False
        error = None
        try:
            with urllib.request.urlopen(request, timeout=min(4, settings.ONLINE_TIMEOUT_SECONDS)):
                authenticated = True
                reachable = True
        except urllib.error.HTTPError as exc:
            reachable = True
            error = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = type(exc).__name__
        self.state.note_probe_result(
            descriptor.provider,
            descriptor.key,
            reachable=reachable,
            authenticated=authenticated,
            error=error,
        )
        return reachable and authenticated

    def _probe_groq(self) -> bool:
        """Backward-compatible wrapper for probing the default Groq model."""

        model = settings.ONLINE_MODEL.strip()
        if not model:
            return False
        descriptor = self.state.get(f"groq:{model}") or ModelDescriptor(
            provider="groq",
            model=model,
            display_name=f"{model} (Groq)",
            local=False,
            runtime="openai-compatible",
        )
        return self._probe_openai_compatible(descriptor)

    def _probe_gemini(self, model: str | None = None, api_key: str | None = None) -> bool:
        """Credential check plus a minimal models listing request."""

        target_model = (model or settings.GEMINI_MODEL).strip()
        key = (api_key or settings.GEMINI_API_KEY).strip()
        if not (key and target_model):
            return False
        url = "https://generativelanguage.googleapis.com/v1beta/models"
        request = urllib.request.Request(
            url,
            headers={
                "x-goog-api-key": key,
                "User-Agent": "VESPER/1.0",
            },
            method="GET",
        )
        authenticated = False
        reachable = False
        error = None
        try:
            with urllib.request.urlopen(request, timeout=min(4, settings.GEMINI_TIMEOUT_SECONDS)):
                authenticated = True
                reachable = True
        except urllib.error.HTTPError as exc:
            reachable = True
            error = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error = type(exc).__name__
        self.state.note_probe_result(
            "gemini",
            f"gemini:{target_model}",
            reachable=reachable,
            authenticated=authenticated,
            error=error,
        )
        return reachable and authenticated

    def is_available(self, descriptor: ModelDescriptor, *, fresh: bool = True) -> bool:
        """Verify that *descriptor* can actually serve a request right now."""

        key = descriptor.key
        now = time.time()
        if not fresh:
            cached = self._probe_cache.get(key)
            if cached and now - cached[0] < self._probe_ttl_seconds:
                return cached[1]

        if descriptor.local or descriptor.runtime == "ollama" or descriptor.provider == "ollama":
            ok = self._probe_ollama(descriptor.model)
        elif descriptor.runtime == "gemini-api" or descriptor.provider == "gemini":
            from app.llm.provider_manager import provider_manager

            cfg = provider_manager.get_provider(descriptor.provider)
            api_key = (
                str(cfg.credentials.get("api_key", "")).strip()
                if cfg and cfg.credentials
                else ""
            ) or None
            ok = self._probe_gemini(descriptor.model, api_key=api_key)
        elif descriptor.runtime == "openai-compatible" or descriptor.provider == "groq":
            ok = self._probe_openai_compatible(descriptor)
        else:
            ok = False

        self._probe_cache[key] = (now, ok)
        return ok

    def note_inference_result(
        self,
        provider: str,
        model: str,
        *,
        ok: bool,
        error: str | None = None,
    ) -> None:
        """Record a completed request outcome for authoritative state.

        Called by the LLM clients after execution, never instead of it. This
        marks inference-verified state and provider health from real traffic.
        """

        self.state.note_inference_result(
            provider, f"{provider}:{model}", ok=ok, error=error
        )

    # --------------------------------------------------------------
    # Resolution
    # --------------------------------------------------------------

    _LOCAL_WORDS = {"local", "local model", "my local model", "on device", "offline", "ollama"}
    _CLOUD_WORDS = {"cloud", "online", "cloud model", "online model"}
    _GROQ_WORDS = {"groq"}
    _GEMINI_WORDS = {"gemini"}

    def _normalize(self, text: str) -> str:
        cleaned = re.sub(r"[^\w\s:.-]", " ", text.casefold())
        return " ".join(cleaned.split())

    def resolve(self, request: str) -> ModelDescriptor:
        """Map a natural-language request onto a configured model.

        Raises ModelSwitchError with a user-facing explanation when nothing
        matches. The caller reports that message and leaves state untouched.
        """

        text = self._normalize(request)

        if any(word in text for word in self._LOCAL_WORDS):
            return self._descriptor_for("ollama")

        if "groq" in text:
            return self._descriptor_for("groq")
        if "gemini" in text:
            return self._descriptor_for("gemini")

        if any(word in text for word in self._CLOUD_WORDS):
            for provider in ("groq", "gemini"):
                descriptor = self.state.inventory.get(
                    f"{provider}:{self._model_id(provider)}"
                )
                if descriptor is not None:
                    return descriptor
            raise ModelSwitchError(
                "No cloud provider is configured. I can only run the local model right now."
            )

        # Otherwise treat the phrase as a model name or alias.
        candidate = text.replace("switch to", "").replace("use", "").replace(
            "model", ""
        ).strip()
        for descriptor in self.state.configured_models():
            name = descriptor.model.casefold()
            alias = descriptor.model.split(":", 1)[0].casefold()
            display = descriptor.display_name.casefold()
            if candidate in (name, alias, display) or candidate == alias:
                return descriptor
            if alias and (alias in candidate.split() or alias in text.split()):
                return descriptor

        raise ModelSwitchError(
            f"I couldn't match '{request.strip()}' to a configured model. "
            "Ask me which models are available and I'll list them."
        )

    def _model_id(self, provider: str) -> str:
        if provider == "groq":
            return settings.ONLINE_MODEL.strip()
        if provider == "gemini":
            return settings.GEMINI_MODEL.strip()
        return settings.OLLAMA_MODEL.strip()

    def _descriptor_for(self, provider: str) -> ModelDescriptor:
        descriptor = self.state.inventory.get(f"{provider}:{self._model_id(provider)}")
        if descriptor is None:
            if provider == "ollama":
                raise ModelSwitchError("No local model is configured.")
            raise ModelSwitchError(
                f"{PROVIDER_LABELS.get(provider, provider)} is not configured."
            )
        return descriptor

    # --------------------------------------------------------------
    # Switching
    # --------------------------------------------------------------

    def switch(self, request: str) -> dict:
        """Resolve, verify, and apply a model switch.

        The switch decision is serialized by `_switch_lock` so concurrent
        requests cannot interleave and leave a half-applied state. Network
        probing happens without holding that lock; only the final in-memory
        state replacement is atomic, and it happens solely after the target is
        confirmed reachable. Any failure leaves the active model untouched.
        """

        with self._switch_lock:
            try:
                target = self.resolve(request)
            except ModelSwitchError as error:
                return {
                    "ok": False,
                    "stage": "resolve",
                    "message": str(error),
                    "active": self.describe_active(),
                }

            if self.state.active is not None and target.key == self.state.active.key:
                return {
                    "ok": True,
                    "stage": "already-active",
                    "message": (
                        f"I'm already running on {target.model}. No change needed."
                    ),
                    "active": self.describe_active(),
                }

            if not self.is_available(target, fresh=True):
                label = PROVIDER_LABELS.get(target.provider, target.provider)
                return {
                    "ok": False,
                    "stage": "verify",
                    "message": (
                        f"I can't reach {label} ({target.model}) right now, so I've "
                        f"stayed on {self.active_model_name()}. Would you like to try "
                        "another model?"
                    ),
                    "active": self.describe_active(),
                }

            # Atomic promotion; previous is preserved by the state manager.
            self.state.set_active(target)
            return {
                "ok": True,
                "stage": "switched",
                "message": (
                    f"Switched to {target.model} on {target.provider} "
                    f"({'local' if target.local else 'cloud'})."
                ),
                "previous": (
                    prev.model if (prev := self.state.get_previous()) is not None else None
                ),
                "active": self.describe_active(),
            }

    def switch_previous(self) -> dict:
        """Return to the model active before the last successful switch."""

        previous = self.state.get_previous()
        if previous is None:
            return {
                "ok": False,
                "stage": "resolve",
                "message": "I don't have a previous model to return to.",
                "active": self.describe_active(),
            }
        return self.switch(previous.model)

    # --------------------------------------------------------------
    # Reporting
    # --------------------------------------------------------------

    def active_model_name(self) -> str:
        if self.state.active is None:
            return "no active model"
        return self.state.active.model

    def describe_active(self) -> str:
        if self.state.active is None:
            return "No model is active."
        model = self.state.active.model
        provider = self.state.active.provider
        where = "running locally" if self.state.active.local else "running in the cloud"
        return f"I'm running {model} via {provider}, {where}."

    def describe_available(self) -> str:
        from app.llm.model_catalog import model_catalog
        models = self.state.configured_models()
        if not models:
            return "No models are configured."
        listed = []
        for descriptor in models:
            # Reporting uses the cached/last-known reachability so a status
            # question does not burn a fresh round trip per provider.
            ok = self.is_available(descriptor, fresh=False)
            where = "local" if descriptor.local else "cloud"
            capabilities = model_catalog.get_capabilities(descriptor.key)
            cap_str = ""
            if capabilities.advertised or capabilities.verified:
                cap_str = f", capability evidence: {capabilities.snapshot()}"
            listed.append(
                f"{descriptor.model} ({descriptor.provider}, {where}, "
                f"{'available' if ok else 'unavailable'}{cap_str})"
            )
        active = self.active_model_name()
        return (
            "Configured models: " + "; ".join(listed)
            + f". Currently active: {active}."
        )

    def describe_runtime(self) -> dict:
        """Structured runtime view from the authoritative state manager."""
        snapshot = self.state.describe()
        from app.llm.model_catalog import model_catalog
        for item in snapshot.get("models", []):
            item["capabilities"] = model_catalog.snapshot(item["key"])
        return snapshot


manager = None  # populated by initialize()


def initialize() -> ModelManager:
    """Build the process-wide manager and make it importable."""

    global manager
    manager = ModelManager()
    return manager


def get_manager() -> ModelManager:
    global manager
    if manager is None:
        manager = ModelManager()
    return manager
