"""
Runtime capability awareness for VESPER.

Purpose:
    Tracks which provider and model are *actually* active so that VESPER can
    answer questions about its own brain from verified runtime state rather
    than from LLM assumptions. Also holds the configured model inventory and
    the previous-model slot used by explicit "return to previous" switches.

This module contains no networking. Availability probes live in
`app.llm.model_manager` so that state and verification stay separate.
"""

import threading
import time
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ModelDescriptor:
    """A single configured model."""

    provider: str          # "ollama" | "groq" | "gemini"
    model: str             # provider-native model id
    display_name: str      # human-friendly alias used in conversation
    local: bool            # True for Ollama, False for cloud providers
    configured: bool = True
    installed: bool = False
    authenticated: bool = False
    reachable: bool = False
    inference_verified: bool = False
    runtime: str = "unknown"
    context_capacity: int | None = None
    modalities: tuple[str, ...] = ()
    hardware_requirements: dict = field(default_factory=dict)
    # Where the descriptor's metadata was last learned from. Empty means the
    # entry was only configured from settings and has not been refreshed from a
    # live provider API. Values like "ollama:api_tags", "groq:models",
    # "gemini:models", "configured:default".
    metadata_source: str = ""
    # Whether the model supports streaming. Never inferred; only set when a live
    # provider API reports it. Unknown stays False.
    supports_streaming: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class ProviderHealth:
    """Local, in-memory health record for one provider.

    Recorded from real probe and inference outcomes only. No secrets, no
    persistence: this is operational telemetry for the current process.
    """

    provider: str
    reachable: bool = False
    last_probe_at: float | None = None
    last_probe_ok_at: float | None = None
    last_probe_error: str | None = None
    last_inference_ok_at: float | None = None
    last_inference_error: str | None = None
    consecutive_failures: int = 0

    def snapshot(self) -> dict:
        return {
            "provider": self.provider,
            "reachable": self.reachable,
            "last_probe_at": self.last_probe_at,
            "last_probe_ok_at": self.last_probe_ok_at,
            "last_probe_error": self.last_probe_error,
            "last_inference_ok_at": self.last_inference_ok_at,
            "last_inference_error": self.last_inference_error,
            "consecutive_failures": self.consecutive_failures,
        }


@dataclass
class SystemStatus:
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    process_status: str = "unknown"

    def snapshot(self) -> dict:
        return {
            "cpu_percent": self.cpu_percent,
            "memory_percent": self.memory_percent,
            "process_status": self.process_status,
        }


@dataclass
class RuntimeStateManager:
    """Authoritative record of VESPER's current inference configuration.

    Exactly one instance is intended to exist per process (see `runtime_state`
    below). All reads and writes are guarded by a single reentrant lock so
    that concurrent producers cannot observe or leave partially updated state.
    """

    active: ModelDescriptor | None = None
    previous: ModelDescriptor | None = None
    inventory: dict[str, ModelDescriptor] = field(default_factory=dict)
    discovered_at: float | None = None
    provider_health: dict[str, ProviderHealth] = field(default_factory=dict)
    system_resource_status: dict[str, float] = field(default_factory=dict)
    extension_status: dict[str, dict] = field(default_factory=dict)
    last_switch_at: float | None = None
    _lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )

    # --------------------------------------------------------------
    # Inventory
    # --------------------------------------------------------------

    def register(self, descriptor: ModelDescriptor) -> None:
        with self._lock:
            self.inventory[descriptor.key] = descriptor

    def replace(self, descriptor: ModelDescriptor) -> None:
        """Replace an inventory entry keeping its key stable."""
        self.register(descriptor)

    def get(self, key: str) -> ModelDescriptor | None:
        with self._lock:
            return self.inventory.get(key)

    # --------------------------------------------------------------
    # Active-model lifecycle
    # --------------------------------------------------------------

    def set_active(self, descriptor: ModelDescriptor) -> None:
        """Promote *descriptor* to active, remembering the previous one."""
        with self._lock:
            if self.active is not None and self.active.key != descriptor.key:
                self.previous = self.active
            self.active = descriptor
            self.last_switch_at = time.time()

    def get_previous(self) -> ModelDescriptor | None:
        with self._lock:
            return self.previous

    def active_provider(self) -> str:
        with self._lock:
            return self.active.provider if self.active else "unknown"

    def active_model(self) -> str:
        with self._lock:
            return self.active.model if self.active else "unknown"

    def active_key(self) -> str | None:
        with self._lock:
            return self.active.key if self.active else None

    def is_local(self) -> bool:
        with self._lock:
            return bool(self.active and self.active.local)

    def configured_models(self) -> list[ModelDescriptor]:
        with self._lock:
            return [m for m in self.inventory.values() if m.configured]

    def all_models(self) -> list[ModelDescriptor]:
        with self._lock:
            return list(self.inventory.values())

    def remove_discovered(self, provider: str, keep_keys: set[str]) -> None:
        """Remove stale provider-discovered rows while retaining configured entries."""
        with self._lock:
            for key, descriptor in list(self.inventory.items()):
                if descriptor.provider == provider and not descriptor.configured and key not in keep_keys:
                    self.inventory.pop(key, None)

    # --------------------------------------------------------------
    # Provider health
    # --------------------------------------------------------------

    def health_for(self, provider: str) -> ProviderHealth:
        with self._lock:
            entry = self.provider_health.get(provider)
            if entry is None:
                entry = ProviderHealth(provider=provider)
                self.provider_health[provider] = entry
            return entry

    def provider_snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                provider: entry.snapshot()
                for provider, entry in self.provider_health.items()
            }

    def note_probe_result(
        self,
        provider: str,
        key: str,
        *,
        reachable: bool,
        installed: bool | None = None,
        authenticated: bool | None = None,
        error: str | None = None,
    ) -> None:
        """Record the outcome of one availability probe.

        Called after the network request has completed, so the lock is only
        held for the in-memory update, never during I/O.
        """

        now = time.time()
        with self._lock:
            health = self.health_for(provider)
            health.reachable = reachable
            health.last_probe_at = now
            health.last_probe_error = error
            if reachable:
                health.last_probe_ok_at = now

            descriptor = self.inventory.get(key)
            if descriptor is not None:
                changes: dict[str, bool] = {"reachable": reachable}
                if installed is not None:
                    changes["installed"] = installed
                if authenticated is not None:
                    changes["authenticated"] = authenticated
                updated = replace(descriptor, **changes)
                self.inventory[key] = updated
                # The active and previous slots must always reference the same
                # object as the inventory, or a later probe would leave them
                # reporting stale flags.
                if self.active is not None and self.active.key == key:
                    self.active = updated
                if self.previous is not None and self.previous.key == key:
                    self.previous = updated

    def note_inference_result(
        self,
        provider: str,
        key: str,
        *,
        ok: bool,
        error: str | None = None,
    ) -> None:
        """Record a real inference outcome for *key*.

        Successful inference is the only thing that marks a model as
        inference-verified; configuration and reachability alone never do.
        """

        now = time.time()
        with self._lock:
            health = self.health_for(provider)
            if ok:
                health.last_inference_ok_at = now
                health.last_inference_error = None
                health.consecutive_failures = 0
                health.reachable = True
            else:
                health.last_inference_error = error
                health.consecutive_failures += 1

            descriptor = self.inventory.get(key)
            if descriptor is not None:
                updated = replace(
                    descriptor,
                    inference_verified=descriptor.inference_verified or ok,
                    reachable=True if ok else descriptor.reachable,
                )
                self.inventory[key] = updated
                # Keep active/previous aliased to the live inventory entry so a
                # later inference result cannot leave them reporting stale flags.
                if self.active is not None and self.active.key == key:
                    self.active = updated
                if self.previous is not None and self.previous.key == key:
                    self.previous = updated

    # --------------------------------------------------------------
    # System Status
    # --------------------------------------------------------------

    def update_resource_status(self, cpu_percent: float, memory_percent: float) -> None:
        with self._lock:
            self.system_resource_status = {
                "cpu_percent": cpu_percent,
                "memory_percent": memory_percent,
            }

    def update_extension_status(self, extension_id: str, status: dict) -> None:
        with self._lock:
            self.extension_status[extension_id] = status

    # --------------------------------------------------------------
    # Reporting
    # --------------------------------------------------------------

    def describe(self) -> dict:
        """Structured, prompt-friendly view of the current runtime state.

        This is the single interface the assistant and status reporting use,
        so that "which model am I running" is answered from one place.
        """

        with self._lock:
            active = self.active
            previous = self.previous
            inventory = list(self.inventory.values())
            discovered_at = self.discovered_at

        def classification(descriptor: ModelDescriptor | None) -> dict | None:
            if descriptor is None:
                return None
            return {
                "provider": descriptor.provider,
                "model": descriptor.model,
                "display_name": descriptor.display_name,
                "local": descriptor.local,
                "configured": descriptor.configured,
                "installed": descriptor.installed,
                "authenticated": descriptor.authenticated,
                "reachable": descriptor.reachable,
                "inference_verified": descriptor.inference_verified,
                "runtime": descriptor.runtime,
                "context_capacity": descriptor.context_capacity,
                "modalities": list(descriptor.modalities),
                "hardware_requirements": dict(descriptor.hardware_requirements),
                "key": descriptor.key,
            }

        return {
            "active": classification(active),
            "previous": classification(previous),
            "configured_models": [
                classification(m) for m in self.configured_models()
            ],
            "provider_health": self.provider_snapshot(),
            "inventory_refreshed_at": discovered_at,
            "models": [classification(m) for m in inventory],
            "system_resources": self.system_resource_status,
            "extensions": self.extension_status,
            "is_local": self.is_local(),
            "last_switch_at": self.last_switch_at,
        }

    def runtime_context(self) -> str:
        """Text block injected into the system prompt.

        Kept compact and factual so the model can quote it directly.
        """
        if self.active is None:
            active_line = "Active model: not yet initialized"
        else:
            active_line = (
                f"Active model: {self.active.model} "
                f"(provider: {self.active.provider}, "
                f"local: {'yes' if self.active.local else 'no'})"
            )
        inventory = ", ".join(
            f"{m.display_name}" for m in self.configured_models()
        ) or "none configured"
        return (
            f"{active_line}\n"
            f"Configured models: {inventory}\n"
            "Answer questions about your current model/provider from this "
            "block only. Never guess."
        )


# Singleton instance for the whole application
runtime_state = RuntimeStateManager()
