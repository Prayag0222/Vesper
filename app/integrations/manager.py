"""Host-managed integration registration and health lifecycle.

Integration operations become normal registry entries and can only execute
through the shared ToolOrchestrator.
"""

from __future__ import annotations

import inspect
import re
import threading
from dataclasses import replace
from typing import Any, Dict, List, Optional

from app.integrations.connector import IntegrationConnector
from app.tools.base import ToolSpec


class IntegrationManager:
    def __init__(self, tool_registry, tool_orchestrator, *, approval_validator=None):
        if tool_registry is not tool_orchestrator.registry:
            raise ValueError("Integration manager and orchestrator must share the tool registry")
        self.registry = tool_registry
        self.orchestrator = tool_orchestrator
        self.approval_validator = approval_validator
        self._connectors = {}
        self._spec_names = {}
        self._lock = threading.RLock()

    def register(self, connector: IntegrationConnector) -> dict:
        if not isinstance(connector, IntegrationConnector):
            return {"ok": False, "error": "Invalid connector contract"}
        integration_id = getattr(connector, "integration_id", "")
        if not isinstance(integration_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", integration_id):
            return {"ok": False, "error": "Invalid integration identifier"}
        if not callable(self.approval_validator):
            return {"ok": False, "status": "denied", "error": "Host approval is required"}
        with self._lock:
            if integration_id in self._connectors:
                return {"ok": False, "error": "Integration is already registered"}
        try:
            if self.approval_validator(integration_id, connector.version) is not True:
                return {"ok": False, "status": "denied", "error": "Host approval is required"}
        except Exception:
            return {"ok": False, "status": "denied", "error": "Host approval check failed"}

        registered = []
        try:
            if connector.connect() is not True:
                connector.disconnect()
                return {"ok": False, "status": "unavailable", "error": "Connector could not connect"}
            specs = list(connector.tool_specs())
            if not specs or len(specs) > 64:
                raise ValueError("Connector must expose 1 to 64 declared operations")
            for spec in specs:
                if not isinstance(spec, ToolSpec):
                    raise ValueError("Connector returned an invalid tool contract")
                public_name = f"integration.{integration_id}.{spec.name}"
                if len(public_name) > 128 or self.registry.get(public_name) is not None:
                    raise ValueError("Integration operation name is invalid or already registered")
                original_handler = spec.handler
                handler_params = inspect.signature(original_handler).parameters
                accepts_kwargs = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD
                    for param in handler_params.values()
                )
                if spec.timeout_seconds is not None:
                    def invoke(_handler=original_handler, _params=handler_params,
                               _has_kw=accepts_kwargs, cancellation_event=None, **arguments):
                        if cancellation_event is not None and cancellation_event.is_set():
                            return {"ok": False, "status": "cancelled", "error": "Integration operation cancelled"}
                        if "cancellation_event" in _params or _has_kw:
                            return _handler(cancellation_event=cancellation_event, **arguments)
                        if "cancel_event" in _params:
                            return _handler(cancel_event=cancellation_event, **arguments)
                        return _handler(**arguments)
                else:
                    def invoke(_handler=original_handler, **arguments):
                        return _handler(**arguments)

                bound = replace(
                    spec, name=public_name,
                    description=f"[{integration_id}] {spec.description}",
                    domain="integrations",
                    keywords=list(dict.fromkeys([*spec.keywords, integration_id, spec.name])),
                    permissions=tuple(dict.fromkeys(
                        (*spec.permissions, f"integration.{integration_id}.{spec.name}")
                    )),
                    handler=invoke,
                )
                self.registry.register(bound)
                registered.append(public_name)
            with self._lock:
                self._connectors[integration_id] = connector
                self._spec_names[integration_id] = registered
            return {"ok": True, "integration_id": integration_id,
                    "operations": list(registered), "available": True}
        except Exception as exc:
            for name in registered:
                self.registry.unregister(name)
            try:
                connector.disconnect()
            except Exception:
                pass
            return {"ok": False, "status": "denied", "error": f"Connector registration failed ({type(exc).__name__})"}

    def register_connector_tools(self, connector: IntegrationConnector) -> dict:
        """Bind an IntegrationConnector's ToolSpecs into ToolRegistry for ToolOrchestrator."""
        return self.register(connector)

    def execute(
        self,
        integration_id: str,
        operation: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        origin: str = "local_interactive",
    ) -> dict:
        """Invoke a registered integration operation strictly through ToolOrchestrator."""
        public_name = f"integration.{integration_id}.{operation}"
        return self.orchestrator.execute(public_name, arguments or {}, origin=origin)

    def get_operations(self, integration_id: str) -> List[str]:
        with self._lock:
            return list(self._spec_names.get(str(integration_id), ()))

    def list_integrations(self) -> dict:
        with self._lock:
            items = [
                {
                    "integration_id": integration_id,
                    "version": getattr(connector, "version", "1.0.0"),
                    "operations": list(self._spec_names.get(integration_id, ())),
                }
                for integration_id, connector in sorted(self._connectors.items())
            ]
        return {"ok": True, "integrations": items, "count": len(items)}

    def health(self, integration_id: str) -> dict:
        with self._lock:
            connector = self._connectors.get(str(integration_id))
            names = list(self._spec_names.get(str(integration_id), ()))
        if connector is None:
            return {"ok": False, "available": False, "error": "Integration is not registered"}
        try:
            available = connector.health_check() is True
        except Exception:
            available = False
        for name in names:
            self.registry.set_available(name, available,
                                        reason="Integration health check failed" if not available else "")
        return {"ok": True, "integration_id": str(integration_id), "available": available}

    def health_snapshot(self) -> dict:
        with self._lock:
            integration_ids = sorted(self._connectors)
        return {"integrations": [self.health(item) for item in integration_ids]}

    def unregister(self, integration_id: str) -> bool:
        integration_id = str(integration_id)
        with self._lock:
            connector = self._connectors.pop(integration_id, None)
            names = self._spec_names.pop(integration_id, [])
        if connector is None:
            return False
        for name in names:
            self.registry.unregister(name)
        try:
            connector.disconnect()
        except Exception:
            pass
        return True

    def close(self):
        with self._lock:
            integration_ids = list(self._connectors)
        for integration_id in integration_ids:
            self.unregister(integration_id)


def register_connector_tools(
    registry,
    orchestrator,
    connector: IntegrationConnector,
    *,
    approval_validator=None,
) -> dict:
    """Convenience helper to bind an IntegrationConnector via IntegrationManager."""
    manager = IntegrationManager(registry, orchestrator, approval_validator=approval_validator)
    result = manager.register(connector)
    if result.get("ok"):
        result["manager"] = manager
    return result
