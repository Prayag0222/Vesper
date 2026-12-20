"""Small synchronous connector contract; side effects remain ToolSpecs."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

from app.tools.base import ToolSpec


class IntegrationConnector:
    """Base contract for an explicitly host-approved integration."""

    integration_id: str
    version: str = "1.0.0"

    def connect(self) -> bool:
        return True

    def health_check(self) -> bool:
        return True

    def disconnect(self) -> None:
        pass

    def tool_specs(self) -> Iterable[ToolSpec]:
        return ()

    def metadata(self) -> Dict[str, Any]:
        return {
            "integration_id": getattr(self, "integration_id", ""),
            "version": getattr(self, "version", "1.0.0"),
        }

    @staticmethod
    def make_tool_spec(
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable[..., Any],
        *,
        risk: str = "confirm",
        permissions: tuple[str, ...] = (),
        keywords: Optional[List[str]] = None,
        timeout_seconds: Optional[float] = None,
    ) -> ToolSpec:
        return ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            domain="integrations",
            risk=risk,
            permissions=permissions,
            keywords=list(keywords or ()),
            timeout_seconds=timeout_seconds,
        )
