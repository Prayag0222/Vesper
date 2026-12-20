from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional

@dataclass(frozen=True)
class ToolCall:
    call_id: str
    tool_name: str
    arguments: Dict[str, Any]
    provider: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = field(default_factory=tuple)

    def with_dependency(self, *dependency_ids: str) -> "ToolCall":
        """Return a copy with additional dependency call IDs."""
        return replace(self, depends_on=tuple(dict.fromkeys(dependency_ids)))

@dataclass(frozen=True)
class ToolResult:
    call_id: str
    tool_name: str
    success: bool
    output: Any
    error: Optional[str] = None
    execution_duration: float = 0.0
    status: str = "succeeded"
    error_code: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
