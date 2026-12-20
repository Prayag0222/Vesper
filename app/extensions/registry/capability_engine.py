from typing import Dict, Any, List
from app.tools.permissions import PermissionManager

class CapabilityDiscoveryEngine:
    def __init__(self, tool_registry: Any, extension_manager: Any, permission_manager=None):
        self.tool_registry = tool_registry
        self.extension_manager = extension_manager
        self.permission_manager = permission_manager or PermissionManager()

    def get_all_capabilities(self) -> List[str]:
        """Return executable tools, not unbound extension manifest claims."""
        capabilities: List[str] = []
        if hasattr(self.tool_registry, "all"):
            capabilities = [
                f"tool:{spec.name}" for spec in self.tool_registry.all()
                if spec.available and spec.risk != "blocked"
                and self.permission_manager.is_authorized(spec)
            ]
        # Also surface capabilities declared by enabled extensions so that a
        # registered capability is recognized as present.
        extension_caps = getattr(self.extension_manager, "get_capability_list", None)
        if callable(extension_caps):
            for cap in extension_caps():
                capabilities.append(str(cap))
        schemas = self.tool_registry.schemas("")
        if isinstance(schemas, dict):
            names = list(schemas)
        else:
            names = [item.get("function", {}).get("name") for item in schemas]
        capabilities.extend(f"tool:{name}" for name in names if name)
        return capabilities

    def check_capability_exists(self, capability: str) -> bool:
        """Checks if a capability is available."""
        return capability in self.get_all_capabilities()

    def identify_missing_capability(self, required_capability: str) -> bool:
        """Checks if a capability is missing."""
        return not self.check_capability_exists(required_capability)
