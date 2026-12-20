"""Provider-independent tool contracts and registry."""

from __future__ import annotations

import copy
import inspect
import json
import math
import re
import threading
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional


TOOL_DOMAINS = frozenset({
    "system", "processes", "applications", "filesystem", "terminal",
    "desktop", "browser", "development", "network", "packages",
    "integrations", "media", "writing", "general", "test", "permissions",
    "files", "screen", "mcp", "sandbox",
})
MAX_TOOL_PAYLOAD_BYTES = 1_048_576
MAX_TOOL_TIMEOUT_SECONDS = 300.0
DEFAULT_SCHEMA_LIMIT = 8

# Literal domain keywords used as one relevance signal (never the sole signal).
# Kept as module-level state so it can be reused by discover_relevant().
_DOMAIN_WORDS = {
    "system": ("system", "battery", "cpu", "ram", "volume", "brightness", "process", "shutdown", "restart", "sleep", "lock", "environment", "hardware", "installed apps", "runtime", "resource", "reminder", "alarm", "switch", "model"),
    "processes": ("process", "task manager", "pid"),
    "applications": ("application", "app", "launch", "open", "focus", "camera"),
    "filesystem": ("file", "folder", "pdf", "document", "delete", "move", "search", "drive", "d:", "rename"),
    "browser": ("google", "search", "youtube", "website", "browser", "tab", "scroll", "url", "chrome", "headless", "web", "internet"),
    "media": ("music", "song", "track", "play", "pause", "mute", "unmute", "next", "previous"),
    "writing": ("write", "draft", "paragraph", "compose", "insert", "paste", "type"),
    "desktop": ("screen", "capture", "desktop", "window", "ocr", "visible", "monitor", "scan"),
    "integrations": ("mcp", "server", "integration", "plugin"),
    "permissions": ("confirm", "confirmation", "approve", "approved", "yes", "reject", "cancel"),
}
# Fallback domains when a query matches nothing specific.
_DEFAULT_FALLBACK_DOMAINS = frozenset({"system", "browser", "media", "writing", "filesystem", "desktop"})


def validate_schema(schema: dict, *, root: str = "schema") -> None:
    """Validate the supported, side-effect-free JSON Schema subset."""
    supported = {"object", "array", "string", "integer", "number", "boolean"}
    if not isinstance(schema, dict):
        raise ValueError(f"{root} must be an object")
    try:
        json.dumps(schema, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{root} must be finite JSON data") from exc

    def visit(node, path):
        if not isinstance(node, dict):
            raise ValueError(f"{path} must be an object")
        kind = node.get("type")
        if kind not in supported:
            raise ValueError(f"{path} must declare a supported type")
        enum = node.get("enum")
        if enum is not None and (not isinstance(enum, list) or not enum):
            raise ValueError(f"{path}.enum must be a non-empty array")
        for key in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
            if key in node and (isinstance(node[key], bool) or not isinstance(node[key], (int, float))):
                raise ValueError(f"{path}.{key} must be numeric")
            if key in node and not math.isfinite(node[key]):
                raise ValueError(f"{path}.{key} must be finite")
        for key in ("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"):
            if key in node and (not isinstance(node[key], int) or node[key] < 0):
                raise ValueError(f"{path}.{key} must be a non-negative integer")
        if "minimum" in node and "maximum" in node and node["minimum"] > node["maximum"]:
            raise ValueError(f"{path} has an inverted numeric range")
        if kind == "object":
            props = node.get("properties", {})
            required = node.get("required", [])
            if not isinstance(props, dict) or not isinstance(required, list):
                raise ValueError(f"{path} has invalid object properties/required")
            if any(not isinstance(name, str) for name in required):
                raise ValueError(f"{path}.required names must be strings")
            if any(name not in props for name in required):
                raise ValueError(f"{path}.required contains an unknown property")
            if node.get("additionalProperties", True) is False:
                pass
            elif node.get("additionalProperties", True) is not True:
                raise ValueError(f"{path}.additionalProperties must be boolean")
            for name, child in props.items():
                visit(child, f"{path}.{name}")
        if kind == "array" and "items" in node:
            visit(node["items"], f"{path}.items")
        if "pattern" in node:
            if not isinstance(node["pattern"], str):
                raise ValueError(f"{path}.pattern must be a string")
            try:
                re.compile(node["pattern"])
            except re.error as exc:
                raise ValueError(f"{path}.pattern is invalid") from exc

    visit(schema, root)


def validate_value(schema: dict, value: Any, path: str = "value") -> None:
    kind = schema.get("type")
    # bool is a subclass of int in Python but not an integer JSON Schema value.
    if kind == "object" and not isinstance(value, dict):
        raise ValueError(f"Argument '{path}' expected object, got {type(value).__name__}")
    if kind == "array" and not isinstance(value, list):
        raise ValueError(f"Argument '{path}' expected array, got {type(value).__name__}")
    if kind == "string" and not isinstance(value, str):
        raise ValueError(f"Argument '{path}' expected string, got {type(value).__name__}")
    if kind == "boolean" and not isinstance(value, bool):
        raise ValueError(f"Argument '{path}' expected boolean, got {type(value).__name__}")
    if kind == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"Argument '{path}' expected integer, got {type(value).__name__}")
    if kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
        raise ValueError(f"Argument '{path}' expected finite number, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"Argument '{path}' must be one of {schema['enum']}")
    if kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"Argument '{path}' expected string, got {type(value).__name__}")
        if len(value) < schema.get("minLength", 0):
            raise ValueError(f"Argument '{path}' length < {schema['minLength']}")
        if len(value) > schema.get("maxLength", math.inf):
            raise ValueError(f"Argument '{path}' length > {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise ValueError(f"Argument '{path}' does not match its required pattern")
    if kind in {"integer", "number"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Argument '{path}' expected {kind}, got {type(value).__name__}")
        if kind == "number" and not math.isfinite(value):
            raise ValueError(f"Argument '{path}' expected finite number, got {type(value).__name__}")
        if value < schema.get("minimum", -math.inf):
            raise ValueError(f"Argument '{path}' < {schema['minimum']}")
        if value > schema.get("maximum", math.inf):
            raise ValueError(f"Argument '{path}' > {schema['maximum']}")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError(f"Argument '{path}' expected object, got {type(value).__name__}")
        properties = schema.get("properties", {})
        if any(not isinstance(name, str) for name in value):
            raise ValueError(f"Argument '{path}' has a non-string property name")
        missing = [name for name in schema.get("required", []) if name not in value]
        if missing:
            raise ValueError(f"Missing required argument: {missing[0]}")
        for name, child_value in value.items():
            if name not in properties:
                if schema.get("additionalProperties", True) is False:
                    raise ValueError(f"Unknown argument: {name}")
                continue
            validate_value(properties[name], child_value, f"{path}.{name}")
        if len(value) < schema.get("minProperties", 0):
            raise ValueError(f"Argument '{path}' has too few properties")
        if len(value) > schema.get("maxProperties", math.inf):
            raise ValueError(f"Argument '{path}' has too many properties")
    if kind == "array":
        if not isinstance(value, list):
            raise ValueError(f"Argument '{path}' expected array, got {type(value).__name__}")
        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"Argument '{path}' has too few items")
        if len(value) > schema.get("maxItems", math.inf):
            raise ValueError(f"Argument '{path}' has too many items")
        if "items" in schema:
            for item in value:
                validate_value(schema["items"], item, f"{path}[]")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]
    domain: str = "general"
    risk: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    output_schema: Optional[Dict[str, Any]] = field(
        default_factory=lambda: {"type": "object"}
    )
    permissions: tuple[str, ...] = ()
    version: str = "1.0.0"
    available: bool = True
    unavailable_reason: str = ""
    timeout_seconds: Optional[float] = None
    max_input_bytes: int = 65536
    max_output_bytes: int = 65536

    def validate_arguments(self, arguments: Dict[str, Any]) -> None:
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be an object")
        validate_value(self.parameters, arguments, "arguments")

    def validate_output(self, output: Any) -> None:
        if self.output_schema is not None:
            validate_value(self.output_schema, output, "output")

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }

    def descriptor(self) -> dict:
        return {
            "name": self.name, "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
            "output_schema": copy.deepcopy(self.output_schema),
            "permissions": list(self.permissions), "risk": self.risk,
            "version": self.version, "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "domain": self.domain,
            "timeout_seconds": self.timeout_seconds,
            "max_input_bytes": self.max_input_bytes,
            "max_output_bytes": self.max_output_bytes,
        }


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}
        self._lock = threading.RLock()

    def _validate_spec(self, spec: ToolSpec) -> None:
        if not isinstance(spec, ToolSpec) or not isinstance(spec.name, str) or not spec.name.strip():
            raise ValueError("A named ToolSpec is required")
        if len(spec.name) > 128 or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", spec.name):
            raise ValueError("Tool name is not a valid bounded identifier")
        if spec.risk not in {"read_only", "normal", "confirm", "blocked"}:
            raise ValueError("Tool risk must be explicitly classified")
        if not callable(spec.handler):
            raise ValueError("A callable execution handler is required")
        if not isinstance(spec.description, str) or not spec.description.strip():
            raise ValueError("A tool description is required")
        if not isinstance(spec.version, str) or not spec.version.strip() or len(spec.version) > 64:
            raise ValueError("Tool version is required")
        if spec.domain not in TOOL_DOMAINS:
            raise ValueError(f"Unknown capability domain: {spec.domain}")
        if not isinstance(spec.available, bool):
            raise ValueError("Tool availability must be boolean")
        if not isinstance(spec.permissions, (tuple, list)) or len(spec.permissions) > 32 or any(
            not isinstance(value, str) or not value.strip() or len(value) > 128 for value in spec.permissions
        ):
            raise ValueError("Tool permissions must be named host-defined scopes")
        if len(spec.description) > 4096:
            raise ValueError("Tool description exceeds its size limit")
        if not isinstance(spec.keywords, (tuple, list)) or len(spec.keywords) > 32 or any(
            not isinstance(value, str) or len(value) > 128 for value in spec.keywords
        ):
            raise ValueError("Tool keywords must be strings")
        validate_schema(spec.parameters, root="parameters")
        if spec.parameters.get("type") != "object":
            raise ValueError("Tool parameters must use an object schema")
        if spec.output_schema is None:
            raise ValueError("Tool output schema is required")
        validate_schema(spec.output_schema, root="output_schema")
        if spec.timeout_seconds is not None:
            if isinstance(spec.timeout_seconds, bool) or not isinstance(spec.timeout_seconds, (int, float)) or not math.isfinite(spec.timeout_seconds) or not 0 < spec.timeout_seconds <= MAX_TOOL_TIMEOUT_SECONDS:
                raise ValueError(f"Configured tool timeout must be finite, positive, and at most {MAX_TOOL_TIMEOUT_SECONDS:g} seconds")
            parameters = inspect.signature(spec.handler).parameters
            if not ({"cancellation_event", "cancel_event"} & set(parameters)):
                raise ValueError("Timed tools must accept a cooperative cancellation event")
        for key in ("max_input_bytes", "max_output_bytes"):
            value = getattr(spec, key)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= MAX_TOOL_PAYLOAD_BYTES:
                raise ValueError(f"Tool {key} must be between 1 and {MAX_TOOL_PAYLOAD_BYTES} bytes")

    def register(self, spec: ToolSpec) -> None:
        self._validate_spec(spec)
        with self._lock:
            if spec.name in self._tools:
                raise ValueError(f"Tool is already registered: {spec.name}")
            self._tools[spec.name] = spec

    def add(self, spec: ToolSpec) -> None:
        self.register(spec)

    def unregister(self, name: str) -> bool:
        with self._lock:
            return self._tools.pop(name, None) is not None

    def set_available(self, name: str, available: bool, reason: str = "") -> bool:
        if not isinstance(available, bool):
            raise ValueError("Tool availability must be boolean")
        with self._lock:
            spec = self._tools.get(name)
            if spec is None:
                return False
            self._tools[name] = replace(
                spec, available=available,
                unavailable_reason="" if available else str(reason)[:300],
            )
            return True

    def get(self, name: str) -> Optional[ToolSpec]:
        with self._lock:
            return self._tools.get(name)

    def names(self) -> List[str]:
        with self._lock:
            return sorted(self._tools)

    def all(self) -> Iterable[ToolSpec]:
        with self._lock:
            return tuple(self._tools.values())

    def descriptors(self) -> list[dict]:
        with self._lock:
            return [spec.descriptor() for spec in self._tools.values()]

    def _relevance_score(self, spec: "ToolSpec", query: str, domains: set[str]) -> float:
        """Score a spec's relevance to a query (0.0 = none, higher = more relevant).

        Keyword overlap is the dominant signal so tools whose keywords match
        the query consistently outrank tools that merely share a domain.
        Domain matching is a secondary signal, weighted by how many domain
        keywords the query contains. No LLM call is involved.
        """
        score = 0.0
        query_lower = query.lower()

        # Keyword overlap against the query (dominant signal).
        score += sum(5.0 for word in spec.keywords if word.lower() in query_lower)

        # Domain match via keyword filtering (secondary signal).
        domain_match_count = sum(
            1 for domain in domains
            for word in _DOMAIN_WORDS.get(domain, ())
            if word in query_lower
        )
        if spec.domain in domains:
            score += 1.0 * max(1, domain_match_count)
        # Domain alias bridging (e.g. "files" ↔ "filesystem").
        if spec.domain == "files" and "filesystem" in domains:
            score += 0.75 * max(1, domain_match_count)
        if spec.domain == "screen" and "desktop" in domains:
            score += 0.75 * max(1, domain_match_count)

        return score

    def schemas(self, query: str = "", *, limit: Optional[int] = None,
                include: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        """Return relevant tool schemas for a query.

        Replaces the old literal-keyword cap with relevance scoring so that
        relevant tools are exposed without indiscriminately exposing every
        tool. Blocked tools are never exposed.

        Args:
            query: Free-text user request; domain keywords match one relevance
                signal among several (never the sole signal).
            limit: Maximum number of schemas returned (default: 8). None = no cap.
            include: Optional tool names to force-include (controlled discovery
                for a capability the model needs that wasn't initially matched).
        """
        query = (query or "").lower()
        limit = DEFAULT_SCHEMA_LIMIT if limit is None else max(0, int(limit))

        domain_words = _DOMAIN_WORDS
        domains = {
            domain for domain, words in domain_words.items()
            if any(word in query for word in words)
        }

        include_set = set(include or ())
        with self._lock:
            specs = [spec for spec in self._tools.values()
                     if spec.available and spec.risk != "blocked"]

            # Force-include requested tools (controlled discovery).
            forced = {spec.name: spec for spec in specs if spec.name in include_set}
            remaining = [spec for spec in specs if spec.name not in include_set]

            if not query and not include_set:
                schemas = [spec.schema() for spec in specs]
                return schemas if limit is None else schemas[:limit]

            scored = [(spec, self._relevance_score(spec, query, domains))
                      for spec in remaining]
            scored.sort(key=lambda item: item[1], reverse=True)
            selected = [spec for spec, score in scored if score > 0]

            if len(domains) > 1 and selected and limit > 0:
                score_by_name = {spec.name: score for spec, score in scored}
                buckets: Dict[str, List[ToolSpec]] = {domain: [] for domain in domains}
                others: List[ToolSpec] = []
                for spec in selected:
                    bucket_domain = spec.domain
                    if bucket_domain == "files" and "filesystem" in buckets:
                        bucket_domain = "filesystem"
                    elif bucket_domain == "screen" and "desktop" in buckets:
                        bucket_domain = "desktop"
                    if bucket_domain in buckets:
                        buckets[bucket_domain].append(spec)
                    else:
                        others.append(spec)

                non_empty_domains = [
                    d for d, items in buckets.items() if items
                ]
                non_empty_domains.sort(
                    key=lambda d: (score_by_name.get(buckets[d][0].name, 0.0), d),
                    reverse=True,
                )
                top_score = scored[0][1] if scored else 0.0
                target_count = max(0, limit - len(forced))

                if len(non_empty_domains) > 1:
                    diversified: List[ToolSpec] = []
                    picked_names: set[str] = set()
                    if limit < DEFAULT_SCHEMA_LIMIT and top_score >= 5.0:
                        seed_domains = [
                            d for d in non_empty_domains
                            if score_by_name.get(buckets[d][0].name, 0.0) >= 5.0
                        ]
                        for domain in seed_domains:
                            if len(diversified) >= target_count:
                                break
                            spec = buckets[domain][0]
                            diversified.append(spec)
                            picked_names.add(spec.name)
                    else:
                        positions = {d: 0 for d in non_empty_domains}
                        while len(diversified) < target_count:
                            progressed = False
                            for domain in non_empty_domains:
                                pos = positions[domain]
                                items = buckets[domain]
                                if pos < len(items):
                                    spec = items[pos]
                                    positions[domain] = pos + 1
                                    if spec.name not in picked_names:
                                        diversified.append(spec)
                                        picked_names.add(spec.name)
                                    progressed = True
                                    if len(diversified) >= target_count:
                                        break
                            if not progressed:
                                break
                    for spec in selected:
                        if spec.name not in picked_names:
                            diversified.append(spec)
                            picked_names.add(spec.name)
                    selected = diversified

            # If nothing scored above zero but there is a query, fall back to
            # broad default domains (preserves prior behavior for vague input).
            if not selected and query:
                fallback = set(_DEFAULT_FALLBACK_DOMAINS)
                selected = [spec for spec in remaining
                            if spec.domain in fallback or
                            any(keyword.lower() in query for keyword in spec.keywords)]
                selected.sort(key=lambda spec: self._relevance_score(spec, query, fallback),
                              reverse=True)

            ordered = [forced[name] for name in (include or ()) if name in forced] + selected
            schemas = [spec.schema() for spec in ordered]
            return schemas if limit is None else schemas[:limit]

    def discover_relevant(self, query: str, *,
                          limit: Optional[int] = None,
                          include: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        """Controlled discovery: relevant schemas for a query.

        Thin wrapper around ``schemas()`` for callers that want to express
        intent explicitly (e.g. the LLM needs a capability not initially
        exposed). No separate LLM classification step is involved.
        """
        return self.schemas(query, limit=limit, include=include)
