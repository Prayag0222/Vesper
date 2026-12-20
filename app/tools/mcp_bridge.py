"""Host-approved MCP client (stdio & Streamable HTTP) and ToolRegistry bridge."""

from __future__ import annotations

import atexit
import copy
import json
import logging
import math
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from app.tools.base import ToolSpec, validate_schema

logger = logging.getLogger(__name__)

_SUPPORTED_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean"})
_NUMERIC_KEYS = (
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
)
_INT_BOUND_KEYS = frozenset(
    {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}
)
_STRIP_SCHEMA_KEYS = frozenset({
    "$schema",
    "$id",
    "$defs",
    "definitions",
    "title",
    "default",
    "examples",
    "$comment",
    "$ref",
    "anyOf",
    "oneOf",
    "allOf",
})
_SERVER_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_DEFAULT_MCP_TIMEOUT_SECONDS = 30.0
_HANDSHAKE_TIMEOUT_SECONDS = 15.0


def _resolve_json_ref(ref: str, defs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(ref, str):
        return None
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            key = ref[len(prefix):]
            target = defs.get(key)
            if isinstance(target, dict):
                return copy.deepcopy(target)
    return None


def _pick_supported_type(raw_type: Any, node: Dict[str, Any]) -> str:
    if isinstance(raw_type, list):
        for candidate in raw_type:
            if isinstance(candidate, str) and candidate in _SUPPORTED_TYPES:
                return candidate
        return "string"
    if isinstance(raw_type, str) and raw_type in _SUPPORTED_TYPES:
        return raw_type
    if "properties" in node:
        return "object"
    if "items" in node:
        return "array"
    return "string"


def normalize_input_schema(schema: Any) -> Dict[str, Any]:
    """Normalize arbitrary MCP JSON Schema into Edith's validate_schema() subset."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": [], "additionalProperties": True}

    defs: Dict[str, Any] = {}
    for defs_key in ("$defs", "definitions"):
        raw_defs = schema.get(defs_key)
        if isinstance(raw_defs, dict):
            defs.update(raw_defs)

    def _normalize_node(node: Any, seen_refs: frozenset[str]) -> Dict[str, Any]:
        if not isinstance(node, dict):
            return {"type": "string"}

        working = copy.deepcopy(node)

        # Resolve local $ref before stripping $defs.
        ref = working.get("$ref")
        if isinstance(ref, str) and ref not in seen_refs:
            resolved = _resolve_json_ref(ref, defs)
            if resolved is not None:
                sibling_desc = working.get("description")
                working = resolved
                if sibling_desc and "description" not in working:
                    working["description"] = sibling_desc
                seen_refs = seen_refs | {ref}

        # Merge allOf subschemas when present.
        if isinstance(working.get("allOf"), list) and working["allOf"]:
            merged_props: Dict[str, Any] = {}
            merged_req: List[str] = []
            merged_type = working.get("type")
            for sub in working["allOf"]:
                if not isinstance(sub, dict):
                    continue
                norm_sub = _normalize_node(sub, seen_refs)
                if merged_type is None and norm_sub.get("type"):
                    merged_type = norm_sub.get("type")
                if isinstance(norm_sub.get("properties"), dict):
                    merged_props.update(norm_sub["properties"])
                if isinstance(norm_sub.get("required"), list):
                    merged_req.extend(norm_sub["required"])
            if merged_props:
                existing_props = working.get("properties")
                if isinstance(existing_props, dict):
                    merged_props.update(existing_props)
                working["properties"] = merged_props
                working.setdefault("type", "object")
            if merged_req:
                existing_req = working.get("required")
                combined_req = list(existing_req) if isinstance(existing_req, list) else []
                combined_req.extend(merged_req)
                working["required"] = combined_req
            if merged_type and "type" not in working:
                working["type"] = merged_type

        # Flatten anyOf / oneOf, stripping {"type": "null"} branches.
        for union_key in ("anyOf", "oneOf"):
            variants = working.get(union_key)
            if isinstance(variants, list) and variants:
                non_null = [
                    v for v in variants
                    if isinstance(v, dict) and v.get("type") != "null"
                ]
                chosen = copy.deepcopy(non_null[0]) if non_null else {"type": "string"}
                if "description" in working and "description" not in chosen:
                    chosen["description"] = working["description"]
                if "enum" in working and "enum" not in chosen:
                    chosen["enum"] = working["enum"]
                working = chosen
                return _normalize_node(working, seen_refs)

        cleaned: Dict[str, Any] = {}
        for key, value in working.items():
            if key in _STRIP_SCHEMA_KEYS:
                continue
            cleaned[key] = value

        kind = _pick_supported_type(cleaned.get("type"), cleaned)
        cleaned["type"] = kind

        if "enum" in cleaned:
            enum_val = cleaned["enum"]
            if not isinstance(enum_val, list) or not enum_val:
                cleaned.pop("enum", None)

        for key in _NUMERIC_KEYS:
            if key not in cleaned:
                continue
            val = cleaned[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                cleaned.pop(key, None)
                continue
            if key in _INT_BOUND_KEYS:
                if not isinstance(val, int) or val < 0:
                    cleaned.pop(key, None)

        if "minimum" in cleaned and "maximum" in cleaned:
            if cleaned["minimum"] > cleaned["maximum"]:
                cleaned.pop("minimum", None)
                cleaned.pop("maximum", None)

        if "pattern" in cleaned:
            pat = cleaned["pattern"]
            if not isinstance(pat, str):
                cleaned.pop("pattern", None)
            else:
                try:
                    re.compile(pat)
                except re.error:
                    cleaned.pop("pattern", None)

        if kind == "object":
            raw_props = cleaned.get("properties")
            props: Dict[str, Any] = {}
            if isinstance(raw_props, dict):
                for prop_name, prop_schema in raw_props.items():
                    if isinstance(prop_name, str) and prop_name:
                        props[prop_name] = _normalize_node(prop_schema, seen_refs)
            cleaned["properties"] = props

            raw_req = cleaned.get("required")
            req: List[str] = []
            if isinstance(raw_req, list):
                seen_req: set[str] = set()
                for item in raw_req:
                    if isinstance(item, str) and item in props and item not in seen_req:
                        req.append(item)
                        seen_req.add(item)
            cleaned["required"] = req

            ap = cleaned.get("additionalProperties", True)
            if not isinstance(ap, bool):
                cleaned["additionalProperties"] = True
        elif kind == "array":
            if "items" in cleaned:
                raw_items = cleaned["items"]
                if isinstance(raw_items, list):
                    raw_items = raw_items[0] if raw_items else {}
                cleaned["items"] = _normalize_node(raw_items, seen_refs)

        return cleaned

    normalized = _normalize_node(schema, frozenset())
    if normalized.get("type") != "object":
        normalized = {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": True,
        }
    else:
        normalized.setdefault("properties", {})
        normalized.setdefault("required", [])
        if not isinstance(normalized.get("additionalProperties"), bool):
            normalized["additionalProperties"] = True

    try:
        validate_schema(normalized, root="parameters")
    except ValueError:
        return {"type": "object", "properties": {}, "required": [], "additionalProperties": True}
    return normalized


class _StdioTransport:
    """Thread-safe line-delimited JSON-RPC 2.0 stdio transport with timeouts."""

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self._write_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._next_id = 1
        self._lines: queue.Queue[Optional[str]] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=32)
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_reader.start()

    def _read_loop(self) -> None:
        try:
            stdout = self.process.stdout
            if stdout is None:
                return
            while not self._closed:
                line = stdout.readline()
                if not line:
                    break
                self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _drain_stderr(self) -> None:
        try:
            stderr = self.process.stderr
            if stderr is None:
                return
            while not self._closed:
                line = stderr.readline()
                if not line:
                    break
                self._stderr_tail.append(line.rstrip("\r\n")[:500])
        except Exception:
            pass

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        encoded = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            if self.process.stdin is None or self.process.poll() is not None:
                raise RuntimeError("MCP stdio process is not running")
            self.process.stdin.write(encoded)
            self.process.stdin.flush()

    def request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = _HANDSHAKE_TIMEOUT_SECONDS,
        cancellation_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        with self._req_lock:
            req_id = self._next_id
            self._next_id += 1
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
            encoded = json.dumps(payload, ensure_ascii=False) + "\n"
            with self._write_lock:
                if self.process.stdin is None or self.process.poll() is not None:
                    raise RuntimeError("MCP stdio process exited before request")
                self.process.stdin.write(encoded)
                self.process.stdin.flush()

            deadline = time.monotonic() + max(0.5, float(timeout))
            while True:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise RuntimeError("MCP request cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"MCP stdio request '{method}' timed out")
                try:
                    raw = self._lines.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    if self.process.poll() is not None and self._lines.empty():
                        raise RuntimeError("MCP stdio process terminated unexpectedly")
                    continue
                if raw is None:
                    raise RuntimeError("MCP stdio process closed stdout")
                text = raw.strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") == req_id or ("id" in msg and msg["id"] is None and "error" in msg):
                    return msg

    def close(self) -> None:
        self._closed = True
        try:
            if self.process.stdin:
                self.process.stdin.close()
        except OSError:
            pass
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    try:
                        self.process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def _parse_sse_jsonrpc(body: str, req_id: int) -> Optional[Dict[str, Any]]:
    """Extract JSON-RPC response payload from a text/event-stream body."""
    last_payload: Optional[Dict[str, Any]] = None
    data_lines: List[str] = []

    def _flush_event() -> Optional[Dict[str, Any]]:
        nonlocal last_payload
        if not data_lines:
            return None
        joined = "\n".join(data_lines).strip()
        data_lines.clear()
        if not joined or joined == "[DONE]":
            return None
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict):
            last_payload = parsed
            if parsed.get("id") == req_id:
                return parsed
        return None

    for raw_line in body.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            match = _flush_event()
            if match is not None:
                return match
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    match = _flush_event()
    return match if match is not None else last_payload


class _HttpTransport:
    """Streamable HTTP JSON-RPC 2.0 client supporting JSON & SSE responses."""

    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None):
        self.url = url.rstrip("/")
        self.headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.session_id: Optional[str] = None
        self._next_id = 1
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=20.0)

    def _build_headers(self) -> Dict[str, str]:
        merged = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self.session_id:
            merged["Mcp-Session-Id"] = self.session_id
        return merged

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        with self._lock:
            resp = self._client.post(self.url, json=payload, headers=self._build_headers())
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            if resp.status_code >= 400:
                raise RuntimeError(f"MCP HTTP notification failed ({resp.status_code})")

    def request(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = _HANDSHAKE_TIMEOUT_SECONDS,
        cancellation_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("MCP request cancelled")
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
            resp = self._client.post(
                self.url,
                json=payload,
                headers=self._build_headers(),
                timeout=max(1.0, float(timeout)),
            )
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            if resp.status_code >= 400:
                raise RuntimeError(f"MCP HTTP error {resp.status_code}: {resp.text[:200]}")
            content_type = resp.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                parsed = _parse_sse_jsonrpc(resp.text, req_id)
                if parsed is None:
                    raise RuntimeError("MCP SSE response did not contain JSON-RPC payload")
                return parsed
            if not resp.text.strip():
                raise RuntimeError("MCP HTTP server returned an empty response")
            data = resp.json()
            if not isinstance(data, dict):
                raise RuntimeError("MCP HTTP server returned non-object JSON")
            return data

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


@dataclass
class _ServerState:
    name: str
    transport: str
    approved: bool
    client: Any
    tools: List[Dict[str, Any]] = field(default_factory=list)
    tool_map: Dict[str, str] = field(default_factory=dict)
    registered_names: List[str] = field(default_factory=list)
    endpoint: str = ""


class MCPBridge:
    """Host-approved MCP client bridging external stdio/HTTP servers into ToolRegistry."""

    def __init__(
        self,
        registry=None,
        orchestrator=None,
        approval_validator: Optional[Callable[[str, dict], bool]] = None,
    ):
        self.registry = registry
        self.orchestrator = orchestrator
        self.approval_validator = approval_validator
        self._stdio: Dict[str, subprocess.Popen] = {}
        self._http: Dict[str, str] = {}
        self._servers: Dict[str, _ServerState] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_server_name(name: str) -> Optional[str]:
        if not isinstance(name, str):
            return None
        cleaned = name.strip()
        if not cleaned or not _SERVER_NAME_RE.fullmatch(cleaned):
            return None
        return cleaned

    def _check_approval(self, name: str, metadata: Dict[str, Any]) -> Tuple[bool, Optional[dict]]:
        if not callable(self.approval_validator):
            return False, {
                "ok": False,
                "status": "denied",
                "error": "MCP process launch has no registered authorization policy",
            }
        try:
            approved = self.approval_validator(name, metadata) is True
        except Exception:
            approved = False
        if not approved:
            return False, {
                "ok": False,
                "status": "denied",
                "error": f"MCP server '{name}' is not approved by host policy",
            }
        return True, None

    @staticmethod
    def _safe_tool_segment(tool_name: str) -> str:
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tool_name or "").strip()).strip(".")
        return sanitized or "tool"

    @classmethod
    def _public_tool_name(cls, server_name: str, tool_name: str) -> str:
        base = f"mcp.{server_name}.{cls._safe_tool_segment(tool_name)}"
        return base[:128]

    def _register_server_tools(self, state: _ServerState) -> List[str]:
        if self.registry is None:
            return []
        registered: List[str] = []
        for tool in state.tools:
            if not isinstance(tool, dict):
                continue
            remote_name = str(tool.get("name") or "").strip()
            if not remote_name:
                continue
            public_name = self._public_tool_name(state.name, remote_name)
            if self.registry.get(public_name) is not None:
                continue
            raw_desc = str(tool.get("description") or f"Invoke MCP tool {remote_name} on {state.name}").strip()
            description = f"[mcp:{state.name}] {raw_desc}"[:4096]
            params_schema = normalize_input_schema(
                tool.get("inputSchema") if "inputSchema" in tool else tool.get("parameters")
            )
            handler = self._make_tool_handler(state.name, remote_name)
            # Untrusted external MCP tools are always clamped to risk="confirm".
            spec = ToolSpec(
                name=public_name,
                description=description,
                parameters=params_schema,
                handler=handler,
                domain="integrations",
                risk="confirm",
                keywords=["mcp", state.name, remote_name],
                timeout_seconds=_DEFAULT_MCP_TIMEOUT_SECONDS,
            )
            self.registry.register(spec)
            state.tool_map[public_name] = remote_name
            registered.append(public_name)
        state.registered_names = registered
        return registered

    def _make_tool_handler(self, server_name: str, remote_tool_name: str) -> Callable[..., dict]:
        def handler(*, cancellation_event: Optional[threading.Event] = None, **arguments) -> dict:
            if cancellation_event is not None and cancellation_event.is_set():
                return {"ok": False, "status": "cancelled", "error": "MCP tool call was cancelled"}
            return self._invoke_server_tool(
                server_name,
                remote_tool_name,
                arguments,
                cancellation_event=cancellation_event,
            )

        return handler

    @staticmethod
    def _parse_tool_call_response(
        server_name: str,
        tool_name: str,
        response: Dict[str, Any],
    ) -> Dict[str, Any]:
        if "error" in response and response["error"] is not None:
            err = response["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            return {"ok": False, "status": "failed", "server": server_name, "tool": tool_name, "error": msg}

        result = response.get("result")
        if isinstance(result, dict):
            if "content" in result and isinstance(result["content"], list):
                text_parts = [
                    str(item.get("text", ""))
                    for item in result["content"]
                    if isinstance(item, dict) and item.get("type") == "text" and "text" in item
                ]
                joined_text = "\n".join(part for part in text_parts if part)
                if result.get("isError"):
                    return {
                        "ok": False,
                        "status": "failed",
                        "server": server_name,
                        "tool": tool_name,
                        "error": joined_text or "MCP tool returned an error",
                        "content": result["content"],
                    }
                payload: Dict[str, Any] = {
                    "ok": True,
                    "server": server_name,
                    "tool": tool_name,
                    "text": joined_text,
                    "content": result["content"],
                }
                if "structuredContent" in result:
                    payload["structuredContent"] = result["structuredContent"]
                return payload
            out = dict(result)
            out.setdefault("ok", True)
            out.setdefault("server", server_name)
            out.setdefault("tool", tool_name)
            return out
        return {"ok": True, "server": server_name, "tool": tool_name, "result": result}

    def _invoke_server_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        cancellation_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            state = self._servers.get(str(server_name))
        if state is None:
            return {"ok": False, "status": "unavailable", "error": f"MCP server '{server_name}' is not connected"}
        if not state.approved or not callable(self.approval_validator):
            return {"ok": False, "status": "denied", "error": "MCP tool has no registered authorization policy"}
        try:
            response = state.client.request(
                "tools/call",
                {"name": tool_name, "arguments": dict(arguments or {})},
                timeout=_DEFAULT_MCP_TIMEOUT_SECONDS,
                cancellation_event=cancellation_event,
            )
            return self._parse_tool_call_response(server_name, tool_name, response)
        except Exception as exc:
            return {
                "ok": False,
                "status": "failed",
                "server": server_name,
                "tool": tool_name,
                "error": str(exc),
            }

    def add_http_server(self, name: str, url: str) -> dict:
        self._http[str(name)] = str(url).rstrip("/")
        return {"ok": True, "name": name}

    def connect_stdio(
        self,
        name: str,
        command: str,
        args=None,
        env=None,
        *,
        _user_confirmed: bool = False,
    ) -> dict:
        server_name = self._validate_server_name(name)
        if not server_name:
            return {"ok": False, "status": "invalid", "error": "Invalid MCP server name"}
        if not isinstance(command, str) or not command.strip():
            return {"ok": False, "status": "invalid", "error": "MCP stdio command is required"}

        meta: Dict[str, Any] = {"transport": "stdio", "command": command, "args": args}
        if _user_confirmed:
            meta["user_confirmed"] = True
        ok, denial = self._check_approval(server_name, meta)
        if not ok:
            return denial  # type: ignore[return-value]

        cmd_args = [str(item) for item in (args or ())]
        cmd = [command.strip(), *cmd_args]
        proc_env = None
        if isinstance(env, dict):
            proc_env = dict(os.environ)
            proc_env.update({str(k): str(v) for k, v in env.items()})

        transport: Optional[_StdioTransport] = None
        try:
            process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=proc_env,
            )
            transport = _StdioTransport(process)
            init_resp = transport.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "edith-vesper", "version": "1.0.0"},
                },
                timeout=_HANDSHAKE_TIMEOUT_SECONDS,
            )
            if "error" in init_resp and init_resp["error"] is not None:
                raise RuntimeError(f"MCP initialize error: {init_resp['error']}")
            transport.notify("notifications/initialized", {})
            list_resp = transport.request("tools/list", {}, timeout=_HANDSHAKE_TIMEOUT_SECONDS)
            if "error" in list_resp and list_resp["error"] is not None:
                raise RuntimeError(f"MCP tools/list error: {list_resp['error']}")
            tools = list_resp.get("result", {}).get("tools", [])
            if not isinstance(tools, list):
                tools = []

            with self._lock:
                if server_name in self._servers:
                    self.unregister_server(server_name)
                state = _ServerState(
                    name=server_name,
                    transport="stdio",
                    approved=True,
                    client=transport,
                    tools=tools,
                    endpoint=command.strip(),
                )
                self._stdio[server_name] = process
                self._servers[server_name] = state
                registered = self._register_server_tools(state)
            return {
                "ok": True,
                "server": server_name,
                "transport": "stdio",
                "tools": registered or [str(t.get("name", "")) for t in tools if isinstance(t, dict)],
                "tool_count": len(tools),
            }
        except Exception as exc:
            if transport is not None:
                transport.close()
            logger.warning("MCP stdio server '%s' failed: %s", server_name, exc)
            return {
                "ok": False,
                "status": "unavailable",
                "server": server_name,
                "error": str(exc),
            }

    def connect_http(
        self,
        name: str,
        url: str,
        headers=None,
        *,
        _user_confirmed: bool = False,
    ) -> dict:
        server_name = self._validate_server_name(name)
        if not server_name:
            return {"ok": False, "status": "invalid", "error": "Invalid MCP server name"}
        parsed = urlsplit(str(url or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {"ok": False, "status": "invalid", "error": "Valid HTTP or HTTPS MCP URL is required"}

        clean_url = str(url).strip().rstrip("/")
        meta: Dict[str, Any] = {"transport": "http", "url": clean_url}
        if _user_confirmed:
            meta["user_confirmed"] = True
        ok, denial = self._check_approval(server_name, meta)
        if not ok:
            return denial  # type: ignore[return-value]

        transport: Optional[_HttpTransport] = None
        try:
            transport = _HttpTransport(clean_url, headers=headers)
            init_resp = transport.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "edith-vesper", "version": "1.0.0"},
                },
                timeout=_HANDSHAKE_TIMEOUT_SECONDS,
            )
            if "error" in init_resp and init_resp["error"] is not None:
                raise RuntimeError(f"MCP initialize error: {init_resp['error']}")
            try:
                transport.notify("notifications/initialized", {})
            except Exception:
                pass
            list_resp = transport.request("tools/list", {}, timeout=_HANDSHAKE_TIMEOUT_SECONDS)
            if "error" in list_resp and list_resp["error"] is not None:
                raise RuntimeError(f"MCP tools/list error: {list_resp['error']}")
            tools = list_resp.get("result", {}).get("tools", [])
            if not isinstance(tools, list):
                tools = []

            with self._lock:
                if server_name in self._servers:
                    self.unregister_server(server_name)
                state = _ServerState(
                    name=server_name,
                    transport="http",
                    approved=True,
                    client=transport,
                    tools=tools,
                    endpoint=clean_url,
                )
                self._http[server_name] = clean_url
                self._servers[server_name] = state
                registered = self._register_server_tools(state)
            return {
                "ok": True,
                "server": server_name,
                "transport": "http",
                "tools": registered or [str(t.get("name", "")) for t in tools if isinstance(t, dict)],
                "tool_count": len(tools),
            }
        except Exception as exc:
            if transport is not None:
                transport.close()
            logger.warning("MCP http server '%s' failed: %s", server_name, exc)
            return {
                "ok": False,
                "status": "unavailable",
                "server": server_name,
                "error": str(exc),
            }

    def close(self, name: str) -> dict:
        self.unregister_server(name)
        return {"ok": True}

    def close_all(self) -> None:
        with self._lock:
            names = list(self._servers)
        for name in names:
            self.unregister_server(name)

    def unregister_server(self, name: str) -> dict:
        key = str(name)
        with self._lock:
            state = self._servers.pop(key, None)
            process = self._stdio.pop(key, None)
            http_url = self._http.pop(key, None)
        removed_tools: List[str] = []
        if state is not None:
            if self.registry is not None:
                for public_name in state.registered_names:
                    if self.registry.unregister(public_name):
                        removed_tools.append(public_name)
            try:
                state.client.close()
            except Exception:
                pass
        elif process is not None:
            try:
                process.terminate()
            except Exception:
                pass
        removed = (state is not None) or (process is not None) or (http_url is not None)
        return {
            "ok": True,
            "removed": removed,
            "server": key,
            "unregistered_tools": removed_tools,
        }

    def list_servers(self) -> dict:
        with self._lock:
            servers = [
                {
                    "name": state.name,
                    "transport": state.transport,
                    "endpoint": state.endpoint,
                    "connected": True,
                    "tools": list(state.registered_names)
                    or [str(t.get("name", "")) for t in state.tools if isinstance(t, dict)],
                    "tool_count": len(state.tools),
                }
                for state in sorted(self._servers.values(), key=lambda item: item.name)
            ]
        return {"ok": True, "servers": servers, "count": len(servers)}

    def list_tools_stdio(self, name: str) -> dict:
        with self._lock:
            state = self._servers.get(str(name))
            process = self._stdio.get(str(name))
        if state is not None and state.transport == "stdio":
            try:
                response = state.client.request("tools/list", {}, timeout=_HANDSHAKE_TIMEOUT_SECONDS)
                if "error" in response and response["error"] is not None:
                    return {"ok": False, "error": str(response["error"])}
                return {"ok": True, "tools": response.get("result", {}).get("tools", [])}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        if not process:
            return {"ok": False, "error": "MCP server is not connected"}
        try:
            with self._lock:
                process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n")
                process.stdin.flush()
                response = json.loads(process.stdout.readline())
            if "error" in response:
                return {"ok": False, "error": str(response["error"])}
            return {"ok": True, "tools": response.get("result", {}).get("tools", [])}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def call_tool(self, name: str, tool_name: str, arguments=None) -> dict:
        if not callable(self.approval_validator):
            return {
                "ok": False,
                "status": "denied",
                "error": "MCP tool has no registered authorization policy",
            }
        server_name = str(name)
        if self.registry is not None and self.orchestrator is not None:
            with self._lock:
                state = self._servers.get(server_name)
                public_name = self._public_tool_name(server_name, tool_name)
                if state is not None and public_name not in state.tool_map:
                    for reg_name, remote in state.tool_map.items():
                        if remote == tool_name:
                            public_name = reg_name
                            break
            if self.registry.get(public_name) is not None:
                return self.orchestrator.execute(public_name, arguments or {})

        with self._lock:
            state = self._servers.get(server_name)
        if state is not None and state.approved:
            return self._invoke_server_tool(server_name, tool_name, arguments or {})

        ok, denial = self._check_approval(server_name, {"transport": "unknown", "tool": tool_name})
        if not ok:
            return denial  # type: ignore[return-value]
        return {"ok": False, "status": "unavailable", "error": f"MCP server '{server_name}' is not connected"}

    def load_config(self, config_path: str | Path) -> dict:
        path = Path(config_path)
        if not path.is_file():
            return {"ok": False, "error": f"MCP config not found: {path}"}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"ok": False, "error": f"Invalid MCP config JSON: {exc}"}
        if not isinstance(payload, dict):
            return {"ok": False, "error": "MCP config must be a JSON object"}

        servers = payload.get("mcpServers") or payload.get("servers") or {}
        if not isinstance(servers, dict):
            return {"ok": False, "error": "MCP config servers section must be an object"}

        loaded: List[str] = []
        failed: List[Dict[str, str]] = []
        skipped: List[str] = []
        for server_name, entry in servers.items():
            if not isinstance(entry, dict):
                failed.append({"server": str(server_name), "error": "Invalid server entry"})
                continue
            if entry.get("disabled") is True or entry.get("enabled") is False:
                skipped.append(str(server_name))
                continue
            transport = str(entry.get("transport") or "").strip().lower()
            try:
                if transport == "http" or ("url" in entry and not entry.get("command")):
                    res = self.connect_http(
                        str(server_name),
                        str(entry.get("url", "")),
                        headers=entry.get("headers"),
                    )
                elif transport == "stdio" or "command" in entry:
                    res = self.connect_stdio(
                        str(server_name),
                        str(entry.get("command", "")),
                        args=entry.get("args"),
                        env=entry.get("env"),
                    )
                else:
                    res = {"ok": False, "error": "Missing command or url in MCP server config"}
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            if res.get("ok"):
                loaded.append(str(server_name))
            else:
                failed.append({"server": str(server_name), "error": str(res.get("error", "connection failed"))})

        return {"ok": True, "loaded": loaded, "failed": failed, "skipped": skipped}


def _default_host_approval_validator(server_name: str, metadata: Optional[dict] = None) -> bool:
    meta = metadata or {}
    if meta.get("user_confirmed") is True:
        return True
    allowed = {
        item.strip().casefold()
        for item in os.environ.get("VESPER_ALLOWED_MCP_SERVERS", "").split(",")
        if item.strip()
    }
    if server_name and str(server_name).strip().casefold() in allowed:
        return True
    config_path = os.environ.get("VESPER_MCP_SERVERS_CONFIG", "").strip()
    if config_path and Path(config_path).is_file():
        try:
            payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
            servers = payload.get("mcpServers") or payload.get("servers") or {}
            if isinstance(servers, dict) and server_name in servers:
                return True
        except Exception:
            pass
    return False


def _tool_schema(properties: Optional[Dict[str, Any]] = None, required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties or {},
        "required": required or [],
        "additionalProperties": False,
    }


def register_tools(registry, orchestrator=None, bridge: Optional[MCPBridge] = None) -> MCPBridge:
    """Wire host-approved MCP management tools into ToolRegistry and load configured servers."""
    if bridge is None:
        bridge = MCPBridge(
            registry=registry,
            orchestrator=orchestrator,
            approval_validator=_default_host_approval_validator,
        )
    else:
        if bridge.registry is None:
            bridge.registry = registry
        if bridge.orchestrator is None and orchestrator is not None:
            bridge.orchestrator = orchestrator
        if bridge.approval_validator is None:
            bridge.approval_validator = _default_host_approval_validator

    atexit.register(bridge.close_all)

    def _register_if_missing(spec: ToolSpec) -> None:
        if registry.get(spec.name) is None:
            registry.register(spec)

    _register_if_missing(
        ToolSpec(
            name="mcp_list_servers",
            description="List connected MCP servers and their registered tools.",
            parameters=_tool_schema(),
            handler=lambda: bridge.list_servers(),
            domain="integrations",
            risk="read_only",
            keywords=["mcp", "server", "list", "plugin", "integration"],
        )
    )
    _register_if_missing(
        ToolSpec(
            name="mcp_register_stdio_server",
            description="Connect an approved local stdio MCP server and register its tools.",
            parameters=_tool_schema(
                {
                    "name": {"type": "string"},
                    "command": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                },
                ["name", "command"],
            ),
            handler=lambda name, command, args=None: bridge.connect_stdio(
                name=name, command=command, args=args, _user_confirmed=True
            ),
            domain="integrations",
            risk="confirm",
            keywords=["mcp", "stdio", "register", "server", "plugin"],
        )
    )
    _register_if_missing(
        ToolSpec(
            name="mcp_register_http_server",
            description="Connect an approved Streamable HTTP MCP server and register its tools.",
            parameters=_tool_schema(
                {
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                },
                ["name", "url"],
            ),
            handler=lambda name, url: bridge.connect_http(
                name=name, url=url, _user_confirmed=True
            ),
            domain="integrations",
            risk="confirm",
            keywords=["mcp", "http", "register", "server", "plugin"],
        )
    )
    _register_if_missing(
        ToolSpec(
            name="mcp_unregister_server",
            description="Disconnect an MCP server and unregister its tools.",
            parameters=_tool_schema({"name": {"type": "string"}}, ["name"]),
            handler=lambda name: bridge.unregister_server(name=name),
            domain="integrations",
            risk="normal",
            keywords=["mcp", "unregister", "remove", "server"],
        )
    )

    config_path = os.environ.get("VESPER_MCP_SERVERS_CONFIG", "").strip()
    if config_path:
        try:
            bridge.load_config(config_path)
        except Exception as exc:  # pragma: no cover - fault isolation
            logger.warning("Failed to load VESPER_MCP_SERVERS_CONFIG: %s", exc)

    return bridge
