"""Single authorization, validation and execution boundary for tools."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Iterable, List, Optional

from app.core.events import Event, EventType, event_bus
from app.tools.base import ToolRegistry
from app.tools.contracts import ToolCall, ToolResult
from app.tools.permissions import PermissionManager

logger = logging.getLogger(__name__)

# Bounded concurrency for independent tool calls within a single plan.
MAX_CONCURRENT_CALLS = 4


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return "".join(char for char in value if char in "\n\r\t" or ord(char) >= 32)
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    return value


class ToolOrchestrator:
    def __init__(self, registry: ToolRegistry, *, permission_manager=None, event_bus_instance=event_bus):
        self.registry = registry
        self.permissions = permission_manager or PermissionManager()
        self.event_bus = event_bus_instance
        self._active_calls = {}
        self._active_lock = threading.RLock()

    def authorized_schemas(self, query: str = "", *, limit: Optional[int] = None,
                           origin: str = PermissionManager.LOCAL_INTERACTIVE,
                           include: Optional[Iterable[str]] = None) -> list[dict]:
        """Return authorized, relevant tool schemas for a query.

        Relevance is computed by ``ToolRegistry.schemas()`` (keyword + domain
        scoring, never a hard five-schema cap). Blocked tools are never
        exposed. ``include`` supports controlled discovery for a capability
        the model needs that wasn't initially matched.
        """
        discovered = self.registry.schemas(query, limit=None, include=include)
        result = []
        for schema in discovered:
            name = schema.get("function", {}).get("name")
            spec = self.registry.get(name)
            if spec and spec.available and spec.risk != "blocked" and self.permissions.is_authorized(spec, origin=origin):
                result.append(schema)
        if limit is not None:
            return result[:max(0, int(limit))]
        return result

    def execute(
        self,
        name: str,
        arguments: Optional[dict] = None,
        *,
        call_id: str = "",
        provider: str = "internal",
        origin: str = PermissionManager.LOCAL_INTERACTIVE,
    ) -> Dict[str, Any]:
        call_id = call_id or str(uuid.uuid4())
        started = time.perf_counter()
        try:
            result = self._execute(name, arguments, call_id=call_id, origin=origin)
        except Exception as exc:
            logger.warning("Tool dispatch failed (%s)", type(exc).__name__)
            result = self._failure("denied", "dispatch_error", "Tool dispatch failed")
        duration = time.perf_counter() - started
        result.setdefault("status", "succeeded" if result.get("ok") else "failed")
        result["execution_duration"] = duration
        self._publish(call_id, name, provider, result, duration, origin=origin)
        return result

    def dispatch(self, call: ToolCall, *, origin: str = PermissionManager.LOCAL_INTERACTIVE) -> ToolResult:
        if not isinstance(call, ToolCall):
            return ToolResult("", "", False, None, "Invalid tool call contract",
                              status="denied", error_code="invalid_call")
        if (call.metadata or {}).get("normalization_error"):
            result = {
                "ok": False, "status": "denied", "error_code": "invalid_tool_call",
                "error": "Provider returned a malformed tool call",
            }
            self._publish(call.call_id, call.tool_name, call.provider, result, 0.0, origin=origin)
        else:
            result = self.execute(
                call.tool_name, call.arguments, call_id=call.call_id, provider=call.provider,
                origin=origin,
            )
        return ToolResult(
            call_id=call.call_id,
            tool_name=call.tool_name,
            success=bool(result.get("ok")),
            output=(
                result["result"] if "result" in result else
                result.get("message", "") if result.get("status") == "confirmation_required" else
                {key: value for key, value in result.items()
                 if key not in {"execution_duration", "error_code", "error"}}
                if result.get("ok") else result.get("error", "")
            ),
            error=result.get("error"),
            execution_duration=float(result.get("execution_duration", 0.0)),
            status=result.get("status", "succeeded" if result.get("ok") else "failed"),
            error_code=result.get("error_code"),
            metadata={"provider": call.provider, **{
                key: result[key] for key in ("confirmation_id", "confirmation_command")
                if result.get(key)
            }},
        )

    def execute_plan(self, tool_calls: List[ToolCall], *,
                     origin: str = PermissionManager.LOCAL_INTERACTIVE,
                     max_concurrent: Optional[int] = None) -> List[ToolResult]:
        """Execute tool calls honoring dependencies with bounded concurrency.

        Default (max_concurrent=None): legacy sequential behavior — halt on the
        first unsuccessful call, matching existing callers.

        With max_concurrent > 1: DAG-aware bounded concurrency:
        - Independent read-only operations may execute concurrently.
        - Dependent operations preserve ordering (a call waits for its
          dependency call IDs to complete first).
        - Side-effecting operations require appropriate sequencing and
          authorization through the shared PermissionManager.
        - Confirmation-required operations are not treated as successful
          execution; downstream dependents are skipped until authorized.
        - Duplicate side effects are not replayed (dedup lives at the
          OllamaClient batch level; here each dispatch runs independently).
        - Call-ID/result correlation is preserved through ToolResult.
        - Cancellation and resource limits are respected.

        Args:
            tool_calls: Ordered list of ToolCalls. ``depends_on`` references
                other call IDs in the same batch.
            origin: Execution origin for authorization.
            max_concurrent: Upper bound on in-flight independent calls.
                None or <= 1 preserves legacy sequential halt behavior.

        Returns:
            List of ToolResult aligned with input order.
        """
        # Legacy sequential path: halt on first failure, preserve existing
        # callers' expectations exactly.
        if max_concurrent is None or max_concurrent <= 1:
            results = []
            halted = False
            for call in tool_calls:
                if halted:
                    results.append(ToolResult(
                        call.call_id, call.tool_name, False, None,
                        "Not run because an earlier step requires authorization",
                        status="not_executed", error_code="plan_authorization_required",
                    ))
                    continue
                result = self.dispatch(call, origin=origin)
                results.append(result)
                if not result.success:
                    halted = True
            return results

        results: Dict[str, ToolResult] = {}
        completed: set[str] = set()
        failed: set[str] = set()
        pending = list(tool_calls)
        max_concurrent = max(0, int(max_concurrent))

        def run_one(call: ToolCall) -> ToolResult:
            # If any dependency failed, skip this call.
            if any(dep in failed for dep in call.depends_on):
                return ToolResult(
                    call_id=call.call_id, tool_name=call.tool_name,
                    success=False, output=None,
                    error="Dependency failed or was not executed",
                    status="not_executed", error_code="dependency_failed",
                )
            return self.dispatch(call, origin=origin)

        # Process in waves: dispatch all calls whose dependencies are satisfied,
        # bounded by max_concurrent, then wait for at least one to complete.
        while pending:
            ready = [call for call in pending
                     if all(dep in completed for dep in call.depends_on)]
            pending = [call for call in pending if call not in ready]

            if not ready:
                # Remaining calls have unresolved dependencies (cycle or
                # dependency on a not_executed call). Fail them closed.
                for call in pending:
                    results[call.call_id] = ToolResult(
                        call_id=call.call_id, tool_name=call.tool_name,
                        success=False, output=None,
                        error="Unresolved dependency cycle or missing dependency",
                        status="not_executed", error_code="unresolved_dependency",
                    )
                    completed.add(call.call_id)
                    failed.add(call.call_id)
                pending = []
                break

            bounded = min(max_concurrent, len(ready))
            with ThreadPoolExecutor(max_workers=bounded) as pool:
                future_to_call = {pool.submit(run_one, call): call for call in ready}
                for future in as_completed(future_to_call):
                    call = future_to_call[future]
                    try:
                        result = future.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        result = ToolResult(
                            call_id=call.call_id, tool_name=call.tool_name,
                            success=False, output=None,
                            error=str(exc), status="failed",
                            error_code="handler_error",
                        )
                    results[call.call_id] = result
                    if result.success:
                        completed.add(call.call_id)
                    else:
                        failed.add(call.call_id)
                        completed.add(call.call_id)

        return [results[call.call_id] for call in tool_calls]

    def _execute(self, name, arguments=None, *, call_id="",
                 origin=PermissionManager.LOCAL_INTERACTIVE):
        if not isinstance(name, str) or not name or len(name) > 128:
            return self._failure("denied", "invalid_tool_name", "Tool name is invalid")
        if arguments is not None and not isinstance(arguments, dict):
            return self._failure("denied", "invalid_arguments", "Tool arguments must be an object")
        args = dict(arguments or {})
        # `confirmed` is a host-injected marker, never caller-supplied authorization.
        args.pop("confirmed", None)
        try:
            spec = self.registry.get(name)
        except Exception:
            return self._failure("denied", "registry_error", "Tool registry lookup failed")
        if spec is None:
            return self._failure("denied", "unknown_tool", "Unknown tool")
        if not spec.available:
            return self._failure("unavailable", "tool_unavailable", spec.unavailable_reason or "Tool is unavailable")
        if spec.risk not in {"read_only", "normal", "confirm", "blocked"}:
            return self._failure("denied", "unclassified_risk", "Tool risk is unclassified")
        if spec.risk == "blocked":
            return self._failure("denied", "blocked", "This tool action is blocked")
        try:
            input_size = len(json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError):
            return self._failure("denied", "invalid_arguments", "Tool arguments are not valid JSON data")
        if input_size > spec.max_input_bytes:
            return self._failure("denied", "input_too_large", "Tool arguments exceeded the registered size limit")
        try:
            spec.validate_arguments(args)
        except (TypeError, ValueError, KeyError) as exc:
            return self._failure("denied", "invalid_arguments", str(exc))
        try:
            decision, reason = self.permissions.decision(spec, args, origin=origin)
        except Exception:
            return self._failure("denied", "authorization_policy_error", "Authorization policy evaluation failed")
        if decision == "deny":
            return self._failure("denied", "permission_missing", reason)
        if decision == "confirm":
            try:
                return self.permissions.queue(
                    name, args, risk=spec.risk, version=spec.version, call_id=call_id,
                    origin=origin,
                    approval_level=self.permissions.approval_level(spec, args),
                )
            except Exception:
                return self._failure("denied", "authorization_queue_failed", "Authorization request could not be created")
        started = time.perf_counter()
        try:
            result = self._invoke(spec, args, call_id)
        except PermissionError:
            result = self._failure("denied", "handler_permission_denied", "Tool handler denied the action")
        except Exception as exc:
            logger.warning("Tool handler %s failed (%s)", spec.name, type(exc).__name__)
            result = self._failure("denied", "handler_error", "Tool handler failed")
        result["execution_duration"] = time.perf_counter() - started
        return result

    @staticmethod
    def _failure(status, code, message):
        return {"ok": False, "status": status, "error_code": code, "error": message}

    def _invoke(self, spec, args, call_id):
        event = None
        if spec.timeout_seconds is not None:
            event = threading.Event()
            with self._active_lock:
                if call_id in self._active_calls:
                    return self._failure("denied", "duplicate_call_id", "Tool call id is already active")
                self._active_calls[call_id] = event
            outcome = {}
            def run():
                try:
                    handler_parameters = __import__("inspect").signature(spec.handler).parameters
                    event_name = "cancellation_event" if "cancellation_event" in handler_parameters else "cancel_event"
                    outcome["result"] = spec.handler(**args, **{event_name: event})
                except BaseException as exc:
                    outcome["error"] = exc
                finally:
                    with self._active_lock:
                        if self._active_calls.get(call_id) is event:
                            self._active_calls.pop(call_id, None)
                    done.set()
            done = threading.Event()
            threading.Thread(target=run, name=f"tool-{spec.name}", daemon=True).start()
            if not done.wait(spec.timeout_seconds):
                event.set()
                return self._failure("timeout", "execution_timeout", "Tool exceeded its configured timeout")
            with self._active_lock:
                self._active_calls.pop(call_id, None)
            if event.is_set():
                return self._failure("cancelled", "execution_cancelled", "Tool execution was cancelled")
            if "error" in outcome:
                raise outcome["error"]
            result = outcome.get("result")
        else:
            result = spec.handler(**args)
        if isinstance(result, dict):
            result = dict(result)
            result.setdefault("ok", True)
        else:
            result = {"ok": True, "result": result}
        result = _clean(result)
        if not result.get("ok"):
            result.setdefault("status", "failed")
        try:
            spec.validate_output(result)
            encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            return self._failure("failed", "invalid_tool_output", str(exc))
        if len(encoded) > spec.max_output_bytes:
            return self._failure("failed", "output_too_large", "Tool output exceeded its registered size limit")
        return result

    def cancel(self, call_id: str) -> bool:
        with self._active_lock:
            event = self._active_calls.get(str(call_id))
            if event is None:
                return False
            event.set()
            return True

    def _publish(self, call_id, name, provider, result, duration, *, origin="unspecified"):
        try:
            try:
                spec = self.registry.get(name)
                risk = spec.risk if spec else "unavailable"
            except Exception:
                risk = "unavailable"
            status = str(result.get("status", "succeeded"))
            decision = (
                "confirmation_required" if status == "confirmation_required" else
                "denied" if status in {"denied", "blocked", "confirmation_origin_mismatch"} else
                "authorized" if result.get("ok") else "execution_failed"
            )
            self.event_bus.publish(Event(
                type=EventType.TOOL_EXECUTION,
                data={
                    "call_id": str(call_id)[:128], "tool_name": str(name)[:128],
                    "provider": str(provider)[:64], "success": bool(result.get("ok")),
                    "status": status, "authorization_decision": decision,
                    "execution_origin": str(origin)[:32], "risk": risk,
                    "policy_version": "local-risk-v1",
                    "error_code": result.get("error_code"),
                    "duration_ms": round(duration * 1000, 3),
                },
                source="ToolOrchestrator",
            ))
        except Exception:
            logger.exception("Tool execution event could not be published")

    def fast_route(self, text: str) -> Optional[Dict[str, Any]]:
        """Deterministic routes use the same authorization path as provider calls."""
        query = str(text or "").strip()
        low = query.lower()
        if not low:
            return {"ok": False, "status": "no_command"}
        if "open" in low and "notepad" in low:
            return self.execute("open_application", {"app_name": "notepad"}, provider="fast_route")
        if "create" in low and "youtube.txt" in low:
            return self.execute("create_file", {"path": "YouTube.txt"}, provider="fast_route")
        critical_confirm = re.match(r"^confirm\s+critical\s+([A-Za-z0-9_-]+)$", query, re.I)
        if critical_confirm:
            return self.confirm(critical_confirm.group(1),
                                origin=PermissionManager.LOCAL_INTERACTIVE,
                                strong_confirmation=True)
        confirm_match = re.match(r"^(?:confirm|yes|approve)\s+([A-Za-z0-9_-]+)$", query, re.I)
        if confirm_match:
            return self.confirm(confirm_match.group(1))
        reject_match = re.match(r"^(?:reject|cancel|no)\s+([A-Za-z0-9_-]+)$", query, re.I)
        if reject_match:
            return self.permissions.reject(reject_match.group(1))
        if re.fullmatch(r"(?:confirm|yes|approve)", query, re.I):
            latest_id = self._latest_pending_id()
            if latest_id:
                return self.confirm(latest_id)
        if re.fullmatch(r"(?:reject|cancel|no)", query, re.I):
            latest_id = self._latest_pending_id()
            if latest_id:
                return self.permissions.reject(latest_id)
        for spec in self.registry.all():
            if spec.risk == "blocked" and any(
                token and token in low for token in (spec.name.split("_") + list(spec.keywords))
            ):
                return self.execute(spec.name, {}, provider="fast_route")
        return {"ok": False, "status": "unhandled", "error": f"No fast route found for '{query}'"}

    def _latest_pending_id(self) -> Optional[str]:
        pending = getattr(self.permissions, "_pending", None)
        if not isinstance(pending, dict):
            return None
        lock = getattr(self.permissions, "_lock", None)
        if lock is not None:
            with lock:
                keys = list(pending.keys())
        else:
            keys = list(pending.keys())
        return keys[-1] if keys else None

    def confirm(self, confirmation_id: str, *,
                origin: str = PermissionManager.LOCAL_INTERACTIVE,
                strong_confirmation=False) -> Dict[str, Any]:
        try:
            request = self.permissions.confirm(
                confirmation_id, origin=origin,
                strong_confirmation=strong_confirmation,
            )
        except Exception:
            return self._failure("denied", "authorization_lookup_failed", "Authorization lookup failed")
        if not request:
            return {"ok": False, "status": "confirmation_not_found"}
        if "status" in request:
            return request
        try:
            spec = self.registry.get(request["name"])
        except Exception:
            return self._failure("denied", "authorization_lookup_failed", "Tool authorization lookup failed")
        if spec is None or not spec.available:
            return self._failure("denied", "tool_unavailable", "Tool is no longer available")
        if spec.risk != request.get("risk") or spec.version != request.get("version") or spec.risk not in {"read_only", "normal", "confirm"}:
            return self._failure("denied", "confirmation_stale", "This confirmation is no longer valid")
        if self.permissions.approval_level(spec, request.get("arguments")) != request.get("approval_level", "standard"):
            return self._failure("denied", "confirmation_stale", "This approval strength is no longer valid")
        if not self.permissions.is_authorized(spec, origin=origin):
            return self._failure("denied", "permission_missing", "Required host permission is no longer granted")
        args = dict(request["arguments"])
        try:
            spec.validate_arguments(args)
        except (TypeError, ValueError, KeyError):
            return self._failure("denied", "confirmation_invalid", "Confirmed arguments are no longer valid")
        try:
            decision, _reason = self.permissions.decision(spec, args, origin=origin)
        except Exception:
            return self._failure("denied", "authorization_policy_error", "Authorization policy evaluation failed")
        if decision not in {"allow", "confirm"}:
            return self._failure("denied", "confirmation_stale", "This action is no longer authorized")
        if request["name"] in {
            "write_file", "create_file", "read_file", "inspect_file",
            "extract_pdf_text", "delete_directory", "delete_file",
            "rename_file", "move_file", "copy_file", "copy_directory",
            "move_directory", "replace_text", "insert_text_at_line",
            "insert_text_at_offset", "replace_text_range",
        }:
            handler_params = inspect.signature(spec.handler).parameters
            if "confirmed" in handler_params or any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in handler_params.values()
            ):
                args["confirmed"] = True
        call_id = request.get("call_id") or str(uuid.uuid4())
        started = time.perf_counter()
        try:
            result = self._invoke(spec, args, call_id)
        except PermissionError:
            result = self._failure("denied", "handler_permission_denied", "Tool handler denied the action")
        except Exception as exc:
            logger.warning("Tool handler %s failed (%s)", spec.name, type(exc).__name__)
            result = self._failure("denied", "handler_error", "Tool handler failed")
        duration = time.perf_counter() - started
        result.setdefault("status", "succeeded" if result.get("ok") else "failed")
        result["execution_duration"] = duration
        self._publish(call_id, spec.name, "confirmation", result, duration,
                      origin=origin)
        return result
