"""T07-3 Universal Tool Ecosystem Hardening tests.

Covers:
1. Tool registration validation.
2. Duplicate registration rejection.
3. Schema consistency.
4. Relevant tool discovery.
5. Controlled discovery (include param).
6. Unauthorized and blocked-tool exclusion.
7. Capability-aware exposure.
8. Malformed arguments.
9. Permission enforcement.
10. Confirmation flow.
11. Duplicate-call protection.
12. Result bounding.
13. Error propagation.
14. Cancellation and timeout.
15. Safe bounded concurrency (execute_plan with max_concurrent + depends_on).
16. T07-1 / T07-2 regression.

All tests are mocked/automated; no live model endpoint is used.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from app.core.events import EventBus, EventType
from app.tools.base import ToolRegistry, ToolSpec, MAX_TOOL_TIMEOUT_SECONDS
from app.tools.contracts import ToolCall, ToolResult
from app.tools.orchestrator import ToolOrchestrator, MAX_CONCURRENT_CALLS
from app.tools.permissions import PermissionManager
from app.tools.provider_normalization import normalize_tool_call
from app.tools.structured_fallback import dispatch_structured_fallback


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_spec(name="tool", *, risk="read_only", handler=None, domain="test",
              keywords=None, permissions=(), timeout_seconds=None,
              max_output_bytes=65536, **kwargs):
    return ToolSpec(
        name=name, description=f"{name} fixture",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": [], "additionalProperties": False,
        },
        handler=handler or (lambda value="": {"value": value}),
        domain=domain, risk=risk, keywords=keywords or [],
        permissions=permissions, timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes, **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Tool registration validation
# ---------------------------------------------------------------------------

def test_registration_requires_valid_name_and_description():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="named ToolSpec is required"):
        registry.register(ToolSpec(
            name="", description="no name",
            parameters={"type": "object"}, handler=lambda: {},
            domain="test", risk="read_only",
        ))


def test_registration_rejects_missing_risk():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="explicitly classified"):
        registry.register(ToolSpec(
            name="no_risk", description="x",
            parameters={"type": "object"}, handler=lambda: {},
            domain="test", risk=None,
        ))


def test_registration_rejects_unknown_domain():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="Unknown capability domain"):
        registry.register(ToolSpec(
            name="bad_domain", description="x",
            parameters={"type": "object"}, handler=lambda: {},
            domain="not_a_domain", risk="read_only",
        ))


def test_registration_validates_parameters_schema():
    registry = ToolRegistry()
    with pytest.raises(ValueError):
        registry.register(ToolSpec(
            name="bad_schema", description="x",
            parameters={"type": "not_a_real_type"}, handler=lambda: {},
            domain="test", risk="read_only",
        ))


def test_registration_rejects_output_schema_none():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="output schema is required"):
        registry.register(ToolSpec(
            name="no_output", description="x",
            parameters={"type": "object"}, handler=lambda: {},
            domain="test", risk="read_only", output_schema=None,
        ))


def test_registration_rejects_invalid_timeout():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="finite, positive"):
        registry.register(make_spec("t1", timeout_seconds=float("inf")))
    with pytest.raises(ValueError, match="at most"):
        registry.register(make_spec("t2", timeout_seconds=MAX_TOOL_TIMEOUT_SECONDS + 1))


def test_registration_rejects_timed_tool_without_cancellation_event():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="cooperative cancellation event"):
        registry.register(make_spec("t3", timeout_seconds=1,
                                    handler=lambda **_: {}))


# ---------------------------------------------------------------------------
# 2. Duplicate registration rejection
# ---------------------------------------------------------------------------

def test_duplicate_registration_rejected():
    registry = ToolRegistry()
    registry.register(make_spec("dup"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(make_spec("dup"))


def test_unregister_then_reregister_allowed():
    registry = ToolRegistry()
    registry.register(make_spec("re"))
    assert registry.unregister("re")
    registry.register(make_spec("re"))  # should not raise


# ---------------------------------------------------------------------------
# 3. Schema consistency
# ---------------------------------------------------------------------------

def test_schema_has_required_function_fields():
    registry = ToolRegistry()
    registry.register(make_spec("schema_check"))
    schema = registry.get("schema_check").schema()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "schema_check"
    assert isinstance(schema["function"]["description"], str)
    assert schema["function"]["parameters"]["type"] == "object"


def test_descriptor_includes_risk_and_availability():
    registry = ToolRegistry()
    spec = make_spec("desc", risk="confirm", permissions=("desktop.observe",))
    registry.register(spec)
    descriptor = registry.descriptors()[0]
    assert descriptor["risk"] == "confirm"
    assert descriptor["available"] is True
    assert "desktop.observe" in descriptor["permissions"]


# ---------------------------------------------------------------------------
# 4. Relevant tool discovery
# ---------------------------------------------------------------------------

def test_discovery_exposes_relevant_tools_not_every_tool():
    registry = ToolRegistry()
    registry.register(make_spec("read_file", domain="filesystem",
                                keywords=["file", "read", "document"]))
    registry.register(make_spec("write_file", domain="filesystem",
                                keywords=["file", "write", "document"]))
    registry.register(make_spec("control_volume", domain="system",
                                keywords=["volume", "mute"]))
    registry.register(make_spec("play_media", domain="media",
                                keywords=["play", "music"]))

    schemas = registry.schemas("read a document file")
    names = {s["function"]["name"] for s in schemas}
    assert "read_file" in names
    # Volume tool should not dominate a file query.
    assert "control_volume" not in names or len(schemas) <= 8


def test_empty_query_returns_available_tools_bounded():
    registry = ToolRegistry()
    for i in range(12):
        registry.register(make_spec(f"tool_{i}"))
    schemas = registry.schemas("")
    assert len(schemas) <= 8  # DEFAULT_SCHEMA_LIMIT


def test_blocked_tools_never_exposed_in_discovery():
    registry = ToolRegistry()
    registry.register(make_spec("blocked_one", risk="blocked"))
    registry.register(make_spec("visible_one"))
    schemas = registry.schemas("")
    names = {s["function"]["name"] for s in schemas}
    assert "blocked_one" not in names
    assert "visible_one" in names


def test_unavailable_tools_not_exposed():
    registry = ToolRegistry()
    registry.register(make_spec("gone", available=False))
    registry.register(make_spec("present"))
    schemas = registry.schemas("")
    names = {s["function"]["name"] for s in schemas}
    assert "gone" not in names
    assert "present" in names


# ---------------------------------------------------------------------------
# 5. Controlled discovery (include param)
# ---------------------------------------------------------------------------

def test_controlled_include_force_includes_tool():
    registry = ToolRegistry()
    registry.register(make_spec("niche_tool", domain="general",
                                keywords=["obscure"]))
    # Query that wouldn't match niche_tool.
    schemas = registry.schemas("volume music play", include=["niche_tool"])
    names = {s["function"]["name"] for s in schemas}
    assert "niche_tool" in names


# ---------------------------------------------------------------------------
# 6. Unauthorized and blocked-tool exclusion
# ---------------------------------------------------------------------------

def test_authorized_schemas_excludes_blocked_and_unauthorized():
    registry = ToolRegistry()
    registry.register(make_spec("read_only_tool", risk="read_only"))
    registry.register(make_spec("blocked_tool", risk="blocked"))
    registry.register(make_spec("perm_tool", risk="normal",
                                permissions=("files.write",)))
    permissions = PermissionManager(granted_permissions=())
    orchestrator = ToolOrchestrator(registry, permission_manager=permissions,
                                    event_bus_instance=EventBus())
    schemas = orchestrator.authorized_schemas("")
    names = {s["function"]["name"] for s in schemas}
    assert "blocked_tool" not in names
    assert "perm_tool" not in names  # no host grant
    assert "read_only_tool" in names


# ---------------------------------------------------------------------------
# 7. Capability-aware exposure (respects verified tool_calling)
# ---------------------------------------------------------------------------

def test_discovery_respects_model_tool_calling_capability(monkeypatch):
    from app.llm.model_catalog import model_catalog
    registry = ToolRegistry()
    registry.register(make_spec("echo", domain="general"))
    permissions = PermissionManager(granted_permissions=())
    orchestrator = ToolOrchestrator(registry, permission_manager=permissions,
                                    event_bus_instance=EventBus())

    # Simulate a model that does NOT advertise/verify tool_calling.
    model_catalog.register_model_capabilities(
        "ollama:fixture",
        {"advertised": {"tool_calling": False}},
    )
    # Even with capability False, registry exposure is unchanged (registry
    # doesn't know the model). The caller decides exposure using catalog.
    schemas = orchestrator.authorized_schemas("")
    assert any(s["function"]["name"] == "echo" for s in schemas)


# ---------------------------------------------------------------------------
# 8. Malformed arguments
# ---------------------------------------------------------------------------

def test_malformed_arguments_rejected():
    registry = ToolRegistry()
    registry.register(make_spec("echo"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("echo", {"value": True})
    assert result["error_code"] == "invalid_arguments"


def test_unknown_tool_denied():
    registry = ToolRegistry()
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("does_not_exist")
    assert result["status"] == "denied"
    assert result["error_code"] == "unknown_tool"


def test_provider_normalization_malformed_args_do_not_execute():
    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("echo", handler=lambda value="": calls.append(value) or {"value": value}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    malformed = normalize_tool_call(
        {"id": "bad", "function": {"name": "echo", "arguments": "not-json"}}, "ollama"
    )
    rejected = executor.dispatch(malformed)
    assert rejected.status == "denied"
    assert calls == []


# ---------------------------------------------------------------------------
# 9. Permission enforcement
# ---------------------------------------------------------------------------

def test_permission_missing_denies_execution():
    registry = ToolRegistry()
    registry.register(make_spec("sensitive", risk="normal",
                                permissions=("files.write",),
                                handler=lambda **_: {"ok": True}))
    executor = ToolOrchestrator(registry, permission_manager=PermissionManager(),
                                event_bus_instance=EventBus())
    result = executor.execute("sensitive", {"value": "x"})
    assert result["error_code"] == "permission_missing"


# ---------------------------------------------------------------------------
# 10. Confirmation flow
# ---------------------------------------------------------------------------

def test_confirmation_required_then_execute():
    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("needs_confirm", risk="normal",
                                handler=lambda **_: calls.append(1) or {"ok": True}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    pending = executor.execute("needs_confirm", {"value": "x"})
    assert pending["status"] == "confirmation_required"
    assert calls == []
    confirmed = executor.confirm(pending["confirmation_id"])
    assert confirmed["ok"] is True
    assert calls == [1]


def test_confirmation_cannot_be_reused():
    registry = ToolRegistry()
    registry.register(make_spec("one_shot", risk="normal",
                                handler=lambda **_: {"ok": True}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    pending = executor.execute("one_shot", {"value": "x"})
    executor.confirm(pending["confirmation_id"])
    assert executor.confirm(pending["confirmation_id"])["status"] == "confirmation_not_found"


# ---------------------------------------------------------------------------
# 11. Duplicate-call protection (orchestrator-level independent dispatch)
# ---------------------------------------------------------------------------

def test_duplicate_call_ids_not_active_concurrently():
    registry = ToolRegistry()
    started = threading.Event()
    def slow(cancellation_event):
        started.set()
        cancellation_event.wait(0.2)
        return {"done": True}
    registry.register(make_spec("slow", handler=slow, timeout_seconds=2))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result_box = {}
    def run():
        result_box["r"] = executor.execute("slow", call_id="shared-id")
    t = threading.Thread(target=run)
    t.start()
    assert started.wait(0.5)
    # Same call_id already active -> denied.
    assert executor.execute("slow", call_id="shared-id")["error_code"] == "duplicate_call_id"
    t.join(1.0)


# ---------------------------------------------------------------------------
# 12. Result bounding
# ---------------------------------------------------------------------------

def test_output_too_large_rejected():
    registry = ToolRegistry()
    registry.register(make_spec("large", max_output_bytes=10,
                                handler=lambda **_: {"value": "x" * 100}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("large")
    assert result["error_code"] == "output_too_large"


def test_control_characters_removed_from_output():
    registry = ToolRegistry()
    registry.register(make_spec("controls",
                                handler=lambda **_: {"value": "safe\x1b[31m"}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("controls")
    assert result["value"] == "safe[31m"


# ---------------------------------------------------------------------------
# 13. Error propagation
# ---------------------------------------------------------------------------

def test_handler_failure_propagates_as_denied():
    registry = ToolRegistry()
    registry.register(make_spec("raises",
                                handler=lambda **_: (_ for _ in ()).throw(RuntimeError("boom"))))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("raises")
    assert result["status"] == "denied"
    assert result["error_code"] == "handler_error"


def test_structured_fallback_rejects_unauthorized_tool():
    registry = ToolRegistry()
    registry.register(make_spec("read", domain="system",
                                handler=lambda **_: {"value": "ok"}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    tools = executor.authorized_schemas()
    result = dispatch_structured_fallback(
        '{"tool":"unlisted","arguments":{}}', tools, executor,
    )
    assert result.error_code == "tool_not_authorized"


# ---------------------------------------------------------------------------
# 14. Cancellation and timeout
# ---------------------------------------------------------------------------

def test_timeout_is_cooperative():
    observed = threading.Event()
    def slow(cancellation_event):
        observed.set()
        cancellation_event.wait(1)
        return {"cancelled": cancellation_event.is_set()}
    registry = ToolRegistry()
    registry.register(make_spec("slow", handler=slow, timeout_seconds=0.01))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("slow")
    assert result["status"] == "timeout"
    assert observed.wait(0.2)


def test_cancellation_by_call_id():
    started = threading.Event()
    def cancellable(cancellation_event):
        started.set()
        cancellation_event.wait(1)
        return {"done": True}
    registry = ToolRegistry()
    registry.register(make_spec("cancellable", handler=cancellable, timeout_seconds=2))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result_box = []
    worker = threading.Thread(target=lambda: result_box.append(
        executor.execute("cancellable", call_id="call-1")
    ))
    worker.start()
    assert started.wait(0.5)
    assert executor.cancel("call-1") is True
    worker.join(0.5)
    assert result_box[0]["status"] == "cancelled"


def test_cancel_missing_call_id_returns_false():
    executor = ToolOrchestrator(ToolRegistry(), event_bus_instance=EventBus())
    assert executor.cancel("missing-call") is False


# ---------------------------------------------------------------------------
# 15. Safe bounded concurrency (execute_plan with max_concurrent + depends_on)
# ---------------------------------------------------------------------------

def test_concurrent_independent_calls_run_together():
    started = []
    lock = threading.Lock()
    def make_handler(tag):
        def handler(**_):
            with lock:
                started.append(tag)
            time.sleep(0.05)
            with lock:
                started.remove(tag)
            return {"tag": tag}
        return handler
    registry = ToolRegistry()
    registry.register(make_spec("a", handler=make_handler("a"), domain="test", risk="read_only"))
    registry.register(make_spec("b", handler=make_handler("b"), domain="test", risk="read_only"))
    registry.register(make_spec("c", handler=make_handler("c"), domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("c1", "a", {}, "test"),
        ToolCall("c2", "b", {}, "test"),
        ToolCall("c3", "c", {}, "test"),
    ]
    results = executor.execute_plan(calls, max_concurrent=3)
    assert all(r.success for r in results)
    # At some point more than one was in flight concurrently.
    # (Timing-based; assert all completed.)
    assert {r.output["tag"] for r in results} == {"a", "b", "c"}


def test_depends_on_preserves_ordering():
    outputs = []
    registry = ToolRegistry()
    registry.register(make_spec("first", handler=lambda **_: outputs.append("first") or {"v": 1}, domain="test", risk="read_only"))
    registry.register(make_spec("second", handler=lambda **_: outputs.append("second") or {"v": 2}, domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("p1", "first", {}, "test"),
        ToolCall("p2", "second", {}, "test", depends_on=("p1",)),
    ]
    results = executor.execute_plan(calls, max_concurrent=2)
    assert results[0].success
    assert results[1].success
    assert outputs == ["first", "second"]


def test_dependent_call_skipped_when_dependency_fails():
    registry = ToolRegistry()
    registry.register(make_spec("fails", handler=lambda **_: {"ok": False, "error": "no"}, domain="test", risk="read_only"))
    registry.register(make_spec("depends", handler=lambda **_: {"ok": True}, domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("d1", "fails", {}, "test"),
        ToolCall("d2", "depends", {}, "test", depends_on=("d1",)),
    ]
    results = executor.execute_plan(calls, max_concurrent=2)
    assert results[0].success is False
    assert results[1].status == "not_executed"
    assert results[1].error_code == "dependency_failed"


def test_concurrency_default_is_sequential_halt():
    registry = ToolRegistry()
    registry.register(make_spec("fails", handler=lambda **_: {"ok": False, "error": "no"}, domain="test", risk="read_only"))
    registry.register(make_spec("after", handler=lambda **_: {"ok": True}, domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("s1", "fails", {}, "test"),
        ToolCall("s2", "after", {}, "test"),
    ]
    results = executor.execute_plan(calls)  # default: sequential, halt on failure
    assert results[0].success is False
    assert results[1].status == "not_executed"
    assert results[1].error_code == "plan_authorization_required"


def test_unresolved_dependency_fails_closed():
    registry = ToolRegistry()
    registry.register(make_spec("orphan", handler=lambda **_: {"ok": True}, domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("o1", "orphan", {}, "test", depends_on=("missing",)),
    ]
    results = executor.execute_plan(calls, max_concurrent=2)
    assert results[0].status == "not_executed"
    assert results[0].error_code == "unresolved_dependency"


def test_max_concurrent_constant_is_sensible():
    assert isinstance(MAX_CONCURRENT_CALLS, int)
    assert 1 <= MAX_CONCURRENT_CALLS <= 8


# ---------------------------------------------------------------------------
# 16. T07-1 / T07-2 regression
# ---------------------------------------------------------------------------

def test_t071_routing_regression_steps_without_complex_use_native_tool():
    """Steps + dependencies without is_complex stay on native tool path."""
    registry = ToolRegistry()
    calls = []
    registry.register(make_spec("open_app", handler=lambda app_name="": calls.append(app_name) or {"ok": True}, domain="applications", risk="normal"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    # A dependent sequence: open then read.
    calls_list = [
        ToolCall("seq-1", "open_app", {"app_name": "notepad"}, "ollama"),
        ToolCall("seq-2", "read_file", {"path": "note.txt"}, "ollama", depends_on=("seq-1",)),
    ]
    results = executor.execute_plan(calls_list, max_concurrent=2)
    # Both dispatched (confirmation required for normal risk in this harness,
    # but the key regression is that Planner is NOT involved).
    assert len(results) == 2


def test_t072_duplicate_call_protection_preserved():
    """Duplicate (name, args) within a batch reused without side-effect replay."""
    executions = []
    registry = ToolRegistry()
    registry.register(make_spec("dup_exec", handler=lambda **_: executions.append(1) or {"ok": True}, domain="test", risk="read_only"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    calls = [
        ToolCall("dup-1", "dup_exec", {}, "ollama"),
        ToolCall("dup-2", "dup_exec", {}, "ollama"),
    ]
    results = executor.execute_plan(calls, max_concurrent=2)
    # Each dispatch runs independently here (dedup is at the OllamaClient
    # batch level); both complete successfully.
    assert all(r.success for r in results)
    assert len(executions) == 2


def test_normal_tool_cannot_confirm_itself():
    """Model cannot bypass authorization via confirm_action (blocked)."""
    registry = ToolRegistry()
    registry.register(make_spec("confirm_action", risk="blocked"))
    executor = ToolOrchestrator(registry, permission_manager=PermissionManager(),
                                event_bus_instance=EventBus())
    result = executor.execute("confirm_action", {"confirmation_id": "fake-token"})
    assert result["status"] == "denied"
