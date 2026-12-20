import threading
import time
from types import SimpleNamespace

import pytest

from app.core.events import EventBus, EventType
from app.tools.base import ToolRegistry, ToolSpec
from app.tools.contracts import ToolCall
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager
from app.tools.provider_normalization import normalize_tool_call


def make_spec(name="inspect", *, risk="read_only", handler=None, domain="test", **kwargs):
    return ToolSpec(
        name=name, description="fixture handler",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": [], "additionalProperties": False,
        },
        handler=handler or (lambda **_args: {"value": "ok"}),
        domain=domain, risk=risk, **kwargs,
    )


def test_registry_registration_lookup_lifecycle_and_authorized_exposure():
    registry = ToolRegistry()
    registry.register(make_spec("visible"))
    registry.register(make_spec("scoped", permissions=("files.read",)))
    registry.register(make_spec("blocked", risk="blocked"))
    permissions = PermissionManager(granted_permissions=())
    orchestrator = ToolOrchestrator(registry, permission_manager=permissions,
                                    event_bus_instance=EventBus())

    assert registry.get("visible") is not None
    assert {row["function"]["name"] for row in orchestrator.authorized_schemas()} == {"visible"}
    assert registry.set_available("visible", False, "dependency missing")
    assert not registry.get("visible").available
    assert orchestrator.execute("visible")["status"] == "unavailable"
    assert registry.unregister("visible")
    assert registry.get("visible") is None
    assert registry.descriptors()[0]["version"] == "1.0.0"


def test_schema_rejects_nested_unknown_fields_and_boolean_as_integer():
    registry = ToolRegistry()
    spec = ToolSpec(
        "strict", "strict fixture",
        {"type": "object", "properties": {
            "count": {"type": "integer"},
            "nested": {"type": "object", "properties": {"name": {"type": "string"}},
                       "additionalProperties": False},
        }, "required": ["count"], "additionalProperties": False},
        lambda **_args: {"ok": True}, domain="test", risk="read_only",
    )
    registry.register(spec)
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    assert executor.execute("strict", {"count": True})["error_code"] == "invalid_arguments"
    assert executor.execute("strict", {"count": 1, "extra": 2})["error_code"] == "invalid_arguments"
    assert executor.execute("strict", {"count": 1, "nested": {"name": "x", "extra": 1}})["error_code"] == "invalid_arguments"


def test_dispatch_preserves_confirmation_reference_for_model_feedback():
    registry = ToolRegistry()
    registry.register(make_spec("needs_approval", risk="normal"))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.dispatch(ToolCall("approval-call", "needs_approval", {}, "ollama"))
    assert result.status == "confirmation_required"
    assert result.metadata["confirmation_id"]
    assert result.metadata["confirmation_command"] == f"confirm {result.metadata['confirmation_id']}"


def test_normal_and_fast_route_share_confirmation_policy_and_plan_stops():
    calls = []
    registry = ToolRegistry()
    registry.register(ToolSpec(
        "open_application", "open fixture",
        {"type": "object", "properties": {"app_name": {"type": "string"}},
         "required": ["app_name"], "additionalProperties": False},
        lambda **args: calls.append(args) or {"ok": True},
        domain="applications", risk="normal",
    ))
    bus = EventBus()
    events = []
    bus.subscribe(EventType.TOOL_EXECUTION, events.append)
    executor = ToolOrchestrator(registry, event_bus_instance=bus)

    direct = executor.execute("open_application", {"app_name": "editor"})
    fast = executor.fast_route("open notepad")
    planned = executor.execute_plan([
        ToolCall("plan-1", "open_application", {"app_name": "first"}, "planner"),
        ToolCall("plan-2", "open_application", {"app_name": "second"}, "planner"),
    ])
    assert direct["status"] == fast["status"] == "confirmation_required"
    assert planned[0].status == "confirmation_required"
    assert planned[1].status == "not_executed"
    assert calls == []
    assert all("arguments" not in event.data for event in events)
    assert events[0].data["status"] == "confirmation_required"

    confirmed = executor.confirm(direct["confirmation_id"])
    assert confirmed["ok"] is True
    assert calls == [{"app_name": "editor"}]
    rejected = executor.execute("open_application", {"app_name": "discard"})
    assert executor.fast_route(f"reject {rejected['confirmation_id']}")["status"] == "confirmation_rejected"
    assert calls == [{"app_name": "editor"}]


def test_model_cannot_self_confirm_and_missing_permission_denies():
    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("sensitive", risk="normal", permissions=("files.write",),
                                handler=lambda **_args: calls.append(True) or {"ok": True}))
    registry.register(make_spec("confirm_action", risk="blocked"))
    executor = ToolOrchestrator(registry, permission_manager=PermissionManager(),
                                event_bus_instance=EventBus())
    result = executor.execute("sensitive", {"value": "x"})
    assert result["error_code"] == "permission_missing"
    assert executor.execute("confirm_action", {"value": "fake-token"})["status"] == "denied"
    assert calls == []


def test_provider_shapes_normalize_and_malformed_calls_do_not_execute():
    registry = ToolRegistry()
    calls = []
    registry.register(make_spec("echo", handler=lambda value="": calls.append(value) or {"value": value}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    shapes = [
        ({"id": "o", "function": {"name": "echo", "arguments": '{"value":"ollama"}'}}, "ollama"),
        ({"id": "g", "function": {"name": "echo", "arguments": {"value": "groq"}}}, "groq"),
        ({"id": "m", "functionCall": {"name": "echo", "args": {"value": "gemini"}}}, "gemini"),
    ]
    for payload, provider in shapes:
        result = executor.dispatch(normalize_tool_call(payload, provider))
        assert result.success
        assert result.metadata["provider"] == provider
        assert result.output["value"] == provider
    malformed = normalize_tool_call(
        {"id": "bad", "function": {"name": "echo", "arguments": "not-json"}}, "ollama"
    )
    rejected = executor.dispatch(malformed)
    assert rejected.status == "denied"
    assert calls == ["ollama", "groq", "gemini"]


def test_online_provider_response_uses_central_executor(monkeypatch):
    from llm.online_client import OnlineLLMClient

    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("echo", handler=lambda value="": calls.append(value) or {"value": value}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    client = OnlineLLMClient()
    monkeypatch.setattr(client, "_provider_order", lambda _prompt_length: ["groq"])
    responses = iter([
        ("", [{"id": "online-1", "function": {
            "name": "echo", "arguments": '{"value":"central"}',
        }}]),
        ("complete", []),
    ])
    monkeypatch.setattr(client, "_groq_request", lambda *_args, **_kwargs: next(responses))
    output = "".join(client.generate_stream(
        [{"role": "user", "content": "echo"}],
        tools=[], tool_orchestrator=executor, provider="groq",
    ))
    assert output == "complete"
    assert calls == ["central"]

    with pytest.raises(ValueError, match="Custom tool callbacks are disabled"):
        list(client.generate_stream([], tool_executor=lambda _call: None, provider="groq"))


def test_ollama_native_response_uses_central_executor(monkeypatch):
    import json
    from types import SimpleNamespace
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("echo", handler=lambda value="": calls.append(value) or {"value": value}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    monkeypatch.setattr(llm_module, "orchestrator", executor)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _query: executor.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_args, **_kwargs: None,
    ))
    responses = iter([
        [{"message": {"tool_calls": [{"id": "local-1", "function": {
            "name": "echo", "arguments": '{"value":"local"}',
        }}]}, "done": True}],
        [{"message": {"content": "complete"}, "done": True}],
    ])

    class FakeResponse:
        def __init__(self, items):
            self.items = items
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False
        def __iter__(self):
            return iter(json.dumps(item).encode("utf-8") for item in self.items)

    monkeypatch.setattr(llm_module.urllib.request, "urlopen",
                        lambda *_args, **_kwargs: FakeResponse(next(responses)))
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda *_args, **_kwargs: [
        {"role": "user", "content": "echo"},
    ])
    result = "".join(client._generate_stream([{"role": "user", "content": "echo"}]))
    assert result == "complete"
    assert calls == ["local"]


def test_ollama_returns_tool_observations_for_bounded_next_model_turn(monkeypatch):
    import json
    from types import SimpleNamespace
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    observed = []
    registry = ToolRegistry()
    registry.register(make_spec("observe", handler=lambda: {"value": "from first tool"}))
    registry.register(make_spec("consume", handler=lambda value: observed.append(value) or {"read": value}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    monkeypatch.setattr(llm_module, "orchestrator", executor)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _query: executor.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_args, **_kwargs: None,
    ))
    responses = iter([
        [{"message": {"tool_calls": [{"id": "1", "function": {
            "name": "observe", "arguments": "{}"}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "2", "function": {
            "name": "consume", "arguments": '{"value":"from first tool"}'}}]}, "done": True}],
        [{"message": {"content": "Verified from the observation."}, "done": True}],
    ])
    payloads = []

    class FakeResponse:
        def __init__(self, items): self.items = items
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def __iter__(self): return iter(json.dumps(item).encode() for item in self.items)

    def fake_urlopen(request, **_kwargs):
        payloads.append(json.loads(request.data))
        return FakeResponse(next(responses))

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", fake_urlopen)
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda *_args, **_kwargs: [
        {"role": "system", "content": "fixture system"},
        {"role": "user", "content": "observe then use the result"}])
    result = "".join(client._generate_stream([{"role": "user", "content": "observe then use the result"}]))
    assert result == "Verified from the observation."
    assert observed == ["from first tool"]
    assert all(payload["tools"] for payload in payloads)
    assert any(message.get("role") == "tool" for message in payloads[1]["messages"])
    assert any("continue the user's explicit request" in message.get("content", "")
               for message in payloads[1]["messages"] if message.get("role") == "system")
    assert any("matching locators returned by browser_inspect_elements" in message.get("content", "")
               for message in payloads[1]["messages"] if message.get("role") == "system")
    assert any("Filling a field does not submit a form" in message.get("content", "")
               for message in payloads[1]["messages"] if message.get("role") == "system")


def test_ollama_reuses_failed_duplicate_result_without_repeating_or_mismatching_call_id(monkeypatch):
    import json
    from types import SimpleNamespace
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    executions = []
    state = {"version": 1}
    registry = ToolRegistry()
    registry.register(make_spec("fails_once", handler=lambda: executions.append(state["version"]) or {
        "ok": False, "error": f"expected failure v{state['version']}"}))
    registry.register(make_spec("read_state", handler=lambda: {"ok": True, "version": state["version"]}))
    registry.register(make_spec("mutate_state", handler=lambda: state.update(version=2) or {"ok": True, "version": 2}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    monkeypatch.setattr(llm_module, "orchestrator", executor)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _query: executor.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_args, **_kwargs: None))
    responses = iter([
        [{"message": {"tool_calls": [
            {"id": "call-1a", "function": {"name": "fails_once", "arguments": "{}"}},
            {"id": "call-1b", "function": {"name": "fails_once", "arguments": "{}"}},
            {"id": "call-r1", "function": {"name": "read_state", "arguments": "{}"}},
        ]}, "done": True}],
        [{"message": {"tool_calls": [
            {"id": "call-mutate", "function": {"name": "mutate_state", "arguments": "{}"}},
        ]}, "done": True}],
        [{"message": {"tool_calls": [
            {"id": "call-2", "function": {"name": "fails_once", "arguments": "{}"}},
            {"id": "call-r2", "function": {"name": "read_state", "arguments": "{}"}},
        ]}, "done": True}],
        [{"message": {"content": "The operation failed."}, "done": True}],
    ])
    payloads = []
    class Response:
        def __init__(self, items): self.items = items
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def __iter__(self): return iter(json.dumps(item).encode() for item in self.items)
    def open_request(request, **_kwargs):
        payloads.append(json.loads(request.data))
        return Response(next(responses))
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", open_request)
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda *_args, **_kwargs: [
        {"role": "user", "content": "run the tool"}])
    result = "".join(client._generate_stream([{"role": "user", "content": "run the tool"}]))
    tool_messages = [m for m in payloads[3]["messages"] if m.get("role") == "tool"]
    assert result == "The operation failed."
    # Deduplicates within round 1 batch, then re-executes cleanly after state mutation in round 3.
    assert executions == [1, 2]
    assert [m["tool_call_id"] for m in tool_messages] == [
        "call-1a", "call-1b", "call-r1", "call-mutate", "call-2", "call-r2"
    ]
    assert '"success": false' in tool_messages[0]["content"]
    assert '"success": false' in tool_messages[1]["content"]
    assert '"version": 1' in tool_messages[2]["content"]
    assert "expected failure v2" in tool_messages[4]["content"]
    assert '"version": 2' in tool_messages[5]["content"]


def test_ollama_tool_call_loop_stops_at_five_rounds(monkeypatch):
    import json
    from types import SimpleNamespace
    import app.llm.client as llm_module
    from app.llm.client import MAX_TOOL_ROUNDS, OllamaClient

    executions, payloads = [], []
    registry = ToolRegistry()
    registry.register(make_spec("repeat", handler=lambda: executions.append(1) or {"ok": True}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    monkeypatch.setattr(llm_module, "orchestrator", executor)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _query: executor.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_args, **_kwargs: None))
    class Response:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def __iter__(self): return iter([json.dumps({"message": {"tool_calls": [{
            "id": f"call-{len(payloads)}", "function": {"name": "repeat", "arguments": "{}"}}]},
            "done": True}).encode()])
    def open_request(request, **_kwargs):
        payloads.append(json.loads(request.data))
        return Response()
    monkeypatch.setattr(llm_module.urllib.request, "urlopen", open_request)
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda *_args, **_kwargs: [
        {"role": "user", "content": "repeat"}])
    result = "".join(client._generate_stream([{"role": "user", "content": "repeat"}]))
    assert MAX_TOOL_ROUNDS == 12
    assert len(payloads) == 12
    assert len(executions) == 12
    assert "tool-call limit" in result


def test_controlled_json_fallback_uses_same_authorization_gate():
    from app.tools.structured_fallback import dispatch_structured_fallback

    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("read", domain="system", handler=lambda **_args: calls.append("read") or {"value": "ok"}))
    registry.register(make_spec("write", risk="normal", handler=lambda **_args: calls.append("write") or {"ok": True}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    tools = executor.authorized_schemas()

    read = dispatch_structured_fallback(
        '{"tool":"read","arguments":{}}', tools, executor,
    )
    write = dispatch_structured_fallback(
        '{"tool":"write","arguments":{}}', tools, executor,
    )
    unknown = dispatch_structured_fallback(
        '{"tool":"unlisted","arguments":{}}', tools, executor,
    )
    malformed = dispatch_structured_fallback(
        '{"tool":"read","tool":"write","arguments":{}}', tools, executor,
    )
    assert read.success and read.output["value"] == "ok"
    assert write.status == "confirmation_required"
    assert unknown.error_code == "tool_not_authorized"
    assert malformed.error_code == "invalid_fallback_response"
    assert calls == ["read"]


def test_ollama_structured_fallback_is_explicit_and_uses_registered_schemas(monkeypatch):
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    calls = []
    registry = ToolRegistry()
    registry.register(make_spec("read", domain="system", handler=lambda **_args: calls.append("read") or {"value": "ok"}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    monkeypatch.setattr(llm_module, "orchestrator", executor)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda query: executor.authorized_schemas(query))
    client = OllamaClient(edith=None)
    captured = {}
    def generate_for_task(messages, task, memory_context=""):
        captured.update({"messages": messages, "task": task, "memory_context": memory_context})
        return '{"tool":"read","arguments":{}}'
    monkeypatch.setattr(client, "generate_for_task", generate_for_task)

    result = client.dispatch_tool_call_fallback(
        [{"role": "user", "content": "inspect"}], "inspect",
    )
    assert result.success and result.output["value"] == "ok"
    assert captured["task"] == "tool_call_fallback"
    assert "AUTHORIZED TOOLS" in captured["messages"][-1]["content"]
    assert calls == ["read"]


def test_output_is_validated_bounded_and_control_characters_removed():
    registry = ToolRegistry()
    registry.register(make_spec("large", handler=lambda **_args: {"value": "x" * 40}, max_output_bytes=20))
    registry.register(make_spec("controls", handler=lambda **_args: {"value": "safe\x1b[31m"}))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    assert executor.execute("large")["error_code"] == "output_too_large"
    assert executor.execute("controls")["value"] == "safe[31m"


def test_timeout_is_cooperative_and_invalid_timeout_configuration_rejected():
    registry = ToolRegistry()
    observed = threading.Event()

    def slow(cancellation_event):
        observed.set()
        cancellation_event.wait(1)
        return {"cancelled": cancellation_event.is_set()}

    registry.register(make_spec("slow", handler=slow, timeout_seconds=0.01))
    executor = ToolOrchestrator(registry, event_bus_instance=EventBus())
    result = executor.execute("slow")
    assert result["status"] == "timeout"
    assert observed.wait(0.2)
    assert executor.cancel("missing-call") is False

    with pytest.raises(ValueError, match="finite, positive"):
        registry.register(make_spec("bad_timeout", handler=slow, timeout_seconds=float("inf")))
    with pytest.raises(ValueError, match="at most"):
        registry.register(make_spec("long_timeout", handler=slow, timeout_seconds=301))
    with pytest.raises(ValueError, match="cooperative cancellation event"):
        registry.register(make_spec("noncooperative", handler=lambda **_kwargs: {"ok": True}, timeout_seconds=1))


def test_execution_can_be_cancelled_by_call_id():
    registry = ToolRegistry()
    started = threading.Event()

    def cancellable(cancellation_event):
        started.set()
        cancellation_event.wait(1)
        return {"done": True}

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
