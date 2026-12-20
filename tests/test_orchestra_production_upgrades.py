"""Black-box acceptance & regression suite for R1–R5 production orchestra upgrades."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.events import EventBus
from app.environment.context import ContextAssembler
from app.environment.discovery import EnvironmentInventory, _SHARED_SLOW_LOCK, _SHARED_SLOW_STATE
from app.environment.request_understanding import RequestUnderstandingService
from app.integrations import IntegrationManager
from app.integrations.connector import IntegrationConnector
from app.tools.base import ToolRegistry, ToolSpec
from app.tools.mcp_bridge import MCPBridge
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager
from app.tools.registry import get_tool_schemas, registry as app_registry


def _schema(props=None, required=None):
    return {
        "type": "object",
        "properties": props or {},
        "required": required or [],
        "additionalProperties": False,
    }


def _build_chain_orchestrator(tmp_path: Path):
    """Build an isolated orchestrator for 6-step native tool chain testing."""
    from app.tools.filesystem import file_operations

    reg = ToolRegistry()
    reg.register(ToolSpec(
        "headless_search", "Headless web search",
        _schema({"query": {"type": "string"}}, ["query"]),
        lambda query="": {
            "ok": True,
            "query": query,
            "results": [{"title": "Py3.13", "url": "https://example.com/py313", "snippet": "JIT & free-threading"}],
            "count": 1,
            "headless": True,
        },
        domain="browser", risk="read_only",
    ))
    reg.register(ToolSpec(
        "fetch_webpage", "Fetch webpage text",
        _schema({"url": {"type": "string"}}, ["url"]),
        lambda url="": {
            "ok": True,
            "url": url,
            "title": "Python 3.13",
            "text": "Experimental free-threaded mode and JIT.",
            "truncated": False,
            "untrusted_page_data": True,
            "headless": True,
        },
        domain="browser", risk="read_only",
    ))
    reg.register(ToolSpec(
        "create_file", "Create file",
        _schema({"path": {"type": "string"}, "text": {"type": "string"}}, ["path"]),
        lambda path="", text="", confirmed=False: file_operations.create_file(path=path, text=text, confirmed=confirmed),
        domain="filesystem", risk="normal",
    ))
    reg.register(ToolSpec(
        "read_file", "Read file",
        _schema({"path": {"type": "string"}}, ["path"]),
        lambda path="", confirmed=False: file_operations.read_file(path=path, confirmed=confirmed),
        domain="filesystem", risk="read_only",
    ))
    reg.register(ToolSpec(
        "write_file", "Write or append file",
        _schema({"path": {"type": "string"}, "text": {"type": "string"}, "append": {"type": "boolean"}}, ["path", "text"]),
        lambda path="", text="", append=False, confirmed=False: file_operations.write_file(
            path=path, text=text, append=append, confirmed=confirmed
        ),
        domain="filesystem", risk="normal",
    ))
    reg.register(ToolSpec(
        "discover_tools", "Discover tools",
        _schema({"query": {"type": "string"}}, ["query"]),
        lambda query="": {"ok": True, "tools": [{"name": "extra_probe", "domain": "system", "description": "Extra probe"}], "count": 1},
        domain="system", risk="read_only",
    ))
    reg.register(ToolSpec(
        "extra_probe", "Extra discovered tool",
        _schema(),
        lambda: {"ok": True, "probed": True},
        domain="system", risk="read_only",
    ))
    orch = ToolOrchestrator(
        reg,
        permission_manager=PermissionManager.local_interactive(approved_roots=[tmp_path]),
        event_bus_instance=EventBus(),
    )
    return reg, orch


# ---------------------------------------------------------------------------
# R2: Multi-Step Native Tool Calling, Discovery & Latency Speedup
# ---------------------------------------------------------------------------

def test_r2_ollama_deep_six_step_chain_completes_without_prompts_or_stale_cache(monkeypatch, tmp_path):
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    _, orch = _build_chain_orchestrator(tmp_path)
    target_file = tmp_path / "summary.txt"

    monkeypatch.setattr(llm_module, "orchestrator", orch)
    monkeypatch.setattr(
        llm_module,
        "get_tool_schemas",
        lambda _q, include=None, **_kw: orch.authorized_schemas("", include=include, limit=24),
    )
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_a, **_kw: None,
    ))

    responses = iter([
        [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "headless_search", "arguments": json.dumps({"query": "python 3.13"})}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "c2", "function": {"name": "fetch_webpage", "arguments": json.dumps({"url": "https://example.com/py313"})}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "c3", "function": {"name": "create_file", "arguments": json.dumps({"path": str(target_file), "text": "v1"})}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "c4", "function": {"name": "read_file", "arguments": json.dumps({"path": str(target_file)})}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "c5", "function": {"name": "write_file", "arguments": json.dumps({"path": str(target_file), "text": " v2", "append": True})}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "c6", "function": {"name": "read_file", "arguments": json.dumps({"path": str(target_file)})}}]}, "done": True}],
        [{"message": {"content": "Research saved and verified: v1 v2."}, "done": True}],
    ])
    payloads = []

    class _Resp:
        def __init__(self, items):
            self.items = items
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def __iter__(self):
            return iter(json.dumps(item).encode("utf-8") for item in self.items)

    def _fake_urlopen(request, **_kw):
        payloads.append(json.loads(request.data))
        return _Resp(next(responses))

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", _fake_urlopen)
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda *_a, **_kw: [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "research python 3.13, save to file, update and verify"},
    ])

    output = "".join(client._generate_stream([{"role": "user", "content": "research python 3.13"}]))
    assert output == "Research saved and verified: v1 v2."
    assert len(payloads) == 7
    assert target_file.read_text(encoding="utf-8") == "v1 v2"

    tool_msgs = [m for m in payloads[-1]["messages"] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2", "c3", "c4", "c5", "c6"]
    assert '"text": "v1"' in tool_msgs[3]["content"]
    assert '"text": "v1 v2"' in tool_msgs[5]["content"]


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_r2_online_client_deep_chain_and_non_stale_sequential_reads(monkeypatch, tmp_path, provider):
    from llm.online_client import MAX_TOOL_ROUNDS, OnlineLLMClient

    assert MAX_TOOL_ROUNDS == 12
    _, orch = _build_chain_orchestrator(tmp_path)
    target_file = tmp_path / f"online_{provider}.txt"

    client = OnlineLLMClient()
    monkeypatch.setattr(client, "_provider_order", lambda _n=0: [provider])

    turns = iter([
        ("", [{"id": "" if provider == "gemini" else "g1", "function": {"name": "headless_search", "arguments": {"query": "py 3.13"}}}]),
        ("", [{"id": "g2", "function": {"name": "fetch_webpage", "arguments": {"url": "https://example.com/py313"}}}]),
        ("", [{"id": "g3", "function": {"name": "create_file", "arguments": {"path": str(target_file), "text": "alpha"}}}]),
        ("", [{"id": "g4", "function": {"name": "read_file", "arguments": {"path": str(target_file)}}}]),
        ("", [{"id": "g5", "function": {"name": "write_file", "arguments": {"path": str(target_file), "text": "+beta", "append": True}}}]),
        ("", [{"id": "g6", "function": {"name": "read_file", "arguments": {"path": str(target_file)}}}]),
        ("Online chain complete.", []),
    ])
    seen_messages = []

    def _fake_request(messages, *_args, **_kwargs):
        seen_messages.append(list(messages))
        return next(turns)

    if provider == "groq":
        monkeypatch.setattr(client, "_groq_request", _fake_request)
    else:
        monkeypatch.setattr(client, "_gemini_request", _fake_request)

    output = "".join(client.generate_stream(
        [{"role": "user", "content": "chain 6 steps"}],
        tools=orch.authorized_schemas("", limit=24),
        tool_orchestrator=orch,
        provider=provider,
    ))
    assert output == "Online chain complete."
    assert len(seen_messages) == 7
    assert target_file.read_text(encoding="utf-8") == "alpha+beta"

    tool_msgs = [m for m in seen_messages[-1] if m.get("role") == "tool"]
    assert len(tool_msgs) == 6
    assert all(m.get("tool_call_id") for m in tool_msgs)
    assert '"text": "alpha"' in tool_msgs[3]["content"]
    assert '"text": "alpha+beta"' in tool_msgs[5]["content"]


def test_r2_online_client_hits_limit_gracefully_without_raising(monkeypatch, tmp_path):
    from llm.online_client import OnlineLLMClient

    reg = ToolRegistry()
    calls = []
    reg.register(ToolSpec(
        "ping", "ping", _schema(), lambda: calls.append(1) or {"ok": True},
        domain="system", risk="read_only",
    ))
    orch = ToolOrchestrator(reg, event_bus_instance=EventBus())
    client = OnlineLLMClient()
    monkeypatch.setattr(client, "_provider_order", lambda _n=0: ["groq"])
    monkeypatch.setattr(
        client,
        "_groq_request",
        lambda *_a, **_kw: ("", [{"id": f"id-{len(calls)}", "function": {"name": "ping", "arguments": "{}"}}]),
    )
    output = "".join(client.generate_stream(
        [{"role": "user", "content": "loop"}],
        tools=orch.authorized_schemas(),
        tool_orchestrator=orch,
        provider="groq",
    ))
    assert len(calls) == 12
    assert "tool-call limit" in output


def test_r2_no_hardcoded_command_routing_for_natural_commands(monkeypatch):
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    reg = ToolRegistry()
    calls = []
    for name in ("set_volume", "list_available_models", "switch_model", "read_screen"):
        reg.register(ToolSpec(
            name, name,
            {"type": "object", "properties": {"percent": {"type": "integer"}, "target": {"type": "string"}}},
            lambda _n=name, **kw: calls.append((_n, kw)) or {"ok": True},
            domain="system", risk="read_only",
        ))
    orch = ToolOrchestrator(reg, event_bus_instance=EventBus())
    fast_route_calls = []
    orig_fast_route = orch.fast_route
    monkeypatch.setattr(orch, "fast_route", lambda q: fast_route_calls.append(q) or orig_fast_route(q))
    monkeypatch.setattr(llm_module, "orchestrator", orch)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _q: orch.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_a, **_kw: None,
    ))

    responses = iter([
        [{"message": {"tool_calls": [{"id": "s1", "function": {"name": "set_volume", "arguments": '{"percent": 50}'}}]}, "done": True}],
        [{"message": {"content": "Volume set via native tool call."}, "done": True}],
    ])

    class _Resp:
        def __init__(self, items):
            self.items = items
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def __iter__(self):
            return iter(json.dumps(item).encode("utf-8") for item in self.items)

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *_a, **_kw: _Resp(next(responses)))
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda msgs, *_a, **_kw: list(msgs))

    out = "".join(client._generate_stream([{"role": "user", "content": "set volume to 50"}]))
    assert out == "Volume set via native tool call."
    assert fast_route_calls == []
    assert calls == [("set_volume", {"percent": 50})]


def test_r2_discover_tools_merges_schemas_into_active_loop(monkeypatch, tmp_path):
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    _, orch = _build_chain_orchestrator(tmp_path)
    monkeypatch.setattr(llm_module, "orchestrator", orch)
    monkeypatch.setattr(
        llm_module,
        "get_tool_schemas",
        lambda _q, include=None, **_kw: orch.authorized_schemas("", include=include or ["discover_tools"], limit=4),
    )
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_a, **_kw: None,
    ))

    responses = iter([
        [{"message": {"tool_calls": [{"id": "d1", "function": {"name": "discover_tools", "arguments": '{"query": "probe"}'}}]}, "done": True}],
        [{"message": {"tool_calls": [{"id": "d2", "function": {"name": "extra_probe", "arguments": "{}"}}]}, "done": True}],
        [{"message": {"content": "Probed."}, "done": True}],
    ])
    payloads = []

    class _Resp:
        def __init__(self, items):
            self.items = items
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def __iter__(self):
            return iter(json.dumps(item).encode("utf-8") for item in self.items)

    def _fake_urlopen(request, **_kw):
        payloads.append(json.loads(request.data))
        return _Resp(next(responses))

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", _fake_urlopen)
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda msgs, *_a, **_kw: list(msgs))

    out = "".join(client._generate_stream([{"role": "user", "content": "discover and run extra probe"}]))
    assert out == "Probed."
    round2_names = {t["function"]["name"] for t in payloads[1]["tools"]}
    assert "extra_probe" in round2_names


def test_r2_get_tool_schemas_multi_domain_balanced_exposure():
    query = "open chrome search youtube read page summarize and save file"
    schemas = get_tool_schemas(query)
    names = {s["function"]["name"] for s in schemas}
    domains = {app_registry.get(n).domain for n in names if app_registry.get(n)}

    assert len(schemas) > 8
    assert len(schemas) <= 24
    assert "browser" in domains
    assert "filesystem" in domains
    assert domains & {"applications", "desktop", "system"}

    # Backward-compat: ToolRegistry.schemas() default limit remains 8
    assert len(app_registry.schemas(query)) <= 8


def test_r2_environment_inventory_cold_start_under_250ms(monkeypatch):
    import app.environment.discovery as discovery

    with _SHARED_SLOW_LOCK:
        _SHARED_SLOW_STATE.update({
            "sections": {}, "status": {}, "refreshed": 0.0, "cwd": None, "warming": False,
        })

    def slow_apps():
        time.sleep(1.0)
        return {"applications": [], "packaged_applications": [], "sources": {}}

    monkeypatch.setattr(discovery, "_applications", slow_apps)
    monkeypatch.setattr(discovery, "_probe_gpus", lambda: [])

    inv = EnvironmentInventory(ttl_seconds=10.0)
    started = time.perf_counter()
    snap = inv.snapshot()
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert elapsed_ms < 250.0, f"Cold snapshot took {elapsed_ms:.1f}ms (expected <250ms)"
    assert snap.source_status.get("system") == "available"
    assert snap.source_status.get("windows") == "available"
    assert snap.source_status.get("chrome") == "available"
    assert snap.source_status.get("applications") in {"warming", "available"}


@pytest.mark.parametrize("query,expected_kind,expected_key", [
    ("open chrome and switch tab", "browser", "chrome"),
    ("what is on my screen right now", "screen", "windows"),
    ("list files on D drive", "files", "disks"),
])
def test_r2_request_understanding_and_context_assembler(query, expected_kind, expected_key):
    from app.environment.discovery import EnvironmentSnapshot

    parsed = RequestUnderstandingService().understand(query)
    assert parsed.context_kind == expected_kind
    snap = EnvironmentSnapshot("now", {
        "system": {"disks": [{"mount": "D:\\", "free_gb": 100.0}]},
        "windows": [{"title": "Google Chrome", "foreground": True}],
        "chrome": {"running": True, "cdp_connected": False, "tabs": []},
        "workspace": {"path": "d:\\Edith", "entries": ["app"]},
    })
    ctx = ContextAssembler().assemble(parsed, snap)
    assert expected_key in ctx


# ---------------------------------------------------------------------------
# R3: Laptop Control, Live Context & Screen Scanning
# ---------------------------------------------------------------------------

def test_r3_drive_path_normalization_and_d_drive_listing():
    from app.tools.filesystem.file_operations import normalize_drive_path
    from app.tools.registry import orchestrator as app_orchestrator

    assert normalize_drive_path("D:") == "D:\\"
    assert normalize_drive_path("d drive") == "D:\\"
    assert normalize_drive_path(r"C:\Program Files\App\test.txt") == r"C:\Program Files\App\test.txt"
    assert normalize_drive_path(r"D:\notes\d:sample.txt") == r"D:\notes\d:sample.txt"
    assert PermissionManager._resolve_path("D:") == Path("D:\\").resolve()

    if Path("D:\\").exists():
        res_bare = app_orchestrator.execute("list_folder", {"path": "D:"})
        res_slash = app_orchestrator.execute("list_folder", {"path": "D:\\"})
        assert res_bare["ok"] is True
        assert res_slash["ok"] is True
        # Write outside approved roots on D:\ must still require confirmation.
        unconfirmed = app_orchestrator.execute("write_file", {
            "path": "D:\\_vesper_unapproved_probe_should_not_exist.txt",
            "text": "blocked",
        })
        assert unconfirmed["status"] == "confirmation_required"


def test_r3_file_crud_rename_move_delete_via_orchestrator(tmp_path):
    from app.tools.registry import orchestrator as app_orchestrator

    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir(exist_ok=True)
    try:
        local_orch = ToolOrchestrator(
            app_registry,
            permission_manager=PermissionManager.local_interactive(approved_roots=[tmp_path]),
            event_bus_instance=EventBus(),
        )
        file_a = tmp_path / "alpha.txt"
        subdir = tmp_path / "sub"
        subdir.mkdir()

        assert local_orch.execute("create_file", {"path": str(file_a), "text": "hello"})["ok"] is True
        assert local_orch.execute("read_file", {"path": str(file_a)})["text"] == "hello"
        assert local_orch.execute("write_file", {"path": str(file_a), "text": " world", "append": True})["ok"] is True
        assert local_orch.execute("read_file", {"path": str(file_a)})["text"] == "hello world"

        renamed = local_orch.execute("rename_file", {"source": str(file_a), "new_name": "beta.txt"})
        assert renamed["ok"] is True
        file_b = tmp_path / "beta.txt"
        assert file_b.exists() and not file_a.exists()

        moved = local_orch.execute("move_file", {"source": str(file_b), "destination": str(subdir)})
        assert moved["ok"] is True
        file_c = subdir / "beta.txt"
        assert file_c.exists() and not file_b.exists()

        pending_del = local_orch.execute("delete_file", {"path": str(file_c)})
        assert pending_del["status"] == "confirmation_required"
        assert file_c.exists()
        assert local_orch.confirm(pending_del["confirmation_id"])["ok"] is True
        assert not file_c.exists()

        # Outside approved roots still requires confirmation.
        outside_file = outside / "secret.txt"
        assert local_orch.execute("write_file", {"path": str(outside_file), "text": "x"})["status"] == "confirmation_required"
        assert app_orchestrator is not None
    finally:
        outside.rmdir()


def test_r3_overwrite_confirmation_for_rename_move_and_copy_completes_via_orchestrator(tmp_path):
    local_orch = ToolOrchestrator(
        app_registry,
        permission_manager=PermissionManager.local_interactive(approved_roots=[tmp_path]),
        event_bus_instance=EventBus(),
    )

    # rename_file with overwrite=True
    r_src = tmp_path / "r_src.txt"
    r_dst = tmp_path / "r_dst.txt"
    r_src.write_text("new-rename", encoding="utf-8")
    r_dst.write_text("old-rename", encoding="utf-8")
    pending_rename = local_orch.execute("rename_file", {
        "source": str(r_src),
        "new_name": "r_dst.txt",
        "overwrite": True,
    })
    assert pending_rename["status"] == "confirmation_required"
    confirmed_rename = local_orch.confirm(pending_rename["confirmation_id"])
    assert confirmed_rename["ok"] is True
    assert r_dst.read_text(encoding="utf-8") == "new-rename"
    assert not r_src.exists()

    # move_file with overwrite=True
    m_src = tmp_path / "m_src.txt"
    m_dst = tmp_path / "m_dst.txt"
    m_src.write_text("new-move", encoding="utf-8")
    m_dst.write_text("old-move", encoding="utf-8")
    pending_move = local_orch.execute("move_file", {
        "source": str(m_src),
        "destination": str(m_dst),
        "overwrite": True,
    })
    assert pending_move["status"] == "confirmation_required"
    confirmed_move = local_orch.confirm(pending_move["confirmation_id"])
    assert confirmed_move["ok"] is True
    assert m_dst.read_text(encoding="utf-8") == "new-move"
    assert not m_src.exists()

    # copy_file with overwrite=True
    c_src = tmp_path / "c_src.txt"
    c_dst = tmp_path / "c_dst.txt"
    c_src.write_text("new-copy", encoding="utf-8")
    c_dst.write_text("old-copy", encoding="utf-8")
    pending_copy = local_orch.execute("copy_file", {
        "source": str(c_src),
        "destination": str(c_dst),
        "overwrite": True,
    })
    assert pending_copy["status"] == "confirmation_required"
    confirmed_copy = local_orch.confirm(pending_copy["confirmation_id"])
    assert confirmed_copy["ok"] is True
    assert c_dst.read_text(encoding="utf-8") == "new-copy"


def test_r3_reminders_and_alarms_lifecycle(monkeypatch, tmp_path):
    from app.memory import database
    from app.proactive.service import ProactiveService
    from app.tools import system_tools
    from app.tools.registry import orchestrator as app_orchestrator

    db_path = tmp_path / "reminders.db"
    monkeypatch.setattr(database, "DATABASE_PATH", db_path)
    database.initialize_database()
    service = ProactiveService()
    prev_service = getattr(system_tools, "_PROACTIVE_SERVICE", None)
    system_tools.set_proactive_service(service)

    try:
        r1 = app_orchestrator.execute("set_reminder", {
            "message": "Submit quarterly report",
            "due_time": "2099-01-01T09:00:00+00:00",
            "title": "Report",
        })
        assert r1["ok"] is True
        assert r1["kind"] == "reminder"

        a1 = app_orchestrator.execute("set_alarm", {
            "time_str": "2099-01-01T07:30:00+00:00",
            "label": "Wake up",
        })
        assert a1["ok"] is True
        assert a1["kind"] == "alarm"

        listed = app_orchestrator.execute("list_reminders", {"include_completed": False})
        assert listed["ok"] is True
        ids = {item["id"] for item in listed["items"]}
        assert r1["id"] in ids and a1["id"] in ids

        cancelled = app_orchestrator.execute("cancel_reminder", {"reminder_id": r1["id"]})
        assert cancelled["ok"] is True and cancelled["cancelled"] is True
        assert app_orchestrator.execute("cancel_reminder", {"reminder_id": a1["id"]})["ok"] is True
    finally:
        try:
            service.close()
        finally:
            system_tools.set_proactive_service(prev_service)


def test_r3_open_application_notepad_packaged_and_open_camera(monkeypatch, tmp_path):
    from app.tools import system_tools
    from app.tools.app_discovery import DiscoveredApplication, Match, Resolution
    from app.tools.registry import orchestrator as app_orchestrator

    fake_sys32 = tmp_path / "System32"
    fake_win = tmp_path / "Windows"
    fake_sys32.mkdir()
    fake_win.mkdir()
    exe_sys32 = fake_sys32 / "notepad.exe"
    exe_win = fake_win / "notepad.exe"
    exe_sys32.write_text("", encoding="utf-8")
    exe_win.write_text("", encoding="utf-8")

    ambiguous_outcome = Resolution(
        status="ambiguous",
        matches=(
            Match(DiscoveredApplication("Notepad", str(exe_win), source="path"), 1.0, "exact"),
            Match(DiscoveredApplication("Notepad", str(exe_sys32), source="path"), 1.0, "exact"),
        ),
        reason="Multiple executables share name",
    )
    monkeypatch.setattr(system_tools.application_registry, "resolve", lambda _name: ambiguous_outcome)
    launched = []

    class _Proc:
        def __init__(self, pid=1234, returncode=0):
            self.pid = pid
            self._returncode = returncode
        def poll(self):
            return None

    monkeypatch.setattr(system_tools.subprocess, "Popen", lambda cmd, **_kw: launched.append(cmd) or _Proc())
    res = app_orchestrator.execute("open_application", {"app_name": "notepad"})
    assert res["ok"] is True
    assert str(exe_sys32) in launched[0][0]

    # Packaged app handoff via explorer.exe returning exit code 1 still succeeds.
    explorer_exe = tmp_path / "explorer.exe"
    explorer_exe.write_text("", encoding="utf-8")
    packaged = DiscoveredApplication(
        "Camera",
        str(explorer_exe),
        arguments="shell:AppsFolder\\Microsoft.WindowsCamera_8wekyb3d8bbwe!App",
        source="packaged",
    )
    monkeypatch.setattr(
        system_tools.application_registry,
        "resolve",
        lambda _name: Resolution(status="resolved", application=packaged),
    )

    class _PackagedProc:
        pid = 5678
        def poll(self):
            return 1

    monkeypatch.setattr(system_tools.subprocess, "Popen", lambda cmd, **_kw: _PackagedProc())
    pkg_res = app_orchestrator.execute("open_application", {"app_name": "camera"})
    assert pkg_res["ok"] is True

    # open_camera tool succeeds cleanly with mocked OS URI/app launcher.
    monkeypatch.setattr(system_tools.os, "startfile", lambda _uri: None, raising=False)
    cam_res = app_orchestrator.execute("open_camera", {})
    assert cam_res["ok"] is True
    assert cam_res["app"] == "camera"


def test_r3_get_live_context_and_cached_rapidocr_read_screen(monkeypatch, tmp_path):
    from app.tools import screen_tools
    from app.tools.registry import orchestrator as app_orchestrator

    live = app_orchestrator.execute("get_live_context", {})
    assert live["ok"] is True
    assert "active_window" in live
    assert "running_apps" in live
    assert isinstance(live.get("chrome"), dict)
    assert "running" in live["chrome"]

    # Verify RapidOCR singleton is instantiated once across repeated read_screen calls.
    init_calls = []

    class _FakeRapidOCR:
        def __init__(self):
            init_calls.append(1)
        def __call__(self, _path):
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Screen Header", 0.99)], None

    def _fake_capture(region=None, save_path=""):
        Path(save_path).write_bytes(b"png")
        return {"ok": True, "path": save_path, "active_window": {"title": "Editor"}}

    monkeypatch.setattr(screen_tools, "capture_screen", _fake_capture)
    monkeypatch.setattr(screen_tools, "_TESSERACT_CHECKED", False, raising=False)
    monkeypatch.setattr(screen_tools, "_TESSERACT_AVAILABLE", False, raising=False)
    monkeypatch.setattr(screen_tools, "_RAPIDOCR_ENGINE", None, raising=False)
    monkeypatch.delitem(sys.modules, "pytesseract", raising=False)
    if hasattr(screen_tools, "shutil"):
        monkeypatch.setattr(screen_tools.shutil, "which", lambda _cmd: None)
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", SimpleNamespace(RapidOCR=_FakeRapidOCR))

    first = app_orchestrator.execute("read_screen", {})
    second = app_orchestrator.execute("read_screen", {})
    assert first["ok"] is True and "Screen Header" in first["text"]
    assert second["ok"] is True and "Screen Header" in second["text"]
    assert len(init_calls) == 1


# ---------------------------------------------------------------------------
# R4: Headless Search, Chrome Automation & Routing Policy
# ---------------------------------------------------------------------------

def test_r4_headless_search_uses_httpx_without_launching_chrome(monkeypatch):
    import webbrowser
    from app.tools import browser_tools
    from app.tools.registry import orchestrator as app_orchestrator

    html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="https://docs.python.org/3.13/">Python 3.13 Docs</a>
        <a class="result__snippet">What is new in Python 3.13.</a>
      </div>
      <div class="result">
        <a class="result__a" href="https://peps.python.org/">Python PEPs</a>
        <a class="result__snippet">Index of PEPs.</a>
      </div>
    </body></html>
    """

    class _FakeResp:
        status_code = 200
        text = html
        def raise_for_status(self):
            pass

    class _FakeClient:
        def __init__(self, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def get(self, *_a, **_kw):
            return _FakeResp()
        def post(self, *_a, **_kw):
            return _FakeResp()

    monkeypatch.setattr(browser_tools, "_open_in_chrome", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Chrome launched")))
    monkeypatch.setattr(webbrowser, "open", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Browser opened")))
    import httpx
    monkeypatch.setattr(httpx, "Client", _FakeClient)

    res = app_orchestrator.execute("headless_search", {"query": "Python 3.13 features", "max_results": 2})
    assert res["ok"] is True
    assert res["headless"] is True
    assert res["count"] >= 1
    assert res["results"][0]["url"].startswith("https://")


@pytest.mark.parametrize("blocked_url", [
    "http://127.0.0.1/secret",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.5/admin",
    "http://[::1]/local",
])
def test_r4_fetch_webpage_blocks_ssrf_and_private_redirects(monkeypatch, blocked_url):
    import socket
    import httpx
    from app.tools import browser_tools
    from app.tools.registry import orchestrator as app_orchestrator

    res = app_orchestrator.execute("fetch_webpage", {"url": blocked_url})
    assert res["ok"] is False

    # Also test redirect from public IP -> private IP is blocked.
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *_a, **_kw: (
        [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80))]
        if host == "public.example"
        else [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
    ))

    class _RedirectClient:
        def __init__(self, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def get(self, url, **_kw):
            return SimpleNamespace(
                status_code=302,
                headers={"location": "http://127.0.0.1/internal"},
                content=b"",
                text="",
                url=url,
            )

    monkeypatch.setattr(httpx, "Client", _RedirectClient)
    redir_res = app_orchestrator.execute("fetch_webpage", {"url": "https://public.example/go"})
    assert redir_res["ok"] is False
    assert browser_tools is not None


def test_r4_fetch_webpage_extracts_clean_text(monkeypatch):
    import socket
    import httpx
    from app.tools.registry import orchestrator as app_orchestrator

    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
    ])

    class _OkClient:
        def __init__(self, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def get(self, url, **_kw):
            body = b"<html><head><title>Doc</title><style>body{}</style></head><body><script>bad()</script><p>Clean body text</p></body></html>"
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "text/html; charset=utf-8"},
                content=body,
                text=body.decode("utf-8"),
                url=url,
            )

    monkeypatch.setattr(httpx, "Client", _OkClient)
    res = app_orchestrator.execute("fetch_webpage", {"url": "https://example.com/doc"})
    assert res["ok"] is True
    assert res["headless"] is True
    assert res["untrusted_page_data"] is True
    assert "Clean body text" in res["text"]
    assert "bad()" not in res["text"]


def test_r4_browser_session_reuses_cdp_context_zero_and_switches_tabs():
    from app.tools.browser_session import _PlaywrightThread

    brought_to_front = []

    class _FakePage:
        def __init__(self, title, url):
            self._title = title
            self.url = url
        def title(self):
            return self._title
        def bring_to_front(self):
            brought_to_front.append(self._title)
        def close(self):
            pass

    pages = [_FakePage("Tab Zero", "https://example.com"), _FakePage("Tab One", "https://python.org")]
    fake_context = SimpleNamespace(pages=pages, new_page=lambda: pages[0], close=lambda: None)
    fake_browser = SimpleNamespace(
        contexts=[fake_context],
        new_context=lambda: (_ for _ in ()).throw(AssertionError("new_context() must not be called over CDP")),
        close=lambda: None,
    )
    session = _PlaywrightThread(cdp_endpoint="http://127.0.0.1:9222")
    try:
        session._ready.wait(timeout=10)
        def _swap_and_start():
            if session._playwright is not None:
                try:
                    session._playwright.stop()
                except Exception:
                    pass
            session._playwright = SimpleNamespace(
                chromium=SimpleNamespace(connect_over_cdp=lambda *_a, **_kw: fake_browser),
                stop=lambda: None,
            )
            session._start_locked()
        session._call(_swap_and_start)
        listed = session.list_pages()
        assert [row["title"] for row in listed] == ["Tab Zero", "Tab One"]
        switched = session.switch_page(1)
        assert switched["index"] == 1
        assert brought_to_front == ["Tab One"]
    finally:
        session._browser = None
        session._context = None
        session._pages = []
        session.stop()


def test_r4_open_chrome_and_youtube_chrome_first_with_confirm_fallback(monkeypatch, tmp_path):
    from app.tools import browser_tools
    from app.tools.registry import orchestrator as app_orchestrator

    browser_tools._launch_last.clear()
    browser_tools._youtube_query_last.clear()

    fake_chrome = tmp_path / "chrome.exe"
    fake_chrome.write_text("", encoding="utf-8")
    spawned = []

    monkeypatch.setattr(browser_tools, "_find_chrome_executable", lambda: str(fake_chrome), raising=False)
    monkeypatch.setattr("shutil.which", lambda name: str(fake_chrome) if "chrome" in name else None)
    monkeypatch.setattr("subprocess.Popen", lambda cmd, **_kw: spawned.append(cmd) or SimpleNamespace(pid=999))

    chrome_res = app_orchestrator.execute("open_chrome", {"url": "https://example.com"})
    assert chrome_res["ok"] is True
    assert chrome_res["browser"] == "chrome"

    # When Chrome is unavailable, play_youtube/search_youtube ask before web fallback.
    browser_tools._launch_last.clear()
    browser_tools._youtube_query_last.clear()
    orig_isfile = browser_tools.os.path.isfile
    monkeypatch.setattr(browser_tools, "_find_chrome_executable", lambda: "", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setattr(
        browser_tools.os.path,
        "isfile",
        lambda p: False if "chrome" in str(p).lower() else orig_isfile(p),
    )
    web_opened = []
    monkeypatch.setattr(browser_tools.webbrowser, "open", lambda u: web_opened.append(u) or True)

    ask_res = app_orchestrator.execute("play_youtube", {"query": "lofi beats"})
    assert ask_res["ok"] is False
    assert ask_res["status"] == "confirmation_required_for_web_fallback"
    assert web_opened == []

    browser_tools._youtube_query_last.clear()
    fallback_res = app_orchestrator.execute("play_youtube", {"query": "lofi beats", "allow_web_fallback": True})
    assert fallback_res["ok"] is True
    assert len(web_opened) == 1


# ---------------------------------------------------------------------------
# R5: Plugin & MCP Extensibility
# ---------------------------------------------------------------------------

def test_r5_mcp_bridge_default_deny_remains_closed():
    bridge = MCPBridge()
    assert bridge.connect_stdio("demo", "python")["status"] == "denied"
    assert bridge.connect_http("demo", "https://example.com/mcp")["status"] == "denied"
    assert bridge.call_tool("demo", "demo_echo", {"text": "hi"})["status"] == "denied"


def test_r5_mcp_bridge_live_stdio_demo_server_through_orchestrator():
    reg = ToolRegistry()
    orch = ToolOrchestrator(
        reg,
        permission_manager=PermissionManager.local_interactive(),
        event_bus_instance=EventBus(),
    )
    bridge = MCPBridge(
        registry=reg,
        orchestrator=orch,
        approval_validator=lambda name, _meta=None: name == "demo",
    )
    server_script = str(Path(__file__).resolve().parents[1] / "mcp_servers" / "local_demo_server.py")
    try:
        connected = bridge.connect_stdio("demo", sys.executable, [server_script])
        assert connected["ok"] is True
        assert "mcp.demo.demo_echo" in connected["tools"]
        assert "mcp.demo.demo_status" in connected["tools"]

        echo_spec = reg.get("mcp.demo.demo_echo")
        assert echo_spec is not None
        assert echo_spec.domain == "integrations"
        assert echo_spec.risk == "confirm"

        pending_echo = orch.execute("mcp.demo.demo_echo", {"text": "hello mcp"})
        assert pending_echo["status"] == "confirmation_required"
        echo_out = orch.confirm(pending_echo["confirmation_id"])
        assert echo_out["ok"] is True
        assert echo_out["text"] == "hello mcp"

        pending_status = orch.execute("mcp.demo.demo_status", {})
        assert pending_status["status"] == "confirmation_required"
        status_out = orch.confirm(pending_status["confirmation_id"])
        assert status_out["ok"] is True
        assert status_out["status"] == "offline"
    finally:
        bridge.close("demo")


def test_r5_mcp_schema_normalization_and_streamable_http(monkeypatch):
    import httpx

    reg = ToolRegistry()
    orch = ToolOrchestrator(reg, permission_manager=PermissionManager.local_interactive(), event_bus_instance=EventBus())
    bridge = MCPBridge(registry=reg, orchestrator=orch, approval_validator=lambda *_: True)

    gmail_like_tools = [
        {
            "name": "list_messages",
            "description": "List Gmail messages",
            "inputSchema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "title": "ListMessages",
                "type": "object",
                "properties": {
                    "query": {"type": ["string", "null"], "default": ""},
                    "label": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "additionalProperties": {"type": "string"},
            },
        },
    ]

    class _HttpClient:
        def __init__(self, **_kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def post(self, _url, json=None, headers=None, **_kw):
            method = json["method"]
            req_id = json.get("id")
            if method == "initialize":
                payload = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}}
                return SimpleNamespace(status_code=200, headers={"content-type": "application/json"},
                                       text=__import__("json").dumps(payload), json=lambda: payload)
            if method == "tools/list":
                payload = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": gmail_like_tools}}
                sse = f"event: message\ndata: {__import__('json').dumps(payload)}\n\n"
                return SimpleNamespace(status_code=200, headers={"content-type": "text/event-stream"}, text=sse)
            if method == "tools/call":
                payload = {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "messages": ["msg-1"]}}
                return SimpleNamespace(status_code=200, headers={"content-type": "application/json"},
                                       text=__import__("json").dumps(payload), json=lambda: payload)
            return SimpleNamespace(status_code=404, headers={}, text="{}")

    monkeypatch.setattr(httpx, "Client", _HttpClient)
    res = bridge.connect_http("gmail", "https://example.com/mcp")
    assert res["ok"] is True
    assert "mcp.gmail.list_messages" in res["tools"]

    pending = orch.execute("mcp.gmail.list_messages", {"query": "from:boss"})
    assert pending["status"] == "confirmation_required"
    confirmed = orch.confirm(pending["confirmation_id"])
    assert confirmed["ok"] is True
    assert confirmed["messages"] == ["msg-1"]


def test_r5_integration_manager_and_connector_pipeline():
    class _CalendarConnector(IntegrationConnector):
        integration_id = "calendar"
        version = "1.0.0"

        def tool_specs(self):
            return [ToolSpec(
                "list_events",
                "List upcoming calendar events",
                _schema({"limit": {"type": "integer"}}),
                lambda limit=5: {"ok": True, "events": ["Standup"][:limit]},
                domain="integrations",
                risk="read_only",
            )]

    reg = ToolRegistry()
    orch = ToolOrchestrator(
        reg,
        permission_manager=PermissionManager(granted_permissions={"integration.calendar.list_events"}),
        event_bus_instance=EventBus(),
    )
    mgr = IntegrationManager(reg, orch, approval_validator=lambda *_: True)
    reg_res = mgr.register(_CalendarConnector())
    assert reg_res["ok"] is True
    out = orch.execute("integration.calendar.list_events", {"limit": 1})
    assert out["ok"] is True
    assert out["events"] == ["Standup"]


@pytest.mark.parametrize("drive_alias_path", [
    r"c drive Users\victim\out.txt",
    "d drive out.txt",
])
def test_r3_drive_alias_paths_outside_approved_roots_require_confirmation(tmp_path, drive_alias_path):
    local_orch = ToolOrchestrator(
        app_registry,
        permission_manager=PermissionManager.local_interactive(approved_roots=[tmp_path]),
        event_bus_instance=EventBus(),
    )
    res = local_orch.execute("write_file", {"path": drive_alias_path, "text": "blocked"})
    assert res["status"] == "confirmation_required"


def test_r4_open_new_tab_url_policy_enforces_confirmation_and_denies_file_scheme():
    pm = PermissionManager.local_interactive()
    spec = ToolSpec(
        "open_new_tab", "Open a new tab",
        _schema({"url": {"type": "string"}}),
        lambda url="": {"ok": True, "url": url},
        domain="browser", risk="normal",
    )
    local_decision, _ = pm.decision(spec, {"url": "http://127.0.0.1:8080"})
    file_decision, _ = pm.decision(spec, {"url": "file:///c:/windows/win.ini"})
    assert local_decision == "confirm"
    assert file_decision == "deny"


@pytest.mark.parametrize("query", ["cancel alarm", "cancel reminder"])
def test_r2_cancel_alarm_and_reminder_reach_llm_without_confirmation_hijack(monkeypatch, query):
    import app.llm.client as llm_module
    from app.llm.client import OllamaClient

    reg = ToolRegistry()
    calls = []
    reg.register(ToolSpec(
        "cancel_reminder", "Cancel a reminder or alarm",
        _schema({"reminder_id": {"type": "integer"}}, ["reminder_id"]),
        lambda reminder_id=0: calls.append(reminder_id) or {"ok": True, "cancelled": True, "id": reminder_id},
        domain="system", risk="read_only",
    ))
    orch = ToolOrchestrator(reg, event_bus_instance=EventBus())
    fast_route_calls = []
    orig_fast_route = orch.fast_route
    monkeypatch.setattr(orch, "fast_route", lambda q: fast_route_calls.append(q) or orig_fast_route(q))
    monkeypatch.setattr(llm_module, "orchestrator", orch)
    monkeypatch.setattr(llm_module, "get_tool_schemas", lambda _q: orch.authorized_schemas())
    monkeypatch.setattr(llm_module, "model_manager", SimpleNamespace(
        state=SimpleNamespace(active=SimpleNamespace(provider="ollama", model="fixture")),
        note_inference_result=lambda *_a, **_kw: None,
    ))

    responses = iter([
        [{"message": {"tool_calls": [{"id": "c1", "function": {"name": "cancel_reminder", "arguments": '{"reminder_id": 7}'}}]}, "done": True}],
        [{"message": {"content": "Cancelled."}, "done": True}],
    ])

    class _Resp:
        def __init__(self, items):
            self.items = items
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def __iter__(self):
            return iter(json.dumps(item).encode("utf-8") for item in self.items)

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *_a, **_kw: _Resp(next(responses)))
    client = OllamaClient(edith=None)
    monkeypatch.setattr(client, "_build_messages", lambda msgs, *_a, **_kw: list(msgs))

    out = "".join(client._generate_stream([{"role": "user", "content": query}]))
    assert out == "Cancelled."
    assert fast_route_calls == []
    assert calls == [7]
