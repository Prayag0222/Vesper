"""T07-5 Modular Agent & Skill Infrastructure tests.

Covers:
- AgentManifest validation (id, name, version, description, instructions,
  model policy, budgets, context policy, tool/skill references).
- Agent enable/disable and execution through the shared pipeline.
- Permission boundary enforcement (agents cannot bypass PermissionManager).
- Delegation depth budget enforcement.
- Direct (single-shot) execution and plan-based execution.
- Proof agents (ResearchAgent, BrowserAgent, SystemAgent) manifests.
- AgentResult structure and delegation_depth correlation.

All tests are mocked/automated; no live model endpoint is used.
"""

from types import SimpleNamespace

from app.agents.agent import (
    Agent, AgentManifest, AgentResult, ExecutionBudgets, ModelPolicy,
    ResearchAgent, BrowserAgent, SystemAgent,
)
from app.tools.base import ToolRegistry, ToolSpec
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_manifest(**overrides):
    base = dict(
        id="test_agent", name="Test Agent", version="1.0.0",
        description="A test agent", system_instructions="Do the thing",
        model_policy=ModelPolicy(),
        allowed_tools=("read_file",),
        allowed_skills=(),
        context_policy="bounded",
        budgets=ExecutionBudgets(max_steps=5, max_timeout_seconds=120,
                                 max_delegation_depth=1, max_concurrent_calls=2),
        timeout_seconds=120, enabled=True,
    )
    base.update(overrides)
    return AgentManifest(**base)


def make_registry():
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="get_system_status", description="status fixture",
        parameters={"type": "object", "properties": {}},
        handler=lambda: {"ok": True, "status": "running"},
        domain="system", risk="read_only",
    ))
    registry.register(ToolSpec(
        name="read_file", description="read fixture",
        parameters={"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"], "additionalProperties": False},
        handler=lambda path="": {"path": path, "content": "data"},
        domain="filesystem", risk="read_only",
    ))
    registry.register(ToolSpec(
        name="write_file", description="write fixture",
        parameters={"type": "object", "properties": {"path": {"type": "string"},
                    "text": {"type": "string"}}, "required": ["path", "text"],
                    "additionalProperties": False},
        handler=lambda path="", text="": {"path": path, "ok": True},
        domain="filesystem", risk="normal",
    ))
    registry.register(ToolSpec(
        name="blocked_tool", description="blocked fixture",
        parameters={"type": "object", "properties": {}},
        handler=lambda: {"ok": True}, domain="test", risk="blocked",
    ))
    return registry


def make_orchestrator(registry=None, granted_permissions=()):
    if registry is None:
        registry = make_registry()
    permissions = PermissionManager(granted_permissions=granted_permissions)
    return ToolOrchestrator(registry, permission_manager=permissions)


# ---------------------------------------------------------------------------
# ModelPolicy validation
# ---------------------------------------------------------------------------

def test_model_policy_defaults_and_validation():
    mp = ModelPolicy()
    assert mp.provider == "ollama"
    assert mp.temperature == 0.72
    assert mp.num_ctx == 2048

    with __import__("pytest").raises(ValueError, match="provider"):
        ModelPolicy(provider="not_a_provider")
    with __import__("pytest").raises(ValueError, match="Temperature"):
        ModelPolicy(temperature=3.0)
    with __import__("pytest").raises(ValueError, match="Model"):
        ModelPolicy(model="")


# ---------------------------------------------------------------------------
# ExecutionBudgets validation
# ---------------------------------------------------------------------------

def test_execution_budgets_validation():
    b = ExecutionBudgets()
    assert b.max_steps == 12
    assert b.max_concurrent_calls == 4

    with __import__("pytest").raises(ValueError, match="max_steps"):
        ExecutionBudgets(max_steps=0)
    with __import__("pytest").raises(ValueError, match="max_steps"):
        ExecutionBudgets(max_steps=13)
    with __import__("pytest").raises(ValueError, match="max_delegation_depth"):
        ExecutionBudgets(max_delegation_depth=6)
    with __import__("pytest").raises(ValueError, match="max_concurrent_calls"):
        ExecutionBudgets(max_concurrent_calls=9)


# ---------------------------------------------------------------------------
# AgentManifest validation
# ---------------------------------------------------------------------------

def test_agent_manifest_validation():
    with __import__("pytest").raises(ValueError, match="id"):
        AgentManifest(
            id="bad id!", name="X", version="1.0.0", description="d",
            system_instructions="i", model_policy=ModelPolicy(),
        )
    with __import__("pytest").raises(ValueError, match="name"):
        AgentManifest(
            id="x", name="", version="1.0.0", description="d",
            system_instructions="i", model_policy=ModelPolicy(),
        )
    with __import__("pytest").raises(ValueError, match="context_policy"):
        AgentManifest(
            id="x", name="X", version="1.0.0", description="d",
            system_instructions="i", model_policy=ModelPolicy(),
            context_policy="unbounded",
        )
    with __import__("pytest").raises(ValueError, match="bounded identifier"):
        AgentManifest(
            id="x", name="X", version="1.0.0", description="d",
            system_instructions="i", model_policy=ModelPolicy(),
            allowed_tools=("bad tool!",),
        )


# ---------------------------------------------------------------------------
# Agent enable/disable
# ---------------------------------------------------------------------------

def test_agent_disabled_returns_disabled_result():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    agent = Agent(make_manifest(enabled=False), orchestrator)
    result = agent.execute("do something")
    assert result.status == "disabled"
    assert result.ok is False


def test_agent_invalid_objective():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    agent = Agent(make_manifest(), orchestrator)
    result = agent.execute("")
    assert result.status == "invalid_objective"
    assert result.ok is False


# ---------------------------------------------------------------------------
# Permission boundary enforcement
# ---------------------------------------------------------------------------

def test_agent_cannot_bypass_permission_manager():
    registry = make_registry()
    # No host permissions granted -> write_file (normal risk) denied
    orchestrator = make_orchestrator(registry, granted_permissions=())
    agent = Agent(make_manifest(allowed_tools=("write_file",)), orchestrator)
    result = agent.execute("write a file")
    # Direct execution requires 'allow'; normal risk needs confirmation.
    assert result.status in {"confirmation_required", "denied"}
    assert result.ok is False


def test_blocked_tool_never_executed_through_agent():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    agent = Agent(make_manifest(allowed_tools=("blocked_tool",)), orchestrator)
    result = agent.execute("run blocked tool")
    # Blocked tools are excluded from schema exposure and never executed.
    assert "blocked_tool" not in result.tool_names
    # The agent either found no matching tool or ran an unrelated allowed tool,
    # but never executed blocked_tool.
    executed_names = set(result.tool_names)
    assert "blocked_tool" not in executed_names


# ---------------------------------------------------------------------------
# Direct execution path
# ---------------------------------------------------------------------------

def test_direct_execution_uses_authorized_read_only_tool():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    agent = Agent(make_manifest(allowed_tools=("get_system_status",)), orchestrator)
    result = agent.execute("read a file")
    assert result.status == "completed"
    assert result.ok is True
    assert "get_system_status" in result.tool_names


# ---------------------------------------------------------------------------
# Delegation depth budget
# ---------------------------------------------------------------------------

def test_delegation_depth_enforced():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    parent = Agent(make_manifest(budgets=ExecutionBudgets(max_delegation_depth=1)),
                   orchestrator, delegation_depth=1)
    child = Agent(make_manifest(id="child", name="Child"), orchestrator)
    result = parent.delegate(child, "sub task")
    assert result.status == "delegation_limit_reached"
    assert result.ok is False


def test_delegate_disabled_agent():
    registry = make_registry()
    orchestrator = make_orchestrator(registry)
    parent = Agent(make_manifest(budgets=ExecutionBudgets(max_delegation_depth=3)),
                   orchestrator, delegation_depth=0)
    child = Agent(make_manifest(id="child", name="Child", enabled=False), orchestrator)
    result = parent.delegate(child, "sub task")
    assert result.status == "delegate_disabled"
    assert result.ok is False


# ---------------------------------------------------------------------------
# Proof agent manifests
# ---------------------------------------------------------------------------

def test_research_agent_manifest():
    m = ResearchAgent.manifest_for(enabled=True)
    assert m.id == "research_agent"
    assert m.enabled is True
    assert "google_search" in m.allowed_tools
    assert "read_file" in m.allowed_tools
    assert m.budgets.max_steps == 8


def test_browser_agent_manifest():
    m = BrowserAgent.manifest_for(enabled=True)
    assert m.id == "browser_agent"
    assert m.enabled is True
    assert "browser_navigate" in m.allowed_tools
    assert "browser_inspect_elements" in m.allowed_tools


def test_system_agent_manifest():
    m = SystemAgent.manifest_for(enabled=True)
    assert m.id == "system_agent"
    assert m.enabled is True
    assert "get_system_status" in m.allowed_tools
    assert "list_folder" in m.allowed_tools


# ---------------------------------------------------------------------------
# AgentResult structure
# ---------------------------------------------------------------------------

def test_agent_result_structure():
    r = AgentResult(
        ok=True, status="completed", agent_id="a", task_id="t",
        detail="done", outputs={"x": 1}, tool_names=["read_file"],
        execution_evidence=[{"step": 1}], delegation_depth=0,
    )
    assert r.ok is True
    assert r.status == "completed"
    assert r.agent_id == "a"
    assert r.task_id == "t"
    assert r.delegation_depth == 0
    assert r.outputs["x"] == 1
