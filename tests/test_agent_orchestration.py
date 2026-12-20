import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.agents.execution_engine import ExecutionEngine
from app.agents.plan_contracts import ExecutionPlan, resolve_references
from app.core.events import EventBus
from app.core.orchestration_controller import OrchestrationController
from app.core.lifecycle_models import TaskStatus
from app.memory.database import get_connection, initialize_database
from app.planning.service import PlanningService
from app.tools.base import ToolRegistry, ToolSpec
from app.tools.orchestrator import ToolOrchestrator
from app.tools.permissions import PermissionManager


class AgentOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_patch = patch("app.memory.database.DATABASE_PATH", Path(self.temp.name) / "agent.db")
        self.db_patch.start()
        initialize_database()

    def tearDown(self):
        self.db_patch.stop()
        self.temp.cleanup()

    def test_plan_validates_dependencies_conditions_and_references(self):
        plan = ExecutionPlan.from_dict({"goal": "chain", "steps": [
            {"id": "first", "description": "observe", "tool": "observe", "arguments": {}},
            {"id": "next", "description": "consume output", "tool": "consume",
             "depends_on": ["first"], "arguments": {"value": {"$ref": "first.output.value"}}},
        ]})
        self.assertEqual(resolve_references(plan.steps[1].arguments, {"first": {"output": {"value": "x"}}}),
                         {"value": "x"})
        with self.assertRaises(ValueError):
            ExecutionPlan.from_dict({"goal": "cycle", "steps": [
                {"id": "a", "description": "a", "tool": "observe", "depends_on": ["b"]},
                {"id": "b", "description": "b", "tool": "observe", "depends_on": ["a"]},
            ]})
        with self.assertRaises(ValueError):
            ExecutionPlan.from_dict({"goal": "bad ref", "steps": [
                {"id": "a", "description": "a", "tool": "observe",
                 "arguments": {"x": {"$ref": "secret.output.value"}}},
            ]})

    def test_execution_uses_authorized_orchestrator_and_persists_no_raw_output(self):
        calls = []
        registry = ToolRegistry()
        registry.register(ToolSpec(name="observe", description="safe", domain="test", risk="read_only",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: calls.append("observed") or {"value": "private result"}))
        executor = ToolOrchestrator(registry, permission_manager=PermissionManager(), event_bus_instance=EventBus())
        plan = ExecutionPlan.from_dict({"goal": "observe", "steps": [
            {"id": "inspect", "description": "inspect state", "tool": "observe", "arguments": {}}
        ]})

        class FixedPlanner:
            def plan(self, *args, **kwargs):
                return plan

        controller = OrchestrationController(EventBus())
        engine = ExecutionEngine(planner=FixedPlanner(), executor=executor,
                                 planning_service=PlanningService(), orchestration_controller=controller)
        task = controller.start_task("observe")
        result = engine.run("observe", llm=object(), task=task)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, ["observed"])
        self.assertEqual(task.status, TaskStatus.COMPLETED)
        checkpoint = PlanningService().get_execution_checkpoint(task.task_id)
        self.assertEqual(checkpoint["steps"][0]["execution_state"], "succeeded")
        self.assertNotIn("private result", str(checkpoint))

    def test_confirmed_side_effect_pauses_then_resumes_through_verifier(self):
        effects = []
        registry = ToolRegistry()
        registry.register(ToolSpec(name="change", description="change state", domain="test", risk="normal",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: effects.append("changed") or {"changed": True}))
        registry.register(ToolSpec(name="inspect", description="observe state", domain="test", risk="read_only",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: {"state": "changed"}))
        executor = ToolOrchestrator(registry, permission_manager=PermissionManager(), event_bus_instance=EventBus())
        plan = ExecutionPlan.from_dict({"goal": "change safely", "steps": [
            {"id": "change", "description": "change state", "tool": "change", "arguments": {},
             "verification": {"tool": "inspect", "arguments": {},
                              "assertions": [{"path": "state", "op": "equals", "value": "changed"}]}}
        ]})

        class FixedPlanner:
            def plan(self, *args, **kwargs):
                return plan

        controller = OrchestrationController(EventBus())
        engine = ExecutionEngine(planner=FixedPlanner(), executor=executor,
                                 planning_service=PlanningService(), orchestration_controller=controller)
        task = controller.start_task("change safely")
        pending = engine.run("change safely", llm=object(), task=task)
        self.assertEqual(pending["status"], "confirmation_required")
        self.assertEqual(task.status, TaskStatus.AWAITING_AUTHORIZATION)
        self.assertEqual(effects, [])
        result = engine.handle_confirmation("confirm " + pending["confirmation_id"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(effects, ["changed"])
        self.assertEqual(task.status, TaskStatus.COMPLETED)

    def test_failed_condition_branch_cannot_ignore_another_failed_dependency(self):
        calls = []
        registry = ToolRegistry()
        for name in ("fail_a", "fail_b"):
            registry.register(ToolSpec(name=name, description=name, domain="test", risk="read_only",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda name=name: calls.append(name) or {"ok": False, "error": name}))
        registry.register(ToolSpec(name="must_not_run", description="guard", domain="test", risk="read_only",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: calls.append("must_not_run") or {"value": True}))
        executor = ToolOrchestrator(registry, permission_manager=PermissionManager(), event_bus_instance=EventBus())
        plan = ExecutionPlan.from_dict({"goal": "stop after failed prerequisites", "steps": [
            {"id": "a", "description": "first failure", "tool": "fail_a"},
            {"id": "b", "description": "recovery attempt fails", "tool": "fail_b",
             "depends_on": ["a"], "condition": {"step_id": "a", "status": "failed"}},
            {"id": "c", "description": "must wait for both", "tool": "must_not_run",
             "depends_on": ["a", "b"], "condition": {"step_id": "b", "status": "failed"}},
        ]})

        class FixedPlanner:
            def plan(self, *args, **kwargs):
                return plan

        controller = OrchestrationController(EventBus())
        engine = ExecutionEngine(planner=FixedPlanner(), executor=executor,
                                 planning_service=PlanningService(), orchestration_controller=controller)
        result = engine.run("stop after failed prerequisites", llm=object())
        self.assertIn(result["status"], {"failed", "partially_completed"})
        self.assertNotEqual(result["status"], "completed")
        self.assertEqual(calls, ["fail_a", "fail_b"])

    def test_successful_failed_step_fallback_can_complete_verified_task(self):
        calls = []
        registry = ToolRegistry()
        registry.register(ToolSpec(name="fail", description="primary", domain="test", risk="read_only",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: calls.append("primary") or {"ok": False, "error": "unavailable"}))
        registry.register(ToolSpec(name="fallback", description="fallback", domain="test", risk="read_only",
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            handler=lambda: calls.append("fallback") or {"value": "recovered"}))
        executor = ToolOrchestrator(registry, permission_manager=PermissionManager(), event_bus_instance=EventBus())
        plan = ExecutionPlan.from_dict({"goal": "recover with fallback", "steps": [
            {"id": "primary", "description": "try primary", "tool": "fail"},
            {"id": "fallback", "description": "run fallback", "tool": "fallback",
             "depends_on": ["primary"], "condition": {"step_id": "primary", "status": "failed"}},
        ]})

        class FixedPlanner:
            def plan(self, *args, **kwargs):
                return plan

        controller = OrchestrationController(EventBus())
        engine = ExecutionEngine(planner=FixedPlanner(), executor=executor,
                                 planning_service=PlanningService(), orchestration_controller=controller)
        result = engine.run("recover with fallback", llm=object())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(calls, ["primary", "fallback"])


class RequestRoutingAndPlannerHardeningTests(unittest.TestCase):
    def test_long_conversational_topic_does_not_trigger_execution_engine(self):
        import json
        from types import SimpleNamespace
        from app.environment.request_understanding import RequestUnderstandingService

        fake_llm = SimpleNamespace(
            generate_for_task=lambda prompt, task: json.dumps(
                {
                    "goal": "Explain quantum entanglement in simple everyday terms",
                    "constraints": [],
                    "steps": [],
                    "dependencies": [],
                    "ambiguous": False,
                    "clarification_question": "",
                    "untrusted_references": [],
                    "is_memory_instruction": False,
                    "memory_content": "",
                    "is_complex": True,
                }
            )
        )
        svc = RequestUnderstandingService()
        res = svc.understand(
            "Can you explain to me in detail how quantum entanglement works and why scientists find it so fascinating?",
            llm=fake_llm,
        )
        self.assertFalse(res.is_complex)

    def test_planner_tolerates_markdown_fences_and_retries_once(self):
        import json
        from app.agents.planner import Planner

        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="list_folder",
                description="list",
                domain="filesystem",
                risk="read_only",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
                handler=lambda: {"items": []},
            )
        )
        executor = ToolOrchestrator(
            registry, permission_manager=PermissionManager(), event_bus_instance=EventBus()
        )
        calls = {"n": 0}

        class RetryLLM:
            def generate_for_task(self, prompt, task):
                calls["n"] += 1
                if calls["n"] == 1:
                    return "```json\n{\"bad\": true}\n```"
                return "```json\n" + json.dumps(
                    {
                        "goal": "list folder",
                        "steps": [
                            {
                                "id": "s1",
                                "description": "list",
                                "tool": "list_folder",
                                "arguments": {},
                            }
                        ],
                    }
                ) + "\n```"

        plan = Planner().plan("list folder", executor=executor, llm=RetryLLM())
        self.assertIsNotNone(plan)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(plan.steps), 1)

    def test_think_and_modular_skill_agent_tools(self):
        import tempfile
        from unittest.mock import patch
        from app.extensions.registry.skill_builder import SkillBuilder
        from app.tools.registry import orchestrator

        res_think = orchestrator.execute("think", {"thought": "step 1 then step 2"})
        self.assertTrue(res_think["ok"])
        self.assertTrue(res_think["recorded"])

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "app.extensions.registry.skill_builder.SkillBuilder",
                return_value=SkillBuilder(tmpdir),
            ):
                res_skill = orchestrator.execute(
                    "create_skill",
                    {"capability": "daily digest", "instructions": "Summarize inbox"},
                )
                self.assertTrue(res_skill["ok"])
                self.assertEqual(res_skill["id"], "skill-daily-digest")
                self.assertFalse(res_skill["enabled"])

                res_agent = orchestrator.execute(
                    "create_agent_profile",
                    {
                        "name": "researcher",
                        "role": "Web researcher",
                        "goal": "Find and summarize sources",
                        "allowed_tools": ["headless_search", "fetch_webpage"],
                    },
                )
                self.assertTrue(res_agent["ok"])
                self.assertEqual(res_agent["id"], "agent-researcher")
                self.assertFalse(res_agent["enabled"])

    def test_codeact_agent_hub_import_and_optimize_skill(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from app.agents.agent import CodingAgent, agent_hub
        from app.extensions.registry.skill_builder import SkillBuilder
        from app.tools.development_tools import codeact_python
        from app.tools.registry import orchestrator

        # 1. Sandboxed CodeAct execution
        res_code = codeact_python("print(6 * 7)")
        self.assertTrue(res_code["ok"])
        self.assertEqual(res_code["stdout"].strip(), "42")

        # Orchestrator enforces confirmation for arbitrary codeact_python
        gate = orchestrator.execute("codeact_python", {"code": "print(1)"})
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["status"], "confirmation_required")

        # 2. AgentHub agent-to-agent messaging & CodingAgent delegation
        coding = CodingAgent(orchestrator, enabled=True)
        agent_hub.register(coding)
        msg_res = orchestrator.execute(
            "agent_message",
            {"sender_id": "coordinator", "recipient_id": "coding_agent", "message": "check bug"},
        )
        self.assertTrue(msg_res["ok"])
        self.assertEqual(len(agent_hub.messages_for("coding_agent")), 1)

        # 3. Community SKILL.md import (local + SSRF/HTTPS check)
        with tempfile.TemporaryDirectory() as tmpdir:
            md_path = Path(tmpdir) / "SKILL.md"
            md_path.write_text(
                "---\nname: Pytest Helper\ndescription: Run focused tests\ncapabilities: testing, debugging\n---\nRun pytest -q.\n",
                encoding="utf-8",
            )
            with patch(
                "app.extensions.registry.skill_builder.SkillBuilder",
                return_value=SkillBuilder(tmpdir),
            ):
                imp = orchestrator.execute("import_skill", {"source": str(md_path)})
                self.assertTrue(imp["ok"])
                self.assertEqual(imp["id"], "skill-pytest-helper")
                self.assertFalse(imp["enabled"])

                blocked = orchestrator.execute("import_skill", {"source": "http://127.0.0.1/skill.md"})
                self.assertFalse(blocked["ok"])

        # 4. Prompt / skill optimization from traces
        with patch(
            "app.experience.learning.LearningEngine.optimize_skill_from_traces",
            return_value={
                "ok": True,
                "capability": "coding",
                "recommended_tool_order": ["read_file", "replace_text", "codeact_python"],
                "confidence": 0.9,
                "auto_activated": False,
            },
        ):
            opt = orchestrator.execute("optimize_skill", {"capability": "coding"})
            self.assertTrue(opt["ok"])
            self.assertEqual(opt["recommended_tool_order"][0], "read_file")
            self.assertFalse(opt["auto_activated"])

    def test_planner_normalizes_llm_quirks_and_assistant_falls_back_to_stream(self):
        import json
        from types import SimpleNamespace
        from app.agents.planner import Planner
        from app.core.assistant import VesperAssistant
        from app.tools.registry import get_tool_schemas

        # 1. CPU/RAM query matches get_system_status in top schemas
        schemas = get_tool_schemas("check CPU and RAM percentage used", limit=24)
        names = [s["function"]["name"] for s in schemas]
        self.assertIn("get_system_status", names)

        # 2. Planner normalizes step_id, tool_name, args, extra keys, empty verification
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                name="play_youtube",
                description="play",
                domain="browser",
                risk="normal",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}, "additionalProperties": False},
                handler=lambda query="": {"ok": True},
            )
        )
        executor = ToolOrchestrator(
            registry, permission_manager=PermissionManager(), event_bus_instance=EventBus()
        )
        quirky_llm = SimpleNamespace(
            generate_for_task=lambda p, t: json.dumps(
                {
                    "goal": "play GTA 6",
                    "notes": "extra key ignored",
                    "steps": [
                        {
                            "step_id": "s1",
                            "tool_name": "play_youtube",
                            "args": {"query": "GTA 6"},
                            "depends_on": None,
                            "verification": {},
                        }
                    ],
                }
            )
        )
        plan = Planner().plan("play GTA 6", executor=executor, llm=quirky_llm)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.steps[0].tool_name, "play_youtube")

        # 3. Assistant falls back to generate_stream when Planner produces no plan
        assistant = VesperAssistant(
            execution_engine=SimpleNamespace(
                handle_confirmation=lambda t: None,
                run=lambda *a, **kw: {
                    "ok": False,
                    "status": "failed",
                    "detail": "No valid authorized plan was produced",
                },
            ),
            request_understanding_service=SimpleNamespace(
                understand=lambda text, llm=None: SimpleNamespace(
                    goal=text,
                    ambiguous=False,
                    clarification_question="",
                    is_memory_instruction=False,
                    memory_content="",
                    context_kind="general",
                    is_complex=True,
                )
            ),
        )
        fake_llm = SimpleNamespace(
            generate_stream=lambda *a, **kw: iter(["Handled via native tool loop."])
        )
        from unittest.mock import MagicMock
        fake_conv = MagicMock()
        fake_conv.get_recent_history.return_value = []
        fake_conv.prepare_user_turn.return_value = 1
        fake_mem = MagicMock()
        fake_mem.build_context.return_value = ""
        out = "".join(
            assistant.respond_stream(
                fake_conv, fake_llm, fake_mem, "Open Chrome and play GTA 6"
            )
        )
        self.assertEqual(out, "Handled via native tool loop.")


if __name__ == "__main__":
    unittest.main()
