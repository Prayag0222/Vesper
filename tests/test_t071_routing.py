"""Focused tests for T07-1 conversational routing repair.

Verifies that VesperAssistant.respond_stream routes requests correctly:
- Ordinary conversation -> direct LLM response (no Planner).
- Simple action (steps, no dependencies) -> native tool calling (no Planner).
- Complex task (steps with declared dependencies) -> Planner / ExecutionEngine.
- Step count alone is not the complexity indicator (G1 fix).
- A small request with many steps does not enter Planner merely for that reason.
- A genuinely complex request with few steps can enter Planner (G2 fix).
- Ambiguous requests trigger clarification.
- Memory instructions preserve existing T-06 behaviour.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app.core.assistant import VesperAssistant
from app.conversation.service import ConversationService
from app.environment.request_understanding import RequestUnderstandingService
from app.memory.database import initialize_database
from app.memory.service import MemoryService
from app.memory.structured_service import StructuredMemoryService


class _DeterministicEmbeddings:
    def encode(self, text):
        lowered = str(text).casefold()
        if "status" in lowered or "system" in lowered:
            return [1.0, 0.0, 0.0]
        if "notepad" in lowered or "calculator" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class _ScriptedLLM:
    """Returns a scripted request_understanding payload, then generates text."""

    def __init__(self, understanding_payload, reply="Native tool response."):
        self.understanding_payload = understanding_payload
        self.reply = reply
        self.generate_for_task_calls = 0
        self.generate_stream_calls = 0

    def generate_for_task(self, messages, task, **kwargs):
        self.generate_for_task_calls += 1
        return self.understanding_payload

    def generate_stream(self, messages, memory_context="", **kwargs):
        self.generate_stream_calls += 1
        yield self.reply


class _RecordingExecutionEngine:
    """Records whether Planner/ExecutionEngine.run was invoked."""

    def __init__(self):
        self.run_calls = 0

    def handle_confirmation(self, text):
        return None

    def run(self, *args, **kwargs):
        self.run_calls += 1
        return {
            "status": "completed",
            "task_outcome": "succeeded",
            "detail": "planned",
        }


class _RecordingWorker:
    def __init__(self):
        self.extractions = []

    def wait_for_persistence(self):
        pass

    def submit_message(self, session_id, role, content):
        return None

    def submit_extraction(self, content, source_reference=None):
        self.extractions.append((content, source_reference))


class RoutingDecisionTests(unittest.TestCase):
    """Verify VesperAssistant.respond_stream routing decisions."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_patch = patch(
            "app.memory.database.DATABASE_PATH",
            Path(self.temp.name) / "routing.db",
        )
        self.embedding_patch = patch(
            "app.memory.service.EmbeddingService", _DeterministicEmbeddings
        )
        self.backup_patch = patch("app.memory.service.schedule_backup")
        self.db_patch.start()
        self.embedding_patch.start()
        self.backup_patch.start()
        initialize_database()
        self.memory = MemoryService()

    def tearDown(self):
        self.backup_patch.stop()
        self.embedding_patch.stop()
        self.db_patch.stop()
        self.temp.cleanup()

    def _make_payload(self, *, steps, dependencies, ambiguous=False,
                      clarification_question="", is_memory_instruction=False,
                      memory_content="", is_complex=False):
        return json.dumps({
            "goal": "routed goal",
            "steps": list(steps),
            "dependencies": list(dependencies),
            "ambiguous": ambiguous,
            "clarification_question": clarification_question,
            "untrusted_references": [],
            "is_memory_instruction": is_memory_instruction,
            "memory_content": memory_content,
            "is_complex": is_complex,
        })

    def test_ordinary_conversation_routes_directly_no_planner(self):
        """No steps -> direct LLM, no Planner invocation."""
        payload = self._make_payload(steps=[], dependencies=[])
        llm = _ScriptedLLM(payload, reply="Natural reply.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "could you please tell me what time it is right now",
        )
        self.assertEqual(reply, "Natural reply.")
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)

    def test_simple_action_steps_no_dependencies_native_tool_no_planner(self):
        """Steps present but no dependencies -> native tool calling, no Planner."""
        payload = self._make_payload(
            steps=["open notepad"], dependencies=[],
        )
        llm = _ScriptedLLM(payload, reply="Native tool response.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "I would like you to open notepad for me right now",
        )
        self.assertEqual(reply, "Native tool response.")
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)

    def test_simple_file_operation_steps_no_dependencies_native_tool_no_planner(self):
        """Simple file operation with steps but no dependencies -> native tool."""
        payload = self._make_payload(
            steps=["create file", "write text"], dependencies=[],
        )
        llm = _ScriptedLLM(payload, reply="Native tool response.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "please create a new file and write a note inside it",
        )
        self.assertEqual(reply, "Native tool response.")
        self.assertEqual(recorder.run_calls, 0)

    def test_complex_task_steps_with_dependencies_uses_native_tool_not_planner(self):
        """Dependent sequence uses native tool calling, not Planner (plan §3.2)."""
        payload = self._make_payload(
            steps=["open browser", "search query", "open result"],
            dependencies=["open browser"],
        )
        llm = _ScriptedLLM(payload, reply="Native tool response.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "open the browser, search for something, then open the best result",
        )
        self.assertEqual(reply, "Native tool response.")
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)

    def test_three_or_more_steps_without_dependencies_does_not_enter_planner(self):
        """Step count alone must not trigger Planner."""
        payload = self._make_payload(
            steps=["step one", "step two", "step three", "step four"],
            dependencies=[],
        )
        llm = _ScriptedLLM(payload, reply="Native tool response.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "I want you to do four independent things for me right now",
        )
        self.assertEqual(reply, "Native tool response.")
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)

    def test_two_steps_with_dependencies_uses_native_tool_not_planner(self):
        """Few steps with declared dependencies still use native tool calling."""
        payload = self._make_payload(
            steps=["read file", "write copy"],
            dependencies=["read file"],
        )
        llm = _ScriptedLLM(payload, reply="Native tool response.")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "please read a file and then write a copy of it",
        )
        self.assertEqual(reply, "Native tool response.")
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)

    def test_complex_open_ended_task_enters_planner(self):
        """Genuinely complex task (is_complex) routes to Planner/ExecutionEngine."""
        payload = self._make_payload(
            steps=["research", "compare", "write report"],
            dependencies=["research"],
            is_complex=True,
        )
        llm = _ScriptedLLM(payload, reply="planned")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        assistant.respond(
            conversation, llm, Mock(),
            "research quantum computing, compare approaches, then write a report",
        )
        self.assertEqual(recorder.run_calls, 1)

    def test_complex_task_without_steps_still_enters_planner(self):
        """is_complex alone triggers Planner even without declared steps."""
        payload = self._make_payload(
            steps=[], dependencies=[], is_complex=True,
        )
        llm = _ScriptedLLM(payload, reply="planned")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        assistant.respond(
            conversation, llm, Mock(),
            "please handle this open-ended research project for me right now",
        )
        self.assertEqual(recorder.run_calls, 1)

    def test_ambiguous_request_triggers_clarification(self):
        payload = (
            '{"goal": "unclear", "steps": [], "dependencies": [], '
            '"ambiguous": true, "clarification_question": "Which file?", '
            '"untrusted_references": [], "is_memory_instruction": false, '
            '"memory_content": ""}'
        )
        llm = _ScriptedLLM(payload, reply="clarified")
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(
            conversation, llm, Mock(),
            "I need you to please help me do this thing right now",
        )
        self.assertIn("Which file", reply)
        self.assertEqual(recorder.run_calls, 0)


class MemoryInstructionRoutingPreservedTests(unittest.TestCase):
    """Verify T-06 memory instruction behaviour is preserved after routing change."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_patch = patch(
            "app.memory.database.DATABASE_PATH",
            Path(self.temp.name) / "memory_routing.db",
        )
        self.embedding_patch = patch(
            "app.memory.service.EmbeddingService", _DeterministicEmbeddings
        )
        self.backup_patch = patch("app.memory.service.schedule_backup")
        self.db_patch.start()
        self.embedding_patch.start()
        self.backup_patch.start()
        initialize_database()
        self.memory = MemoryService()

    def tearDown(self):
        self.backup_patch.stop()
        self.embedding_patch.stop()
        self.db_patch.stop()
        self.temp.cleanup()

    def _assistant_with_engine(self):
        assistant = VesperAssistant(memory_service=self.memory)
        recorder = _RecordingExecutionEngine()
        assistant.execution_engine = recorder
        return assistant, recorder

    def test_memory_instruction_bypasses_planner_and_persists(self):
        payload = (
            '{"goal": "remember ram cpu for system status", "steps": ["a", "b", "c"], '
            '"dependencies": [], "ambiguous": false, "clarification_question": "", '
            '"untrusted_references": [], "is_memory_instruction": true, '
            '"memory_content": "if I ask for system status, show RAM and CPU"}'
        )
        llm = _ScriptedLLM(payload, reply="Got it. I'll remember that.")
        assistant, recorder = self._assistant_with_engine()
        conversation = ConversationService(self.memory, _RecordingWorker())
        memory_manager = Mock(
            structured_memory=StructuredMemoryService(
                embedding_service=self.memory.embedding_service,
            ),
        )
        response = assistant.respond(
            conversation, llm, memory_manager,
            "Remember that if I ask for system status, show RAM and CPU",
        )
        self.assertIn("remember", response.casefold())
        self.assertEqual(recorder.run_calls, 0)


class NativeToolCallingRegressionTests(unittest.TestCase):
    """Regression tests for native tool calling through OllamaClient."""

    def test_understanding_service_returns_steps_and_dependencies(self):
        """RequestUnderstandingService populates steps and dependencies fields."""
        service = RequestUnderstandingService()
        llm = _ScriptedLLM(
            '{"goal": "open file then read it", "steps": ["open file", "read it"], '
            '"dependencies": ["open file"], "ambiguous": false, '
            '"clarification_question": "", "untrusted_references": [], '
            '"is_memory_instruction": false, "memory_content": ""}'
        )
        result = service.understand("open a file then read it", llm)
        self.assertEqual(result.steps, ("open file", "read it"))
        self.assertEqual(result.dependencies, ("open file",))
        self.assertFalse(result.is_memory_instruction)
        self.assertFalse(result.is_complex)

    def test_understanding_service_parses_is_complex_from_existing_llm_call(self):
        """No extra LLM call: is_complex parsed from existing understand() payload."""
        service = RequestUnderstandingService()
        llm = _ScriptedLLM(
            '{"goal": "research and write report", "steps": ["research", "write"], '
            '"dependencies": ["research"], "ambiguous": false, '
            '"clarification_question": "", "untrusted_references": [], '
            '"is_memory_instruction": false, "memory_content": "", "is_complex": true}'
        )
        result = service.understand(
            "research quantum computing and write a comprehensive report for me", llm,
        )
        self.assertTrue(result.is_complex)
        self.assertEqual(result.steps, ("research", "write"))
        self.assertEqual(llm.generate_for_task_calls, 1)


if __name__ == "__main__":
    unittest.main()
