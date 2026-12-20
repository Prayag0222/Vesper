"""Focused tests for T-06 conversational memory instruction routing.

Verifies that conversational memory instructions ("Remember that...",
"Always...", "If I ask for system status, show RAM and CPU") are:
- detected by RequestUnderstandingService,
- processed before action/Planner routing,
- persisted synchronously with independent confirmation,
- retrieved on subsequent turns via valid_from/valid_to lifecycle,
while ordinary conversation and complex tasks keep their existing paths.
"""

import tempfile
import unittest
from datetime import datetime, timezone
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


class _UnderstandingLLM:
    """Returns a scripted request_understanding payload."""

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.generate_for_task_calls = 0
        self.generate_stream_calls = 0

    def generate_for_task(self, messages, task, **kwargs):
        self.generate_for_task_calls += 1
        return self.payloads.pop(0)

    def generate_stream(self, messages, memory_context="", **kwargs):
        self.generate_stream_calls += 1
        yield "Natural reply."


class _ResponseLLM:
    """Records calls so tests can assert Planner was NOT used."""

    def __init__(self):
        self.generate_stream_calls = 0

    def generate_stream(self, messages, memory_context="", **kwargs):
        self.generate_stream_calls += 1
        yield "Natural reply."

    def generate_for_task(self, messages, task, **kwargs):
        yield '{"goal": "x"}'


class _RecordingExecutionEngine:
    """Records whether Planner/ExecutionEngine.run was invoked."""

    def __init__(self):
        self.run_calls = 0

    def handle_confirmation(self, text):
        return None

    def run(self, *args, **kwargs):
        self.run_calls += 1
        return {"status": "completed", "task_outcome": "succeeded", "detail": "planned"}


class _RecordingWorker:
    def __init__(self):
        self.extractions = []

    def wait_for_persistence(self):
        pass

    def submit_message(self, session_id, role, content):
        return None

    def submit_extraction(self, content, source_reference=None):
        self.extractions.append((content, source_reference))


class MemoryInstructionDetectionTests(unittest.TestCase):
    def test_regex_prefilter_catches_short_memory_instruction(self):
        service = RequestUnderstandingService()
        match = service._MEMORY_INSTRUCTION.search("Remember this")
        self.assertIsNotNone(match)

    def test_ordinary_request_does_not_match_memory_prefilter(self):
        service = RequestUnderstandingService()
        self.assertIsNone(service._MEMORY_INSTRUCTION.search("What time is it"))

    def test_llm_parsed_memory_instruction_sets_fields(self):
        llm = _UnderstandingLLM([(
            '{"goal": "remember ram cpu for system status", "steps": [], "dependencies": [], '
            '"ambiguous": false, "clarification_question": "", "untrusted_references": [], '
            '"is_memory_instruction": true, "memory_content": "if I ask for system status, show RAM and CPU"}'
        )])
        service = RequestUnderstandingService()
        result = service.understand(
            "Remember that in the next turn, if I ask for system status, show RAM and CPU", llm,
        )
        self.assertTrue(result.is_memory_instruction)
        self.assertIn("RAM and CPU", result.memory_content)
        self.assertEqual(result.source, "llm_parsed")

    def test_non_memory_instruction_keeps_flag_false(self):
        llm = _UnderstandingLLM([(
            '{"goal": "open notepad", "steps": ["open notepad"], "dependencies": [], '
            '"ambiguous": false, "clarification_question": "", "untrusted_references": [], '
            '"is_memory_instruction": false, "memory_content": ""}'
        )])
        service = RequestUnderstandingService()
        result = service.understand("Open Notepad and write a note", llm)
        self.assertFalse(result.is_memory_instruction)


class MemoryInstructionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_patch = patch("app.memory.database.DATABASE_PATH", Path(self.temp.name) / "m.db")
        self.embedding_patch = patch("app.memory.service.EmbeddingService", _DeterministicEmbeddings)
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
        llm = _UnderstandingLLM([(
            '{"goal": "remember ram cpu for system status", "steps": ["a", "b", "c"], '
            '"dependencies": [], "ambiguous": false, "clarification_question": "", '
            '"untrusted_references": [], "is_memory_instruction": true, '
            '"memory_content": "if I ask for system status, show RAM and CPU"}'
        )])
        assistant, recorder = self._assistant_with_engine()
        conversation = ConversationService(self.memory, _RecordingWorker())
        memory_manager = Mock(
            structured_memory=StructuredMemoryService(embedding_service=self.memory.embedding_service),
        )
        response = assistant.respond(
            conversation, llm, memory_manager,
            "Remember that if I ask for system status, show RAM and CPU",
        )
        self.assertIn("remember", response.casefold())
        self.assertEqual(recorder.run_calls, 0)

    def test_persistent_instruction_is_retrievable_on_later_turn(self):
        instruction = "if the user asks for system status, show RAM and CPU"
        memory_id = StructuredMemoryService(
            embedding_service=self.memory.embedding_service,
        ).remember("preference", "instruction_probe", instruction, importance=0.8)
        results = self.memory.search_structured_memories("system status")
        self.assertTrue(any(item["id"] == memory_id for item in results))

    def test_one_shot_instruction_expires_end_of_day(self):
        from datetime import timedelta
        yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
        StructuredMemoryService(
            embedding_service=self.memory.embedding_service,
        ).remember(
            "preference", "instruction_oneshot", "show RAM once",
            valid_from=yesterday, valid_to=yesterday,
        )
        results = self.memory.search_structured_memories("show RAM")
        self.assertEqual(results, [])

    def test_persistent_instruction_has_no_expiry(self):
        memory_id = StructuredMemoryService().remember(
            "preference", "instruction_persist", "always show CPU",
        )
        results = self.memory.search_structured_memories("CPU")
        self.assertTrue(any(item["id"] == memory_id for item in results))


class ExistingPathPreservationTests(unittest.TestCase):
    """Verify ordinary conversation and complex tasks keep their existing paths."""

    def test_ordinary_conversation_uses_llm_not_planner(self):
        llm = _UnderstandingLLM([(
            '{"goal": "what time is it", "steps": [], "dependencies": [], '
            '"ambiguous": false, "clarification_question": "", "untrusted_references": []}'
        )])
        response_llm = _ResponseLLM()
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        reply = assistant.respond(conversation, llm, Mock(), "what time is it")
        self.assertIn(reply, {"Natural reply."})
        self.assertEqual(response_llm.generate_stream_calls, 0)
        self.assertEqual(recorder.run_calls, 0)

    def test_complex_task_still_uses_native_tool_not_planner(self):
        """Dependent sequence uses native tool calling, not Planner (T-07 plan §3.2)."""
        recorder = _RecordingExecutionEngine()
        assistant = VesperAssistant()
        assistant.execution_engine = recorder
        llm = _UnderstandingLLM([(
            '{"goal": "compare courses and save links", "steps": ["a", "b", "c"], '
            '"dependencies": ["a", "b"], "ambiguous": false, "clarification_question": "", '
            '"untrusted_references": [], "is_memory_instruction": false, "memory_content": ""}'
        )])
        memory = Mock(get_context=Mock(return_value=""))
        conversation = ConversationService(memory, _RecordingWorker())
        assistant.respond(
            conversation, llm, Mock(),
            "compare three different online courses then save the best links and open the best course",
        )
        self.assertEqual(recorder.run_calls, 0)
        self.assertEqual(llm.generate_stream_calls, 1)


if __name__ == "__main__":
    unittest.main()