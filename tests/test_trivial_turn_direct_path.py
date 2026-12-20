from pathlib import Path

import sys
import unittest
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

from app.core.assistant import VesperAssistant
from app.conversation.service import ConversationService


class _RecordingExecutionEngine:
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


class _UnderstandingLLM:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.generate_for_task_calls = 0
        self.generate_stream_calls = 0
        self.extraction_calls = 0

    def generate_for_task(self, messages, task, **kwargs):
        self.generate_for_task_calls += 1
        return self.payloads.pop(0)

    def generate_stream(self, messages, memory_context="", **kwargs):
        self.generate_stream_calls += 1
        yield "Good morning, sir."


class TrivialTurnTests(unittest.TestCase):
    """Greetings and trivial conversational turns use a direct path.

    Directive §Workstream 1: no planner, no redundant understanding/classifier
    calls, and no memory extraction on trivial turns.
    """

    def setUp(self):
        self.memory = Mock(get_context=Mock(return_value=""))
        self.memory.session_id = "s1"
        self.conversation = ConversationService(self.memory, _RecordingWorker())
        self.recorder = _RecordingExecutionEngine()
        self.assistant = VesperAssistant()
        self.assistant.execution_engine = self.recorder

    def _scripted(self, payload):
        return _UnderstandingLLM([json.dumps(payload)])

    def test_greeting_direct_path_no_planner_no_extraction(self):
        llm = self._scripted({
            "goal": "greeting",
            "steps": [],
            "dependencies": [],
            "ambiguous": False,
            "clarification_question": "",
            "untrusted_references": [],
            "is_memory_instruction": False,
            "memory_content": "",
            "is_complex": False,
        })
        reply = self.assistant.respond(
            self.conversation, llm, Mock(), "hey vesper"
        )
        self.assertEqual(reply, "Good morning, sir.")
        self.assertEqual(self.recorder.run_calls, 0, "Planner must not run for a greeting")
        self.assertEqual(llm.generate_stream_calls, 1, "Exactly one generate_stream call")
        # Short greetings short-circuit understanding without an LLM call
        # (directive §2.6: no redundant understanding calls for ordinary convo).
        self.assertEqual(llm.generate_for_task_calls, 0)

    def test_trivial_turn_no_memory_extraction(self):
        """A greeting must not trigger background memory extraction."""
        worker = _RecordingWorker()
        conversation = ConversationService(self.memory, worker)
        llm = self._scripted({
            "goal": "greeting",
            "steps": [],
            "dependencies": [],
            "ambiguous": False,
            "clarification_question": "",
            "untrusted_references": [],
            "is_memory_instruction": False,
            "memory_content": "",
            "is_complex": False,
        })
        self.assistant.respond(conversation, llm, Mock(), "hello")
        self.assertEqual(
            worker.extractions, [], "No extraction submitted for a trivial turn"
        )

    def test_substantive_turn_still_submits_extraction(self):
        """Extraction only happens for substantive turns, not greetings."""
        worker = _RecordingWorker()
        conversation = ConversationService(self.memory, worker)
        llm = self._scripted({
            "goal": "remember preference",
            "steps": [],
            "dependencies": [],
            "ambiguous": False,
            "clarification_question": "",
            "untrusted_references": [],
            "is_memory_instruction": True,
            "memory_content": "Prefers concise technical explanations.",
            "is_complex": False,
        })
        self.assistant.respond(
            conversation,
            llm,
            Mock(structured_memory=Mock()),
            "Remember that I prefer concise technical explanations.",
        )
        self.assertEqual(
            worker.extractions,
            [("Remember that I prefer concise technical explanations.", None)],
            "Substantive memory instruction should still be extracted",
        )


if __name__ == "__main__":
    unittest.main()
