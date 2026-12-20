from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.assistant import VesperAssistant
from app.core.orchestration_controller import TaskStatus
from app.llm.client import OllamaClient


class _ClosableStream:
    def __init__(self, chunks, on_yield=None):
        self._chunks = list(chunks)
        self._on_yield = on_yield
        self.closed = False

    def __iter__(self):
        for idx, chunk in enumerate(self._chunks):
            if self._on_yield is not None:
                self._on_yield(idx, chunk)
            yield chunk

    def close(self):
        self.closed = True


class _FakeConversation:
    def __init__(self):
        self.session_id = "test-session"
        self.memory_service = None
        self.user_messages = []
        self.assistant_messages = []

    def wait_for_persistence(self):
        pass

    def add_user_message(self, text):
        self.user_messages.append(text)
        return "u-1"

    def build_messages(self):
        return [{"role": "user", "content": self.user_messages[-1]}]

    def add_assistant_message(self, text):
        self.assistant_messages.append(text)
        return "a-1"

    def process_user_memory(self, *args, **kwargs):
        pass


class _FakeUnderstanding:
    def understand(self, user_input, llm):
        return SimpleNamespace(
            is_memory_instruction=False,
            memory_content=None,
            intent="conversation",
            requires_tools=False,
            requires_planning=False,
            is_ambiguous=False,
            is_complex=False,
            ambiguous=False,
            clarification_question=None,
            context_kind="general",
            tool_name=None,
            tool_args=None,
        )


def _make_assistant() -> VesperAssistant:
    assistant = object.__new__(VesperAssistant)
    assistant.execution_engine = MagicMock()
    assistant.execution_engine.handle_confirmation.return_value = None
    assistant.request_understanding_service = _FakeUnderstanding()
    assistant.orchestration_controller = MagicMock()
    assistant.orchestration_controller.start_task.return_value = SimpleNamespace(
        task_id="t-1", status=TaskStatus.RUNNING, metadata={}
    )
    assistant.runtime_state = MagicMock()
    assistant.runtime_state.active_provider.return_value = "ollama"
    assistant.runtime_state.active_model.return_value = "test-model"
    assistant.get_memory_context = lambda *a, **kw: ""
    assistant._is_trivial_turn = lambda *a, **kw: True
    return assistant


class OllamaClientCancellationTests(unittest.TestCase):
    def test_cancellation_during_local_and_online_streaming_closes_stream_and_allows_fresh_turn(self):
        client = OllamaClient.__new__(OllamaClient)
        client.request_lock = threading.RLock()
        client._request_local = threading.local()

        cancel = threading.Event()
        stream = _ClosableStream(
            ["tok1 ", "tok2 ", "tok3 "],
            on_yield=lambda idx, _: cancel.set() if idx == 1 else None,
        )
        client._generate_stream = lambda *a, **kw: stream

        out = list(
            client.generate_stream(
                [{"role": "user", "content": "hi"}],
                cancel_event=cancel,
            )
        )
        self.assertEqual(out, ["tok1 "])
        self.assertTrue(stream.closed)

        # Fresh turn after cancellation must succeed without lock contention.
        fresh_stream = _ClosableStream(["fresh ", "reply"])
        client._generate_stream = lambda *a, **kw: fresh_stream
        fresh_out = list(client.generate_stream([{"role": "user", "content": "next"}]))
        self.assertEqual(fresh_out, ["fresh ", "reply"])
        self.assertTrue(fresh_stream.closed)

    def test_cancellation_while_waiting_for_next_token(self):
        client = OllamaClient.__new__(OllamaClient)
        client.request_lock = threading.RLock()
        client._request_local = threading.local()

        gate = threading.Event()
        cancel = threading.Event()

        def _waiting_gen(*args, **kwargs):
            yield "first "
            gate.wait(timeout=1.0)
            yield "should_not_emit"

        client._generate_stream = _waiting_gen

        received = []

        def _consume():
            for tok in client.generate_stream([{"role": "user", "content": "hi"}], cancel_event=cancel):
                received.append(tok)

        t = threading.Thread(target=_consume)
        t.start()
        cancel.set()
        gate.set()
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertNotIn("should_not_emit", received)


class AssistantRespondStreamCancellationTests(unittest.TestCase):
    def test_cancelled_partial_output_not_persisted_and_stream_closed(self):
        assistant = _make_assistant()
        conv = _FakeConversation()
        cancel = threading.Event()

        stream = _ClosableStream(
            ["Hello ", "world ", "more"],
            on_yield=lambda idx, _: cancel.set() if idx == 1 else None,
        )
        llm = MagicMock()
        llm.generate_stream.return_value = stream

        chunks = list(
            assistant.respond_stream(
                conv, llm, None, "hello", cancel_event=cancel
            )
        )
        self.assertEqual(chunks, ["Hello "])
        self.assertTrue(stream.closed)
        self.assertEqual(conv.assistant_messages, [])
        assistant.orchestration_controller.update_task_status.assert_called_with(
            assistant.orchestration_controller.start_task.return_value,
            TaskStatus.CANCELLED,
        )

    def test_normal_response_without_cancellation_persists_assistant_message(self):
        assistant = _make_assistant()
        conv = _FakeConversation()
        stream = _ClosableStream(["Hello ", "Sir."])
        llm = MagicMock()
        llm.generate_stream.return_value = stream

        chunks = list(assistant.respond_stream(conv, llm, None, "hello"))
        self.assertEqual(chunks, ["Hello ", "Sir."])
        self.assertEqual(conv.assistant_messages, ["Hello Sir."])
        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
