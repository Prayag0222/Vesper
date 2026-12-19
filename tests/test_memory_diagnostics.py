import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

from app.core.assistant import VesperAssistant
from app.llm.client import OllamaClient, PriorityRequestLock
from app.core.runtime_state import ModelDescriptor
from app.memory.extractor import MemoryExtractor
from app.memory.manager import MemoryManager
from app.memory.workers.extraction_worker import ExtractionWorker
from llm.online_client import OnlineLLMClient


class _BadJsonLLM:
    def generate(self, messages):
        return "not json"


class _Response:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        yield json.dumps({
            "message": {"content": "Local response."},
            "done": True,
        }).encode("utf-8")


class MemoryDiagnosticsTests(unittest.TestCase):
    def test_online_provider_logs_actual_backend_and_fallback(self):
        client = OnlineLLMClient.__new__(OnlineLLMClient)
        client.model = "groq-test-model"
        client.gemini_model = "gemini-test-model"
        client._provider_order = Mock(return_value=["groq", "gemini"])
        client._groq_request = Mock(side_effect=RuntimeError("offline"))
        client._gemini_request = Mock(return_value=("ok", []))
        state = {}

        with self.assertLogs("llm.online_client", level="INFO") as captured:
            output = list(client.generate_stream(
                [{"role": "user", "content": "extract"}],
                task="memory_extraction",
                request_state=state,
            ))

        log_output = " ".join(captured.output)
        self.assertIn("backend=groq model=groq-test-model", log_output)
        self.assertIn("task=memory_extraction fallback=false status=failed", log_output)
        self.assertIn("backend=gemini model=gemini-test-model", log_output)
        self.assertIn("task=memory_extraction fallback=true status=success", log_output)
        self.assertEqual(output, ["ok"])
        self.assertEqual(state["backend"], "gemini")
        self.assertEqual(state["model"], "gemini-test-model")

    def test_local_provider_and_response_performance_log_use_actual_model(self):
        client = OllamaClient.__new__(OllamaClient)
        client.edith = VesperAssistant()
        client.model = "llama-local-test"
        client.keep_alive = "1m"
        client.base_url = "http://localhost:11434"
        client.request_lock = PriorityRequestLock()
        client._request_local = threading.local()
        client.online_client = Mock()
        client.online_client.is_configured.return_value = False

        # Mock the authoritative active model so the stub model (not the real
        # active model) is reported in telemetry.
        active_descriptor = ModelDescriptor(
            provider="ollama", model="llama-local-test", display_name="llama-local-test (local)",
            local=True, runtime="ollama",
        )
        with (
            patch("app.llm.client.settings.HYBRID_ONLINE_ENABLED", False),
            patch("app.llm.client.orchestrator.fast_route", return_value=None),
            patch("app.llm.client.get_tool_schemas", return_value=[]),
            patch("app.llm.client.urllib.request.urlopen", return_value=_Response()),
            patch("app.llm.client.model_manager.state.active", active_descriptor),
            self.assertLogs("app.llm.client", level="INFO") as captured,
        ):
            output = list(client.generate_stream([
                {"role": "user", "content": "Hello"},
            ]))

        log_output = " ".join(captured.output)
        self.assertEqual(output, ["Local response."])
        self.assertIn(
            "[LLM] provider=ollama model=llama-local-test task=response "
            "fallback=false status=selected",
            log_output,
        )
        self.assertRegex(
            log_output,
            r"\[PERF\] request_id=[\w-]+ response_total=[\d.]+ms first_token=[\d.]+ms "
            r"provider=ollama model=llama-local-test",
        )

    def test_extraction_logs_counts_and_failure_without_false_success(self):
        manager = MemoryManager.__new__(MemoryManager)
        manager.extractor = MemoryExtractor(_BadJsonLLM())
        manager.structured_memory = Mock()
        worker = ExtractionWorker(manager)

        with self.assertLogs("app.memory.workers.extraction_worker", "INFO") as captured:
            with self.assertRaises(ValueError):
                worker.process(
                    "durable preference",
                    queued_at=time.monotonic() - 0.01,
                )

        log_output = " ".join(captured.output)
        self.assertIn("extracted=0 saved=0 status=failed", log_output)
        self.assertNotIn("status=success", log_output)
        manager.structured_memory.remember.assert_not_called()

        manager.process_message = Mock(return_value=[{"id": 1}, {"id": 2}])
        manager.last_extraction_stats = {"extracted": 3, "saved": 2}
        with self.assertLogs("app.memory.workers.extraction_worker", "INFO") as captured:
            worker.process("three facts")
        self.assertIn("extracted=3 saved=2 status=success", " ".join(captured.output))


if __name__ == "__main__":
    unittest.main()
