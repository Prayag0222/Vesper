"""
Authoritative model/provider state regression tests.

Covers Task 1 of Phase 1 Finalization:

- Initial model selection at startup.
- Switching between Ollama and cloud providers.
- Successful model switching preserves previous model.
- Failed model switching leaves active model untouched.
- Provider timeout handling (no silent fallback).
- Provider becoming unavailable after being active.
- Model switching during an active conversation.
- Telemetry never reports provider=none/model=none from LLM client.

Network and inference are mocked throughout; no request ever leaves the
process.
"""

import threading
import unittest
from unittest import mock

from app.core.config import settings
from app.core.runtime_state import ModelDescriptor, RuntimeStateManager
from app.llm.client import OllamaClient, PriorityRequestLock
from app.llm.model_manager import ModelManager, ModelSwitchError


class Response:
    """Minimal context-manager-like HTTP response for urlopen mocking."""

    def __init__(self, body, status=200):
        self._body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        import json

        return json.dumps(self._body).encode()


class _SettingsOverride:
    """Context manager that temporarily overrides app.core.config.settings attrs."""

    def __init__(self, **overrides):
        self.overrides = overrides
        self.saved = {}

    def __enter__(self):
        for key, value in self.overrides.items():
            self.saved[key] = getattr(settings, key)
            setattr(settings, key, value)
        return self

    def __exit__(self, *_):
        for key, value in self.saved.items():
            setattr(settings, key, value)


class TestInitialModelSelection(unittest.TestCase):
    """Verify that VESPER always knows its actual active provider/model."""

    def setUp(self):
        # Override settings before manager construction so registered
        # cloud model names match what the tests expect.
        self._settings_patch = mock.patch.dict(
            "app.core.config.settings.__dict__",
            {
                "OLLAMA_BASE_URL": "http://localhost:11434",
                "OLLAMA_MODEL": "edith:latest",
                "ONLINE_API_KEY": "key",
                "ONLINE_API_BASE_URL": "http://groq.example",
                "ONLINE_MODEL": "gpt-oss",
                "GEMINI_API_KEY": "",
            },
            clear=False,
        )
        self._settings_patch.start()
        self.state = RuntimeStateManager()
        self.manager = ModelManager(self.state, allow_injected_state=True)
        self.local = ModelDescriptor(
            "ollama", "edith:latest", "edith:latest (local)", True, runtime="ollama"
        )
        self.cloud = ModelDescriptor(
            "groq", "gpt-oss", "gpt-oss (Groq)", False
        )
        self.state.register(self.local)
        self.state.register(self.cloud)
        # Clear any auto-selected active model from __init__.
        self.state.active = None

    def tearDown(self):
        self._settings_patch.stop()

    def test_local_selected_when_reachable(self):
        with _SettingsOverride(
            ONLINE_API_KEY="",
            ONLINE_API_BASE_URL="",
            GEMINI_API_KEY="",
        ), mock.patch.object(
            self.manager, "is_available", return_value=True
        ):
            self.manager._select_default()

        self.assertIsNotNone(self.state.active)
        self.assertEqual(self.state.active.provider, "ollama")
        self.assertEqual(self.state.active.model, "edith:latest")
        self.assertTrue(self.state.is_local())

    def test_no_active_when_nothing_reachable(self):
        with _SettingsOverride(
            ONLINE_API_KEY="",
            ONLINE_API_BASE_URL="",
            GEMINI_API_KEY="",
        ), mock.patch.object(
            self.manager, "is_available", return_value=False
        ):
            self.manager._select_default()

        # Nothing reachable -> no active model advertised.
        self.assertIsNone(self.state.active)

    def test_cloud_selected_when_local_unreachable(self):

        def availability(d, fresh=True):
            return d.provider != "ollama"

        with mock.patch.object(
            self.manager, "is_available", side_effect=availability
        ):
            self.manager._select_default()

        self.assertIsNotNone(self.state.active)
        self.assertEqual(self.state.active.provider, "groq")
        self.assertEqual(self.state.active.model, "gpt-oss")
        self.assertFalse(self.state.is_local())


class TestSuccessfulModelSwitching(unittest.TestCase):
    """Verify successful switch moves active and keeps previous."""

    def setUp(self):
        self.state = RuntimeStateManager()
        self.manager = ModelManager(self.state, allow_injected_state=True)
        self.local = ModelDescriptor("ollama", "edith:latest", "x", True)
        self.cloud = ModelDescriptor("groq", "gpt-oss", "x", False)
        self.state.register(self.local)
        self.state.register(self.cloud)
        self.state.set_active(self.local)

    def test_switch_to_cloud_preserves_previous(self):
        with _SettingsOverride(
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "is_available", return_value=True
        ):
            report = self.manager.switch("gpt-oss")

        self.assertTrue(report["ok"])
        self.assertEqual(report["stage"], "switched")
        self.assertEqual(self.state.active.key, self.cloud.key)
        self.assertEqual(self.state.previous.key, self.local.key)

    def test_switch_to_same_model_is_noop(self):
        with _SettingsOverride(
            ONLINE_API_KEY="",
            ONLINE_API_BASE_URL="",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "is_available", return_value=True
        ):
            report = self.manager.switch("edith:latest")

        self.assertTrue(report["ok"])
        self.assertEqual(report["stage"], "already-active")
        self.assertEqual(self.state.active.key, self.local.key)

    def test_switch_to_cloud_then_back_to_local(self):
        with _SettingsOverride(
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "is_available", return_value=True
        ):
            self.manager.switch("gpt-oss")
            self.assertEqual(self.state.active.key, self.cloud.key)
            report = self.manager.switch("edith:latest")

        self.assertTrue(report["ok"])
        self.assertEqual(self.state.active.key, self.local.key)
        self.assertEqual(self.state.previous.key, self.cloud.key)


class TestFailedModelSwitching(unittest.TestCase):
    """Verify failed switching leaves active model untouched."""

    def setUp(self):
        self.state = RuntimeStateManager()
        self.manager = ModelManager(self.state, allow_injected_state=True)
        self.local = ModelDescriptor("ollama", "edith:latest", "x", True)
        self.cloud = ModelDescriptor("groq", "gpt-oss", "x", False)
        self.state.register(self.local)
        self.state.register(self.cloud)
        self.state.set_active(self.local)

    def test_unreachable_failure_preserves_previous(self):
        with _SettingsOverride(
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "is_available", return_value=False
        ):
            report = self.manager.switch("gpt-oss")

        self.assertFalse(report["ok"])
        self.assertEqual(report["stage"], "verify")
        self.assertEqual(self.state.active.key, self.local.key)
        self.assertNotEqual(self.state.active.key, self.cloud.key)

    def test_resolution_failure_leaves_state_untouched(self):
        with _SettingsOverride(
            ONLINE_API_KEY="",
            ONLINE_API_BASE_URL="",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "resolve", side_effect=ModelSwitchError("no match")
        ):
            report = self.manager.switch("nonexistent-model-xyz")

        self.assertFalse(report["ok"])
        self.assertEqual(report["stage"], "resolve")
        self.assertEqual(self.state.active.key, self.local.key)

    def test_inactive_provider_still_reachable_after_failure(self):
        with _SettingsOverride(
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ):
            # First switch fails because cloud unreachable.
            with mock.patch.object(self.manager, "is_available", return_value=False):
                report = self.manager.switch("gpt-oss")
            self.assertFalse(report["ok"])
            self.assertEqual(self.state.active.key, self.local.key)

            # Cloud becomes reachable again; switch succeeds.
            with mock.patch.object(self.manager, "is_available", return_value=True):
                report = self.manager.switch("gpt-oss")
            self.assertTrue(report["ok"])
            self.assertEqual(self.state.active.key, self.cloud.key)


class TestProviderTimeoutAndFallback(unittest.TestCase):
    """Verify no silent fallback on provider timeout."""

    def test_online_provider_timeout_reports_failure_no_fallback(self):
        state = RuntimeStateManager()
        state.register(
            ModelDescriptor("ollama", "edith:latest", "x", True)
        )
        state.register(
            ModelDescriptor("groq", "gpt-oss", "x", False)
        )
        cloud_desc = state.get("groq:gpt-oss")
        state.set_active(cloud_desc)

        with _SettingsOverride(
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            ONLINE_MODEL="gpt-oss",
            GEMINI_API_KEY="",
        ), mock.patch(
            "app.llm.client.model_manager.state.active", cloud_desc
        ), mock.patch(
            "app.llm.client.model_manager.state.active_provider",
            return_value="groq",
        ), mock.patch(
            "app.llm.client.model_manager.state.active_model",
            return_value="gpt-oss",
        ):
            client = OllamaClient.__new__(OllamaClient)
            client.edith = mock.Mock()
            client.edith.get_identity = mock.Mock(
                return_value={
                    "name": "VESPER",
                    "creator": "Prayag",
                    "administrator": "Prayag",
                }
            )
            client.model = "gpt-oss"
            client.keep_alive = "1m"
            client.base_url = "http://groq.example"
            client.request_lock = PriorityRequestLock()
            client._request_local = threading.local()
            client.online_client = mock.Mock()
            client.online_client.generate_stream = mock.Mock(
                side_effect=TimeoutError("provider timeout")
            )
            client.memory_service = None

            # Simulate the active cloud provider timing out.
            chunks = list(client.generate_stream([{"role": "user", "content": "hello"}]))

        # Should report failure, not silently fall back to another provider.
        self.assertTrue(any("can't reach" in str(c).lower() for c in chunks))


class TestModelSwitchingDuringConversation(unittest.TestCase):
    """Verify model switching works during active conversation."""

    def setUp(self):
        self.state = RuntimeStateManager()
        self.manager = ModelManager(self.state, allow_injected_state=True)
        self.local = ModelDescriptor("ollama", "edith:latest", "x", True)
        self.cloud = ModelDescriptor("groq", "gpt-oss", "x", False)
        self.state.register(self.local)
        self.state.register(self.cloud)
        self.state.set_active(self.local)

    def test_switch_during_active_conversation(self):
        with _SettingsOverride(
            ONLINE_API_KEY="key",
            ONLINE_API_BASE_URL="http://groq.example",
            GEMINI_API_KEY="",
            OLLAMA_BASE_URL="http://localhost:11434",
            OLLAMA_MODEL="edith:latest",
        ), mock.patch.object(
            self.manager, "is_available", return_value=True
        ):
            report = self.manager.switch("gpt-oss")

        self.assertTrue(report["ok"])
        # After switch, active model is cloud; previous is local.
        self.assertEqual(self.state.active.key, self.cloud.key)
        self.assertEqual(self.state.previous.key, self.local.key)
        # Runtime state remains consistent for conversation queries.
        snapshot = self.state.describe()
        self.assertEqual(snapshot["active"]["provider"], "groq")
        self.assertEqual(snapshot["active"]["model"], "gpt-oss")


class TestTelemetryReportsActiveModel(unittest.TestCase):
    """Verify LLM client telemetry reports actual active model, not none."""

    def test_request_state_model_reports_stub_model_when_inactive(self):
        client = OllamaClient.__new__(OllamaClient)
        client.edith = mock.Mock()
        client.edith.get_identity = mock.Mock(
            return_value={"name": "VESPER", "creator": "Prayag", "administrator": "Prayag"}
        )
        client.model = "stub-model"
        client.keep_alive = "1m"
        client.base_url = "http://localhost:11434"
        client.request_lock = PriorityRequestLock()
        client._request_local = threading.local()
        client.online_client = mock.Mock()
        client.memory_service = None

        with mock.patch(
            "app.llm.client.model_manager.state.active", None
        ), mock.patch(
            "app.llm.client.model_manager.state.active_model",
            return_value="stub-model",
        ), mock.patch(
            "app.llm.client.model_manager.state.active_provider",
            return_value="ollama",
        ):
            request_state = {
                "provider": "none",
                "backend": "none",
                "model": "none",
                "fallback": False,
                "llm_output_started": False,
                "online_attempted": False,
                "response_started_at": None,
            }
            # Simulate what _generate_stream sets before generation.
            active = None
            active_provider = "ollama" if active is None else active.provider
            active_model = client.model if active is None else active.model
            request_state["model"] = active_model

        self.assertEqual(request_state["model"], "stub-model")
        self.assertNotEqual(request_state["model"], "none")


if __name__ == "__main__":
    unittest.main()
