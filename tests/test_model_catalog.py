"""
Dynamic Model Catalog foundation tests.

Covers behaviour added to the existing IA-03/Phase 4 registry foundation:

- discovery-result cache (refreshes reuse results within TTL, force bypasses)
- added / removed model delta reporting between refreshes
- metadata_source and supports_streaming population from live provider APIs
- offline operation (unreachable providers handled gracefully)
- live Ollama discovery (skipped when Ollama is not running)

Network and inference are mocked throughout unless Ollama is live; no request
leaves the process for mocked tests.
"""

import json
import unittest
from unittest import mock

from app.core.runtime_state import ModelDescriptor, RuntimeStateManager
from app.llm.model_manager import ModelManager
from app.llm.model_catalog import ModelCatalog


class Response:
    """Minimal context-manager-like HTTP response for urlopen mocking."""

    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


class DiscoveryCacheTests(unittest.TestCase):
    """refresh_inventory() result caching and force bypass."""

    def setUp(self):
        self.state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            self.manager = ModelManager(self.state, allow_injected_state=True)

    @mock.patch("app.llm.model_manager.settings")
    def test_cache_reuses_result_without_reprobing(self, settings):
        settings.OLLAMA_BASE_URL = "http://localhost:11434"
        settings.OLLAMA_MODEL = "local-configured"
        settings.ONLINE_API_KEY = ""
        settings.ONLINE_API_BASE_URL = ""
        settings.GEMINI_API_KEY = ""

        ollama_response = Response(
            {"models": [{"name": "edith:latest", "details": {}, "capabilities": ["completion"]}]}
        )
        call_count = {"n": 0}

        def fake_urlopen(*args, **kwargs):
            call_count["n"] += 1
            return ollama_response

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            first = self.manager.refresh_inventory(force=True)
            second = self.manager.refresh_inventory()  # served from cache
        self.assertEqual(call_count["n"], 1)
        self.assertEqual(first["discovered"], second["discovered"])

    @mock.patch("app.llm.model_manager.settings")
    def test_force_bypasses_cache(self, settings):
        settings.OLLAMA_BASE_URL = "http://localhost:11434"
        settings.OLLAMA_MODEL = "local-configured"
        settings.ONLINE_API_KEY = ""
        settings.ONLINE_API_BASE_URL = ""
        settings.GEMINI_API_KEY = ""

        ollama_response = Response({"models": []})
        call_count = {"n": 0}

        def fake_urlopen(*args, **kwargs):
            call_count["n"] += 1
            return ollama_response

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            self.manager.refresh_inventory(force=True)
            self.manager.refresh_inventory(force=True)
        self.assertEqual(call_count["n"], 2)


class AddedRemovedDeltaTests(unittest.TestCase):
    """refresh_inventory() reports models added and removed between refreshes."""

    def setUp(self):
        self.state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            self.manager = ModelManager(self.state, allow_injected_state=True)

    @mock.patch("app.llm.model_manager.settings")
    def test_added_and_removed_reported(self, settings):
        settings.OLLAMA_BASE_URL = "http://localhost:11434"
        settings.OLLAMA_MODEL = "local-configured"
        settings.ONLINE_API_KEY = ""
        settings.ONLINE_API_BASE_URL = ""
        settings.GEMINI_API_KEY = ""

        first = Response(
            {"models": [{"name": "edith:latest", "details": {}, "capabilities": ["completion"]}]}
        )
        second = Response(
            {"models": [{"name": "new-model:latest", "details": {}, "capabilities": ["completion"]}]}
        )
        responses = iter([first, second])

        def fake_urlopen(*args, **kwargs):
            return next(responses)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result_one = self.manager.refresh_inventory(force=True)
            result_two = self.manager.refresh_inventory(force=True)

        self.assertIn("ollama:edith:latest", result_one["discovered"])
        self.assertIn("ollama:new-model:latest", result_two["discovered"])
        self.assertIn("ollama:edith:latest", result_two["removed"])
        self.assertIn("ollama:new-model:latest", result_two["added"])


class MetadataSourceAndStreamingTests(unittest.TestCase):
    """metadata_source and supports_streaming are populated from provider APIs."""

    def setUp(self):
        self.state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            self.manager = ModelManager(self.state, allow_injected_state=True)

    @mock.patch("app.llm.model_manager.settings")
    def test_ollama_metadata_source_and_streaming(self, settings):
        settings.OLLAMA_BASE_URL = "http://localhost:11434"
        settings.OLLAMA_MODEL = "local-configured"
        settings.ONLINE_API_KEY = ""
        settings.ONLINE_API_BASE_URL = ""
        settings.GEMINI_API_KEY = ""

        ollama_response = Response(
            {
                "models": [
                    {
                        "name": "edith:latest",
                        "details": {"family": "qwen3"},
                        "capabilities": ["completion", "tools"],
                    }
                ]
            }
        )
        with mock.patch("urllib.request.urlopen", return_value=ollama_response):
            self.manager.refresh_inventory(force=True)

        descriptor = self.state.get("ollama:edith:latest")
        self.assertIsNotNone(descriptor)
        self.assertEqual(descriptor.metadata_source, "ollama:api_tags")
        self.assertTrue(descriptor.supports_streaming)


class OfflineOperationTests(unittest.TestCase):
    """Unreachable providers are handled gracefully; local discovery still works offline."""

    def setUp(self):
        self.state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            self.manager = ModelManager(self.state, allow_injected_state=True)

    @mock.patch("app.llm.model_manager.settings")
    def test_ollama_unavailable_graceful(self, settings):
        settings.OLLAMA_BASE_URL = "http://localhost:11434"
        settings.OLLAMA_MODEL = "local-configured"
        settings.ONLINE_API_KEY = ""
        settings.ONLINE_API_BASE_URL = ""
        settings.GEMINI_API_KEY = ""

        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            result = self.manager.refresh_inventory(force=True)
        self.assertIn("ollama", result["unavailable"])
        self.assertEqual(result["discovered"], [])
        # Configured local model remains registered even though unreachable.
        self.assertIsNotNone(self.state.get("ollama:local-configured"))


class LiveOllamaDiscoveryTests(unittest.TestCase):
    """Live verification against a running Ollama instance."""

    @classmethod
    def setUpClass(cls):
        try:
            import urllib.request

            with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as response:
                cls.payload = json.loads(response.read().decode())
        except (OSError, ImportError):
            cls.payload = None

    def setUp(self):
        self.state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            self.manager = ModelManager(self.state, allow_injected_state=True)

    def test_live_ollama_discovery_metadata(self):
        if self.payload is None:
            self.skipTest("Ollama is not reachable")

        with mock.patch("app.llm.model_manager.settings") as settings:
            settings.OLLAMA_BASE_URL = "http://localhost:11434"
            settings.OLLAMA_MODEL = "edith:latest"
            settings.ONLINE_API_KEY = ""
            settings.ONLINE_API_BASE_URL = ""
            settings.GEMINI_API_KEY = ""
            result = self.manager.refresh_inventory(force=True)

        self.assertGreaterEqual(len(result["discovered"]), 1)
        discovered = self.state.get("ollama:edith:latest")
        self.assertIsNotNone(discovered)
        self.assertTrue(discovered.installed)
        self.assertTrue(_descriptor_reachable(discovered))
        self.assertEqual(discovered.metadata_source, "ollama:api_tags")
        self.assertTrue(discovered.supports_streaming)
        print(f"LIVE OLLAMA CATALOG: {discovered.key}; context={discovered.context_capacity}; "
              f"modalities={discovered.modalities}; source={discovered.metadata_source}; "
              f"streaming={discovered.supports_streaming}")


def _descriptor_reachable(descriptor):
    return bool(descriptor and descriptor.reachable)


class DynamicModelFileAndToolsTests(unittest.TestCase):
    def test_loads_models_from_directory_and_resolves_env_keys(self):
        import os
        import tempfile
        from pathlib import Path

        state = RuntimeStateManager()
        with mock.patch.object(ModelManager, "refresh_inventory", return_value={}), mock.patch.object(
            ModelManager, "_select_default"
        ):
            manager = ModelManager(state, allow_injected_state=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            config_file = Path(tmpdir) / "custom_models.json"
            config_file.write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "provider": "ollama",
                                "model": "qwen2.5:7b",
                                "display_name": "Qwen 2.5 7B (Local)",
                                "local": True,
                                "capabilities": {"coding": True, "tool_calling": True},
                            },
                            {
                                "provider": "openrouter",
                                "model": "deepseek/deepseek-chat",
                                "local": False,
                                "base_url_env": "TEST_OR_URL",
                                "api_key_env": "TEST_OR_KEY",
                            },
                            {
                                "provider": "anthropic",
                                "model": "claude-sonnet",
                                "local": False,
                                "base_url_env": "MISSING_URL",
                                "api_key_env": "MISSING_KEY",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "VESPER_MODELS_DIR": tmpdir,
                    "TEST_OR_URL": "https://openrouter.ai/api/v1",
                    "TEST_OR_KEY": "sk-test-123",
                },
                clear=False,
            ), mock.patch("app.llm.model_manager.settings") as mock_settings:
                mock_settings.OLLAMA_MODEL = ""
                mock_settings.ONLINE_API_BASE_URL = ""
                mock_settings.ONLINE_API_KEY = ""
                mock_settings.ONLINE_MODEL = ""
                mock_settings.GEMINI_API_KEY = ""
                mock_settings.GEMINI_MODEL = ""
                manager._discover_inventory()

        self.assertIsNotNone(state.get("ollama:qwen2.5:7b"))
        self.assertEqual(state.get("ollama:qwen2.5:7b").metadata_source, "file:custom_models.json")
        self.assertIsNotNone(state.get("openrouter:deepseek/deepseek-chat"))
        self.assertIsNone(state.get("anthropic:claude-sonnet"))
        from app.llm.model_catalog import model_catalog
        self.assertTrue(model_catalog.get_capabilities("ollama:qwen2.5:7b").coding)

    def test_model_tools_registered_and_executable_via_orchestrator(self):
        from app.tools.registry import orchestrator

        fake_mgr = mock.MagicMock()
        fake_mgr.state.active = ModelDescriptor(
            provider="ollama",
            model="edith:latest",
            display_name="EDITH Local (Ollama)",
            local=True,
            runtime="ollama",
        )
        fake_mgr.active_model_name.return_value = "edith:latest"
        fake_mgr.describe_active.return_value = "I'm running edith:latest via ollama, running locally."
        fake_mgr.describe_available.return_value = "Configured models: edith:latest. Currently active: edith:latest."
        fake_mgr.describe_runtime.return_value = {
            "models": [
                {
                    "key": "ollama:edith:latest",
                    "provider": "ollama",
                    "model": "edith:latest",
                    "display_name": "EDITH Local (Ollama)",
                    "local": True,
                    "configured": True,
                    "reachable": True,
                    "installed": True,
                    "metadata_source": "file:models.json",
                    "capabilities": {},
                }
            ]
        }
        fake_mgr.switch.return_value = {
            "ok": True,
            "stage": "complete",
            "message": "Switched to edith:latest.",
        }

        with mock.patch("app.tools.model_tools.get_manager", return_value=fake_mgr):
            res_active = orchestrator.execute("get_active_model", {})
            self.assertTrue(res_active["ok"])
            self.assertEqual(res_active["active_model"], "edith:latest")

            res_list = orchestrator.execute("list_available_models", {"refresh": False})
            self.assertTrue(res_list["ok"])
            self.assertEqual(len(res_list["models"]), 1)

            res_switch = orchestrator.execute("switch_model", {"target": "edith:latest"})
            self.assertTrue(res_switch["ok"])
            fake_mgr.switch.assert_called_once_with("edith:latest")


if __name__ == "__main__":
    unittest.main()
