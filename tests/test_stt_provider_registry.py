from pathlib import Path

import sys
import unittest
from unittest.mock import Mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.voice.providers.contracts import STTCapabilities
from app.voice.providers.adapters import IndicTranscribeProvider
from app.voice.providers.registry import (
    NoProviderSelectedError,
    ProviderNotEnabledError,
    ProviderNotFoundError,
    STTProviderRegistry,
)


class _FakeProvider:
    """A minimal STTProvider stand-in for registry tests."""

    def __init__(self, name: str, available: bool = True):
        self.name = name
        self.capabilities = STTCapabilities(
            languages=("en",),
            streaming=False,
            offline=True,
            mixed_hindi_english=False,
            model_name=f"fake-{name}",
            device="cpu",
            compute_type="int8",
        )
        self.available = available
        self.transcribe_calls = []
        self.closed = False

    def is_available(self) -> bool:
        return self.available

    def health_check(self):
        return {"provider": self.name, "available": self.available}

    def transcribe(self, audio, *, language=None, mode=None):
        self.transcribe_calls.append((audio, language, mode))
        return {
            "text": f"transcribed-{self.name}",
            "provider": self.name,
        }

    def close(self):
        self.closed = True


class STTProviderRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = STTProviderRegistry()
        self.alpha = _FakeProvider("alpha")
        self.beta = _FakeProvider("beta", available=False)

    def test_register_selects_first_provider_when_none_selected(self):
        self.registry.register(self.alpha)
        self.assertEqual(self.registry.selected_name(), "alpha")

    def test_select_fails_for_disabled_provider(self):
        self.registry.register(self.beta, enabled=False)
        with self.assertRaises(ProviderNotEnabledError):
            self.registry.select("beta")

    def test_transcribe_uses_selected_provider(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        self.registry.select("alpha")

        result = self.registry.transcribe(b"audio")
        self.assertEqual(result["text"], "transcribed-alpha")
        self.assertEqual(self.alpha.transcribe_calls[0][0], b"audio")

    def test_transcribe_fails_when_none_selected(self):
        with self.assertRaises(NoProviderSelectedError):
            self.registry.transcribe(b"audio")

    def test_disable_deselects_disabled_provider(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        self.registry.select("alpha")
        self.registry.disable("alpha")
        self.assertNotEqual(self.registry.selected_name(), "alpha")

    def test_unregister_selected_falls_back_to_another_enabled(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        self.registry.select("alpha")
        self.registry.unregister("alpha")
        self.assertEqual(self.registry.selected_name(), "beta")

    def test_unregister_unknown_raises(self):
        with self.assertRaises(ProviderNotFoundError):
            self.registry.unregister("nope")

    def test_list_reports_provider_metadata(self):
        self.registry.register(self.alpha)
        listing = self.registry.list()
        self.assertEqual(len(listing), 1)
        entry = listing[0]
        self.assertEqual(entry["name"], "alpha")
        self.assertEqual(entry["capabilities"]["model_name"], "fake-alpha")

    def test_health_check_all(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        health = self.registry.health_check_all()
        self.assertIn("alpha", health)
        self.assertIn("beta", health)


class IndicTranscribeProviderTests(unittest.TestCase):
    def test_adapter_delegates_to_engine(self):
        engine = Mock()
        engine.transcribe.return_value = {"text": "namaste", "device": "cpu"}
        provider = IndicTranscribeProvider(engine=engine)

        result = provider.transcribe("audio-data", language="hi", mode="mixed")

        self.assertEqual(result["text"], "namaste")
        self.assertEqual(provider.capabilities.device, "cpu")
        self.assertTrue(provider.capabilities.offline)
        self.assertTrue(provider.capabilities.mixed_hindi_english)
        engine.transcribe.assert_called_once_with(
            "audio-data", language="hi", mode="mixed"
        )

    def test_adapter_health_check(self):
        engine = Mock()
        engine.get_model.return_value = Mock()
        provider = IndicTranscribeProvider(engine=engine)

        health = provider.health_check()
        self.assertEqual(health["provider"], "indic-transcribe-flex")
        self.assertTrue(health["available"])
        self.assertTrue(health["offline"])


class OnlineSTTProviderTests(unittest.TestCase):
    def test_blocks_cloud_in_offline_only_mode(self):
        from unittest.mock import patch
        from app.voice.providers.adapters import OnlineSTTProvider

        provider = OnlineSTTProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk_test",
        )
        with patch("app.voice.providers.adapters.settings") as mock_settings:
            mock_settings.VOICE_ROUTING_MODE = "offline-only"
            mock_settings.HYBRID_STT_ONLINE_ENABLED = True
            self.assertFalse(provider.is_available())
            with self.assertRaises(RuntimeError):
                provider.transcribe(np.zeros(1600, dtype=np.float32))

    def test_transcribes_in_memory_wav_via_httpx(self):
        from unittest.mock import patch
        from app.voice.providers.adapters import OnlineSTTProvider

        provider = OnlineSTTProvider(
            base_url="https://api.groq.com/openai/v1",
            api_key="gsk_test",
            model="whisper-large-v3-turbo",
        )
        fake_resp = Mock()
        fake_resp.json.return_value = {"text": "hello vesper", "language": "en"}
        fake_resp.raise_for_status.return_value = None

        with patch("app.voice.providers.adapters.settings") as mock_settings, patch(
            "httpx.post", return_value=fake_resp
        ) as mock_post:
            mock_settings.VOICE_ROUTING_MODE = "cloud-allowed"
            mock_settings.HYBRID_STT_ONLINE_ENABLED = True
            mock_settings.ONLINE_STT_TIMEOUT_SECONDS = 6
            self.assertTrue(provider.is_available())
            res = provider.transcribe(np.zeros(1600, dtype=np.float32), language="en")

        self.assertEqual(res["text"], "hello vesper")
        self.assertEqual(res["device"], "cloud")
        self.assertEqual(res["model"], "whisper-large-v3-turbo")
        mock_post.assert_called_once()


if __name__ == "__main__":
    from pathlib import Path

    unittest.main()
