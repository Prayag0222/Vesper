from pathlib import Path

import sys
import unittest
from unittest.mock import Mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.voice.providers.contracts import STTCapabilities
from app.voice.providers.indic_adapter import IndicTranscribeProvider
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


if __name__ == "__main__":
    from pathlib import Path

    unittest.main()
