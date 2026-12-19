from pathlib import Path
import queue
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from app.voice.providers.edge_tts_adapter import EdgeTTSProvider
from app.voice.providers.piper_adapter import PiperProvider
from app.voice.providers.pocket_hindi_adapter import PocketHindiProvider
from app.voice.providers.tts_contracts import TTSCapabilities
from app.voice.providers.tts_registry import (
    NoProviderSelectedError,
    ProviderNotEnabledError,
    ProviderNotFoundError,
    TTSProviderRegistry,
)
from app.voice.tts import TextToSpeech


class _FakeTTSProvider:
    """A minimal TTSProvider stand-in for registry tests."""

    def __init__(self, name: str, available: bool = True):
        self.name = name
        self.capabilities = TTSCapabilities(
            languages=("en",),
            streaming=True,
            offline=True,
            sample_rate=22050,
            voice_name=name,
        )
        self.available = available
        self.synthesize_calls = []
        self.closed = False

    def is_available(self) -> bool:
        return self.available

    def health_check(self):
        return {"provider": self.name, "available": self.available}

    def synthesize(self, text: str):
        self.synthesize_calls.append(text)
        return iter([(np.zeros(100, dtype=np.float32), 22050)])

    def close(self):
        self.closed = True


class TTSProviderRegistryTests(unittest.TestCase):
    def setUp(self):
        self.registry = TTSProviderRegistry()
        self.alpha = _FakeTTSProvider("alpha")
        self.beta = _FakeTTSProvider("beta", available=False)

    def test_register_selects_first_provider_when_none_selected(self):
        self.registry.register(self.alpha)
        self.assertEqual(self.registry.selected_name(), "alpha")

    def test_select_fails_for_disabled_provider(self):
        self.registry.register(self.beta, enabled=False)
        with self.assertRaises(ProviderNotEnabledError):
            self.registry.select("beta")

    def test_synthesize_uses_selected_provider(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        self.registry.select("alpha")

        chunks = list(self.registry.synthesize("hello"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(self.alpha.synthesize_calls[0], "hello")

    def test_synthesize_fails_when_none_selected(self):
        with self.assertRaises(NoProviderSelectedError):
            list(self.registry.synthesize("hello"))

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
        self.assertEqual(entry["capabilities"]["voice_name"], "alpha")

    def test_health_check_all(self):
        self.registry.register(self.alpha)
        self.registry.register(self.beta)
        health = self.registry.health_check_all()
        self.assertIn("alpha", health)
        self.assertIn("beta", health)


class PiperProviderTests(unittest.TestCase):
    def test_piper_provider_reports_capabilities(self):
        provider = PiperProvider.__new__(PiperProvider)
        provider.name = "test-piper"
        provider.model_path = Path(__file__)  # an existing file
        provider.capabilities = TTSCapabilities(
            languages=("en",),
            streaming=True,
            offline=True,
            sample_rate=22050,
            voice_name="test-piper",
        )
        self.assertEqual(provider.name, "test-piper")
        self.assertTrue(provider.capabilities.offline)
        self.assertEqual(provider.capabilities.languages, ("en",))

    def test_piper_provider_health_check_structure(self):
        provider = PiperProvider.__new__(PiperProvider)
        provider.name = "test-piper"
        provider.model_path = Path(__file__)  # an existing file
        provider.capabilities = TTSCapabilities(
            languages=("en",), streaming=True, offline=True,
            sample_rate=22050, voice_name="test-piper",
        )
        health = provider.health_check()
        self.assertEqual(health["provider"], "test-piper")
        self.assertTrue(health["offline"])


class TTSFallbackAndLifecycleTests(unittest.TestCase):
    def test_synthesize_with_fallback_uses_offline_provider_on_primary_failure(self):
        class _FailingCloud(_FakeTTSProvider):
            def __init__(self):
                super().__init__("cloud-tts", available=True)
                self.capabilities = TTSCapabilities(
                    languages=("en", "hi"),
                    streaming=True,
                    offline=False,
                    sample_rate=24000,
                    voice_name="cloud",
                )

            def synthesize(self, text: str):
                raise RuntimeError("network timeout")

        registry = TTSProviderRegistry()
        cloud = _FailingCloud()
        local = _FakeTTSProvider("local-piper", available=True)
        registry.register(cloud)
        registry.register(local)
        registry.select("cloud-tts")

        chunks = list(registry.synthesize_with_fallback("hello"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(local.synthesize_calls, ["hello"])

    def test_synthesize_with_fallback_does_not_duplicate_after_partial_audio(self):
        class _PartialFailingCloud(_FakeTTSProvider):
            def __init__(self):
                super().__init__("cloud-tts", available=True)
                self.capabilities = TTSCapabilities(
                    languages=("en",),
                    streaming=True,
                    offline=False,
                    sample_rate=24000,
                    voice_name="cloud",
                )

            def synthesize(self, text: str):
                yield (np.ones(10, dtype=np.float32), 24000)
                raise RuntimeError("mid-stream disconnect")

        registry = TTSProviderRegistry()
        cloud = _PartialFailingCloud()
        local = _FakeTTSProvider("local-piper", available=True)
        registry.register(cloud)
        registry.register(local)
        registry.select("cloud-tts")

        with self.assertRaises(RuntimeError):
            list(registry.synthesize_with_fallback("hello"))
        self.assertEqual(local.synthesize_calls, [])

    def test_close_all_closes_every_provider(self):
        registry = TTSProviderRegistry()
        a = _FakeTTSProvider("a")
        b = _FakeTTSProvider("b")
        registry.register(a)
        registry.register(b)
        registry.close_all()
        self.assertTrue(a.closed)
        self.assertTrue(b.closed)


class EdgeTTSProviderTests(unittest.TestCase):
    def test_unavailable_when_online_disabled(self):
        provider = EdgeTTSProvider()
        with patch("app.voice.providers.edge_tts_adapter.settings") as mock_settings:
            mock_settings.HYBRID_TTS_ONLINE_ENABLED = False
            mock_settings.ONLINE_TTS_ENGLISH_VOICE = "en-US-AriaNeural"
            mock_settings.ONLINE_TTS_HINDI_VOICE = "hi-IN-SwaraNeural"
            mock_settings.ONLINE_TTS_TIMEOUT_SECONDS = 8
            self.assertFalse(provider.is_available())
            health = provider.health_check()
            self.assertFalse(health["available"])
            self.assertFalse(health["offline"])

    def test_contains_hindi_detection(self):
        self.assertTrue(EdgeTTSProvider._contains_hindi("नमस्ते"))
        self.assertFalse(EdgeTTSProvider._contains_hindi("Hello VESPER"))


class PocketHindiProviderTests(unittest.TestCase):
    def test_unavailable_when_dir_missing(self):
        provider = PocketHindiProvider(model_dir=Path("Z:/nonexistent_pocket_hindi_dir"))
        self.assertFalse(provider.is_available())
        health = provider.health_check()
        self.assertEqual(health["provider"], "pocket-hindi")
        self.assertTrue(health["offline"])
        self.assertFalse(health["available"])

    def test_synthesize_with_mocked_pocket_tts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_module = types.ModuleType("pocket_tts")

            class _FakeModel:
                def generate(self, text: str):
                    return [np.ones(64, dtype=np.float32)]

            class _FakeTTS:
                @staticmethod
                def from_pretrained(path: str, device: str = "cpu"):
                    return _FakeModel()

            fake_module.TTS = _FakeTTS
            provider = PocketHindiProvider(model_dir=tmpdir)
            with patch(
                "app.voice.providers.pocket_hindi_adapter.importlib.import_module",
                return_value=fake_module,
            ):
                self.assertTrue(provider.is_available())
                chunks = list(provider.synthesize("नमस्ते"))
                self.assertEqual(len(chunks), 1)
                audio, sr = chunks[0]
                self.assertEqual(sr, 22050)
                self.assertEqual(audio.shape, (64,))
            provider.close()
            self.assertIsNone(provider._model)


class TextToSpeechRegistryIntegrationTests(unittest.TestCase):
    def test_text_to_speech_delegates_to_registry_with_fallback(self):
        class _FakeOutputStream:
            def __init__(self):
                self.audio = []

            def write(self, data):
                self.audio.append(data.copy())

        class _FailingCloud(_FakeTTSProvider):
            def __init__(self):
                super().__init__("cloud", available=True)
                self.capabilities = TTSCapabilities(
                    languages=("en",), streaming=True, offline=False, sample_rate=22050, voice_name="cloud"
                )

            def synthesize(self, text: str):
                raise RuntimeError("cloud error")

        registry = TTSProviderRegistry()
        cloud = _FailingCloud()
        local = _FakeTTSProvider("local", available=True)
        registry.register(cloud)
        registry.register(local)
        registry.select("cloud")

        tts = object.__new__(TextToSpeech)
        tts._closed = False
        tts._speech_lock = threading.Lock()
        tts.AUDIO_QUEUE_SIZE = 4
        tts.QUEUE_TIMEOUT = 0.1
        tts.sample_rate = 22050
        tts.output_stream = _FakeOutputStream()
        tts._tts_registry = registry

        speech_queue = queue.Queue()
        speech_queue.put("Hello Sir.")
        speech_queue.put(None)
        tts.speak_stream(speech_queue)

        self.assertEqual(local.synthesize_calls, ["Hello Sir."])
        self.assertEqual(len(tts.output_stream.audio), 1)


if __name__ == "__main__":
    unittest.main()
