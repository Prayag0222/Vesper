from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as app_main
from app.voice.providers.factory import (
    build_default_stt_registry,
    build_default_tts_registry,
)
from app.voice.providers.tts_contracts import TTSCapabilities
from app.voice.providers.tts_registry import TTSProviderRegistry
from app.voice.tts import TextToSpeech
from app.voice_v2.engine import VoiceEngine, VoiceEngineConfig


class VoiceRegistryFactoryTests(unittest.TestCase):
    def test_build_default_stt_registry_registers_indic(self):
        fake_engine = MagicMock()
        with patch(
            "app.voice_v2.recognition.stt_engine.SpeechToTextEngine",
            return_value=fake_engine,
        ):
            registry = build_default_stt_registry()

        self.assertEqual(registry.selected_name(), "indic-transcribe-flex")
        names = [entry["name"] for entry in registry.list()]
        self.assertEqual(names, ["indic-transcribe-flex"])

    def test_build_default_tts_registry_offline_and_online_defaults(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            en_path = Path(tmpdir) / "en.onnx"
            hi_path = Path(tmpdir) / "hi.onnx"
            en_path.write_bytes(b"fake-en")
            hi_path.write_bytes(b"fake-hi")

            with patch("app.voice.providers.factory.settings") as mock_settings:
                mock_settings.HYBRID_TTS_ONLINE_ENABLED = False
                offline_reg = build_default_tts_registry(
                    english_voice_path=en_path,
                    hindi_voice_path=hi_path,
                )
                self.assertEqual(offline_reg.selected_name(), "piper-en")
                entries = {e["name"]: e for e in offline_reg.list()}
                self.assertTrue(entries["piper-en"]["enabled"])
                self.assertTrue(entries["piper-hi"]["enabled"])
                self.assertIn("pocket-hindi", entries)
                self.assertFalse(entries["edge-tts"]["enabled"])

                mock_settings.HYBRID_TTS_ONLINE_ENABLED = True
                from app.voice.providers.routing import VoiceRoutingMode, VoiceRoutingPolicy
                online_reg = build_default_tts_registry(
                    english_voice_path=en_path,
                    hindi_voice_path=hi_path,
                    policy=VoiceRoutingPolicy(mode=VoiceRoutingMode.CLOUD_ALLOWED),
                )
                self.assertEqual(online_reg.selected_name(), "edge-tts")
                online_entries = {e["name"]: e for e in online_reg.list()}
                self.assertTrue(online_entries["edge-tts"]["enabled"])


class ProductionStartupWiringTests(unittest.TestCase):
    def test_create_voice_subsystems_wires_registries_without_eager_piper_load(self):
        fake_tts_reg = TTSProviderRegistry()
        fake_stt_reg = MagicMock()
        fake_stream = MagicMock()

        with (
            patch.object(app_main, "build_default_tts_registry", return_value=fake_tts_reg) as mock_tts_fac,
            patch.object(app_main, "build_default_stt_registry", return_value=fake_stt_reg) as mock_stt_fac,
            patch("app.voice.tts.PiperVoice.load", side_effect=AssertionError("PiperVoice.load should not be called")),
            patch("app.voice.tts.sd.OutputStream", return_value=fake_stream),
        ):
            tts, voice, tts_reg, stt_reg = app_main.create_voice_subsystems()

        mock_tts_fac.assert_called_once()
        mock_stt_fac.assert_called_once()
        self.assertIs(tts_reg, fake_tts_reg)
        self.assertIs(stt_reg, fake_stt_reg)
        self.assertIs(tts._tts_registry, fake_tts_reg)
        self.assertIsNone(tts.english_voice)
        self.assertIsNone(tts.hindi_voice)
        self.assertIs(voice._stt_registry, fake_stt_reg)
        tts.close()

    def test_disabling_tts_provider_prevents_use_and_skips_legacy_cascade(self):
        class _FakeProvider:
            def __init__(self, name: str):
                self.name = name
                self.capabilities = TTSCapabilities(
                    languages=("en",),
                    streaming=True,
                    offline=True,
                    sample_rate=22050,
                    voice_name=name,
                )
                self.calls = []

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                self.calls.append(text)
                yield (np.ones(16, dtype=np.float32), 22050)

            def close(self):
                pass

        class _FakeOutputStream:
            def __init__(self):
                self.audio = []

            def start(self):
                pass

            def write(self, data):
                self.audio.append(data.copy())

            def stop(self):
                pass

            def close(self):
                pass

        registry = TTSProviderRegistry()
        provider = _FakeProvider("only-tts")
        registry.register(provider)

        with patch("app.voice.tts.sd.OutputStream", return_value=_FakeOutputStream()):
            tts = TextToSpeech(tts_registry=registry)

        tts._try_edge_tts = MagicMock(side_effect=AssertionError("Legacy edge_tts should not run"))
        tts._try_pocket_hindi = MagicMock(side_effect=AssertionError("Legacy pocket_hindi should not run"))
        tts._select_voice = MagicMock(side_effect=AssertionError("Legacy piper should not run"))

        registry.disable("only-tts")
        self.assertIsNone(registry.selected_name())

        q = queue.Queue()
        q.put("Hello Sir.")
        q.put(None)
        tts.speak_stream(q)

        self.assertEqual(provider.calls, [])
        self.assertEqual(tts.output_stream.audio, [])
        tts.close()

    def test_voice_engine_uses_stt_registry_and_respects_disable(self):
        from app.voice.providers.registry import STTProviderRegistry
        from app.voice.providers.contracts import STTCapabilities

        class _FakeSTTProvider:
            def __init__(self):
                self.name = "fake-stt"
                self.capabilities = STTCapabilities(
                    languages=("en", "hi"),
                    streaming=False,
                    offline=True,
                    mixed_hindi_english=True,
                    model_name="fake",
                    device="cpu",
                    compute_type="int8",
                )
                self.calls = 0

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def transcribe(self, audio, *, language=None, mode=None):
                self.calls += 1
                return {"text": "hello vesper", "device": "cpu", "processing_seconds": 0.01}

            def close(self):
                pass

        registry = STTProviderRegistry()
        provider = _FakeSTTProvider()
        registry.register(provider)

        fake_audio_service = MagicMock()
        fake_audio_service.is_running = True
        fake_subscription = MagicMock()
        fake_subscription.get.return_value = SimpleNamespace(
            samples=np.zeros(320, dtype=np.float32),
            overflow_before_capture=False,
        )
        fake_audio_service.subscribe.return_value = fake_subscription

        fake_vad = MagicMock()
        fake_vad.config.sample_rate = 16000
        fake_wake = MagicMock()

        engine = VoiceEngine(
            VoiceEngineConfig(enable_aec=False, enable_loopback=False, denoiser_mode="off", enable_speaker_filter=False),
            audio_service=fake_audio_service,
            wake_adapter=fake_wake,
            vad=fake_vad,
            stt_registry=registry,
        )

        with patch("app.voice_v2.engine.SpeechToTextEngine", side_effect=AssertionError("Legacy STT should not be created")):
            engine.start()

        engine._conversation_active = True
        engine._endpoint = MagicMock()
        engine._endpoint.is_speaking = False
        engine._endpoint.process.return_value = SimpleNamespace(
            audio=np.ones(1600, dtype=np.float32),
            duration_seconds=0.1,
            ended_by="silence",
        )

        # Enabled provider returns dict payload
        out = engine.listen()
        self.assertEqual(out["text"], "hello vesper")
        self.assertEqual(provider.calls, 1)

        # Disabled provider prevents transcription and returns empty text
        registry.disable("fake-stt")
        out_disabled = engine.listen()
        self.assertEqual(out_disabled, {"text": ""})
        self.assertEqual(provider.calls, 1)
        engine.close()

    def test_end_to_end_startup_propagates_configured_routing_mode_and_decisions(self):
        fake_stream = MagicMock()
        fake_engine = MagicMock()
        fake_engine.transcribe.return_value = {
            "text": "status check",
            "device": "cpu",
            "processing_seconds": 0.01,
        }

        with (
            patch("app.voice.providers.routing.settings") as mock_routing_settings,
            patch("app.voice.providers.factory.settings") as mock_factory_settings,
            patch("app.voice_v2.recognition.stt_engine.SpeechToTextEngine", return_value=fake_engine),
            patch("app.voice.tts.sd.OutputStream", return_value=fake_stream),
        ):
            mock_routing_settings.VOICE_ROUTING_MODE = "offline-only"
            mock_routing_settings.VOICE_ALLOW_CLOUD_FALLBACK = True
            mock_routing_settings.VOICE_PREFERRED_STT_PROVIDER = ""
            mock_routing_settings.VOICE_PREFERRED_TTS_PROVIDER = ""
            mock_routing_settings.VOICE_STT_PRIORITY = ""
            mock_routing_settings.VOICE_TTS_PRIORITY = ""
            mock_routing_settings.VOICE_PREFERRED_LANGUAGE = ""
            mock_factory_settings.HYBRID_TTS_ONLINE_ENABLED = True

            tts, voice, tts_reg, stt_reg = app_main.create_voice_subsystems()

        self.assertIsNotNone(tts_reg.router)
        self.assertIsNotNone(stt_reg.router)
        self.assertEqual(tts_reg.router.policy.mode, "offline-only")
        self.assertEqual(stt_reg.router.policy.mode, "offline-only")

        # STT turn exposes routing decision
        stt_res = stt_reg.transcribe(np.zeros(160, dtype=np.float32), language="en")
        self.assertEqual(stt_res["routing"]["mode"], "offline-only")
        self.assertIsNotNone(voice.last_stt_decision)
        self.assertEqual(voice.last_stt_decision.provider, "indic-transcribe-flex")
        tts.close()

    def test_edge_tts_provider_blocks_cloud_at_provider_boundary_in_offline_only(self):
        from app.voice.providers.edge_tts_adapter import EdgeTTSProvider

        provider = EdgeTTSProvider()
        with patch("app.voice.providers.edge_tts_adapter.settings") as mock_settings:
            mock_settings.VOICE_ROUTING_MODE = "offline-only"
            mock_settings.HYBRID_TTS_ONLINE_ENABLED = True
            self.assertFalse(provider.is_available())
            with self.assertRaises(RuntimeError):
                list(provider.synthesize("Hello"))


if __name__ == "__main__":
    unittest.main()
