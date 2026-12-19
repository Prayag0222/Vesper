from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.voice.providers.contracts import STTCapabilities
from app.voice.providers.registry import (
    NoProviderSelectedError as STTNoProviderSelectedError,
    STTProviderRegistry,
)
from app.voice.providers.routing import (
    HybridVoiceRouter,
    VoiceRoutingMode,
    VoiceRoutingPolicy,
    detect_tts_language,
)
from app.voice.providers.tts_contracts import TTSCapabilities
from app.voice.providers.tts_registry import (
    NoProviderSelectedError as TTSNoProviderSelectedError,
    TTSProviderRegistry,
)


class _StubTTS:
    def __init__(
        self,
        name: str,
        *,
        languages=("en",),
        offline=True,
        voice_name="",
        available=True,
        healthy=True,
        fail_with=None,
    ):
        self.name = name
        self.capabilities = TTSCapabilities(
            languages=tuple(languages),
            streaming=True,
            offline=offline,
            sample_rate=22050,
            voice_name=voice_name or name,
        )
        self._available = available
        self._healthy = healthy
        self._fail_with = fail_with
        self.calls = []

    def is_available(self):
        return self._available

    def health_check(self):
        return {
            "provider": self.name,
            "available": self._available,
            "healthy": self._healthy,
            "offline": self.capabilities.offline,
        }

    def synthesize(self, text: str):
        self.calls.append(text)
        if self._fail_with is not None:
            raise self._fail_with
        yield (np.ones(16, dtype=np.float32), 22050)

    def close(self):
        pass


class _StubSTT:
    def __init__(
        self,
        name: str,
        *,
        languages=("en", "hi"),
        offline=True,
        mixed=True,
        model_name="",
        available=True,
        healthy=True,
        fail_with=None,
    ):
        self.name = name
        self.capabilities = STTCapabilities(
            languages=tuple(languages),
            streaming=False,
            offline=offline,
            mixed_hindi_english=mixed,
            model_name=model_name or name,
            device="cpu",
            compute_type="int8",
        )
        self._available = available
        self._healthy = healthy
        self._fail_with = fail_with
        self.calls = 0

    def is_available(self):
        return self._available

    def health_check(self):
        return {
            "provider": self.name,
            "available": self._available,
            "healthy": self._healthy,
            "model": self.capabilities.model_name,
        }

    def transcribe(self, audio, *, language=None, mode=None):
        self.calls += 1
        if self._fail_with is not None:
            raise self._fail_with
        return {"text": f"ok:{self.name}", "device": "cpu", "processing_seconds": 0.01}

    def close(self):
        pass


class HybridTTSRoutingTests(unittest.TestCase):
    def test_detect_tts_language(self):
        self.assertEqual(detect_tts_language("Hello Sir."), "en")
        self.assertEqual(detect_tts_language("नमस्ते सर"), "hi")
        self.assertEqual(detect_tts_language("Hello सर, status check"), "mixed")

    def test_offline_only_makes_zero_cloud_requests_even_if_local_fails(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.OFFLINE_ONLY,
            allow_cloud_fallback=True,
        )
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        local = _StubTTS("piper-en", languages=("en",), offline=True, fail_with=RuntimeError("local err"))
        cloud = _StubTTS("edge-tts", languages=("en", "hi"), offline=False)
        reg.register(local)
        reg.register(cloud)

        with self.assertRaises(RuntimeError):
            list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(cloud.calls, [])

    def test_offline_only_rejects_cloud_only_setup(self):
        policy = VoiceRoutingPolicy(mode=VoiceRoutingMode.OFFLINE_ONLY)
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        cloud = _StubTTS("edge-tts", languages=("en", "hi"), offline=False)
        reg.register(cloud)

        with self.assertRaises(TTSNoProviderSelectedError):
            list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(cloud.calls, [])

    def test_local_preferred_uses_local_and_respects_cloud_fallback_flag(self):
        # Without allow_cloud_fallback, cloud is never called.
        policy_no_fb = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.LOCAL_PREFERRED,
            allow_cloud_fallback=False,
        )
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy_no_fb))
        local = _StubTTS("piper-en", languages=("en",), offline=True, fail_with=RuntimeError("local fail"))
        cloud = _StubTTS("edge-tts", languages=("en", "hi"), offline=False)
        reg.register(local)
        reg.register(cloud)

        with self.assertRaises(RuntimeError):
            list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(cloud.calls, [])

        # With allow_cloud_fallback=True, cloud is used when local fails.
        policy_fb = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.LOCAL_PREFERRED,
            allow_cloud_fallback=True,
        )
        reg.set_router(HybridVoiceRouter(policy_fb))
        chunks = list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(cloud.calls, ["Hello"])
        self.assertTrue(reg.last_decision.fallback_used)
        self.assertEqual(reg.last_decision.provider, "edge-tts")
        self.assertEqual(reg.last_decision.mode, VoiceRoutingMode.LOCAL_PREFERRED)
        self.assertEqual(reg.last_decision.reason, "fallback_after_piper-en")

    def test_cloud_allowed_permits_cloud_and_falls_back_to_local_on_network_error(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.CLOUD_ALLOWED,
            preferred_tts_provider="edge-tts",
        )
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        local = _StubTTS("piper-en", languages=("en",), offline=True, voice_name="lessac")
        cloud = _StubTTS(
            "edge-tts",
            languages=("en", "hi"),
            offline=False,
            fail_with=TimeoutError("network timeout"),
        )
        reg.register(local)
        reg.register(cloud)

        chunks = list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(cloud.calls, ["Hello"])
        self.assertEqual(local.calls, ["Hello"])
        self.assertEqual(reg.last_decision.provider, "piper-en")
        self.assertEqual(reg.last_decision.voice, "lessac")
        self.assertEqual(reg.last_decision.mode, VoiceRoutingMode.CLOUD_ALLOWED)
        self.assertEqual(reg.last_decision.reason, "fallback_after_edge-tts")
        self.assertTrue(reg.last_decision.fallback_used)

    def test_cloud_allowed_does_not_force_cloud_when_local_preferred(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.CLOUD_ALLOWED,
            preferred_tts_provider="piper-en",
        )
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        local = _StubTTS("piper-en", languages=("en",), offline=True)
        cloud = _StubTTS("edge-tts", languages=("en", "hi"), offline=False)
        reg.register(local)
        reg.register(cloud)

        list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(local.calls, ["Hello"])
        self.assertEqual(cloud.calls, [])
        self.assertEqual(reg.last_decision.provider, "piper-en")
        self.assertEqual(reg.last_decision.mode, VoiceRoutingMode.CLOUD_ALLOWED)
        self.assertEqual(reg.last_decision.reason, "routed")

    def test_language_selection_en_hi_and_mixed(self):
        policy = VoiceRoutingPolicy(mode=VoiceRoutingMode.LOCAL_PREFERRED)
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        en = _StubTTS("piper-en", languages=("en",), offline=True, voice_name="lessac")
        hi = _StubTTS("piper-hi", languages=("hi",), offline=True, voice_name="priyamvada")
        reg.register(en)
        reg.register(hi)

        list(reg.synthesize_with_fallback("Good morning."))
        self.assertEqual(reg.last_decision.provider, "piper-en")
        self.assertEqual(reg.last_decision.language, "en")

        list(reg.synthesize_with_fallback("नमस्ते"))
        self.assertEqual(reg.last_decision.provider, "piper-hi")
        self.assertEqual(reg.last_decision.language, "hi")

        # Mixed script selects Hindi-capable local voice in local-preferred mode.
        list(reg.synthesize_with_fallback("Hello नमस्ते"))
        self.assertEqual(reg.last_decision.provider, "piper-hi")
        self.assertEqual(reg.last_decision.language, "mixed")

        # In cloud-allowed mode, bilingual cloud voice beats monolingual local for mixed text.
        reg.set_router(
            HybridVoiceRouter(VoiceRoutingPolicy(mode=VoiceRoutingMode.CLOUD_ALLOWED))
        )
        bilingual_cloud = _StubTTS(
            "edge-tts", languages=("en", "hi"), offline=False, voice_name="hi-IN-SwaraNeural"
        )
        reg.register(bilingual_cloud)
        list(reg.synthesize_with_fallback("Hello नमस्ते"))
        self.assertEqual(reg.last_decision.provider, "edge-tts")
        self.assertEqual(reg.last_decision.voice, "hi-IN-SwaraNeural")
        self.assertEqual(reg.last_decision.language, "mixed")
        self.assertEqual(reg.last_decision.mode, VoiceRoutingMode.CLOUD_ALLOWED)

    def test_disabled_and_unhealthy_providers_are_skipped(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.LOCAL_PREFERRED,
            tts_priority=("disabled-en", "unhealthy-en", "healthy-en"),
        )
        reg = TTSProviderRegistry(router=HybridVoiceRouter(policy))
        disabled = _StubTTS("disabled-en", languages=("en",), offline=True)
        unhealthy = _StubTTS("unhealthy-en", languages=("en",), offline=True, healthy=False)
        healthy = _StubTTS("healthy-en", languages=("en",), offline=True, voice_name="healthy-voice")
        reg.register(disabled, enabled=False)
        reg.register(unhealthy)
        reg.register(healthy)

        list(reg.synthesize_with_fallback("Hello"))
        self.assertEqual(disabled.calls, [])
        self.assertEqual(unhealthy.calls, [])
        self.assertEqual(healthy.calls, ["Hello"])
        self.assertEqual(reg.last_decision.provider, "healthy-en")
        self.assertEqual(reg.last_decision.voice, "healthy-voice")


class HybridSTTRoutingTests(unittest.TestCase):
    def test_stt_respects_language_capabilities_and_exposes_routing_metadata(self):
        policy = VoiceRoutingPolicy(mode=VoiceRoutingMode.LOCAL_PREFERRED)
        reg = STTProviderRegistry(router=HybridVoiceRouter(policy))
        en_only = _StubSTT("en-stt", languages=("en",), mixed=False, model_name="en-model")
        bilingual = _StubSTT("indic", languages=("hi", "en"), mixed=True, model_name="indic-int8")
        reg.register(en_only)
        reg.register(bilingual)

        res_hi = reg.transcribe(np.zeros(160, dtype=np.float32), language="hi")
        self.assertEqual(res_hi["text"], "ok:indic")
        self.assertEqual(res_hi["routing"]["provider"], "indic")
        self.assertEqual(res_hi["routing"]["model"], "indic-int8")
        self.assertEqual(res_hi["routing"]["mode"], VoiceRoutingMode.LOCAL_PREFERRED)
        self.assertEqual(res_hi["routing"]["reason"], "routed")
        self.assertEqual(reg.last_decision.provider, "indic")

        res_mixed = reg.transcribe(np.zeros(160, dtype=np.float32), language="mixed")
        self.assertEqual(res_mixed["routing"]["provider"], "indic")
        self.assertEqual(res_mixed["routing"]["language"], "mixed")

    def test_stt_offline_only_blocks_cloud_stt_including_fallback(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.OFFLINE_ONLY,
            allow_cloud_fallback=True,
        )
        reg = STTProviderRegistry(router=HybridVoiceRouter(policy))
        local_failing = _StubSTT(
            "local-stt", languages=("en", "hi"), offline=True, fail_with=RuntimeError("local stt err")
        )
        cloud = _StubSTT("cloud-stt", languages=("en", "hi"), offline=False)
        reg.register(local_failing)
        reg.register(cloud)

        with self.assertRaises(RuntimeError):
            reg.transcribe(np.zeros(160, dtype=np.float32), language="en")
        self.assertEqual(cloud.calls, 0)

    def test_stt_local_preferred_cloud_fallback_only_when_permitted(self):
        reg = STTProviderRegistry(
            router=HybridVoiceRouter(
                VoiceRoutingPolicy(mode=VoiceRoutingMode.LOCAL_PREFERRED, allow_cloud_fallback=False)
            )
        )
        local_failing = _StubSTT("local-stt", offline=True, fail_with=RuntimeError("local fail"))
        cloud = _StubSTT("cloud-stt", offline=False, model_name="cloud-v2")
        reg.register(local_failing)
        reg.register(cloud)

        with self.assertRaises(RuntimeError):
            reg.transcribe(np.zeros(160, dtype=np.float32), language="en")
        self.assertEqual(cloud.calls, 0)

        reg.set_router(
            HybridVoiceRouter(
                VoiceRoutingPolicy(mode=VoiceRoutingMode.LOCAL_PREFERRED, allow_cloud_fallback=True)
            )
        )
        res = reg.transcribe(np.zeros(160, dtype=np.float32), language="en")
        self.assertEqual(res["routing"]["provider"], "cloud-stt")
        self.assertEqual(res["routing"]["model"], "cloud-v2")
        self.assertEqual(res["routing"]["mode"], VoiceRoutingMode.LOCAL_PREFERRED)
        self.assertEqual(res["routing"]["reason"], "fallback_after_local-stt")
        self.assertTrue(res["routing"]["fallback_used"])

    def test_stt_disabled_or_unavailable_skipped_with_fallback(self):
        policy = VoiceRoutingPolicy(
            mode=VoiceRoutingMode.LOCAL_PREFERRED,
            stt_priority=("disabled-stt", "failing-stt", "backup-stt"),
        )
        reg = STTProviderRegistry(router=HybridVoiceRouter(policy))
        disabled = _StubSTT("disabled-stt")
        failing = _StubSTT("failing-stt", fail_with=RuntimeError("boom"))
        backup = _StubSTT("backup-stt", model_name="backup-v1")
        reg.register(disabled, enabled=False)
        reg.register(failing)
        reg.register(backup)

        res = reg.transcribe(np.zeros(160, dtype=np.float32), language="en")
        self.assertEqual(disabled.calls, 0)
        self.assertEqual(failing.calls, 1)
        self.assertEqual(backup.calls, 1)
        self.assertTrue(res["routing"]["fallback_used"])
        self.assertEqual(res["routing"]["provider"], "backup-stt")
        self.assertEqual(res["routing"]["reason"], "fallback_after_failing-stt")

    def test_policy_from_settings_reads_configured_values(self):
        with patch("app.voice.providers.routing.settings") as mock_settings:
            mock_settings.VOICE_ROUTING_MODE = "cloud-allowed"
            mock_settings.VOICE_ALLOW_CLOUD_FALLBACK = True
            mock_settings.VOICE_PREFERRED_STT_PROVIDER = "indic-transcribe-flex"
            mock_settings.VOICE_PREFERRED_TTS_PROVIDER = "edge-tts"
            mock_settings.VOICE_STT_PRIORITY = "indic-transcribe-flex"
            mock_settings.VOICE_TTS_PRIORITY = "edge-tts, piper-en"
            mock_settings.VOICE_PREFERRED_LANGUAGE = "hi"

            policy = VoiceRoutingPolicy.from_settings()
            self.assertEqual(policy.mode, VoiceRoutingMode.CLOUD_ALLOWED)
            self.assertTrue(policy.allow_cloud_fallback)
            self.assertEqual(policy.preferred_tts_provider, "edge-tts")
            self.assertEqual(policy.tts_priority, ("edge-tts", "piper-en"))
            self.assertEqual(policy.preferred_language, "hi")


if __name__ == "__main__":
    unittest.main()
