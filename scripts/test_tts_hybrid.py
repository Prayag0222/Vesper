"""
Live Hybrid TTS Comparison Script for VESPER (~5s English & Hindi samples).

Plays Online first, then Offline, so you can compare and tune `.env` and
`models/tts/tts_models.json` separately:
  1. Online Cloud English  (Edge TTS)
  2. Online Cloud Hindi    (Edge TTS)
  3. Offline Local English (Piper)
  4. Offline Local Hindi   (Piper)

Usage:
    .venv/Scripts/python.exe scripts/test_tts_hybrid.py
    .venv/Scripts/python.exe scripts/test_tts_hybrid.py --mode online --lang en
    .venv/Scripts/python.exe scripts/test_tts_hybrid.py --mode offline --lang hi
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

from app.core.config import settings
from app.voice.providers.registry import build_default_tts_registry
from app.voice.providers.routing import VoiceRoutingMode, VoiceRoutingPolicy
from app.voice.tts import TextToSpeech

ENGLISH_SAMPLE = (
    "Good evening, Prayag. All local and cloud systems are online and calibrated. "
    "I am ready to assist you with your projects, system controls, and daily tasks."
)

HINDI_SAMPLE = (
    "नमस्ते प्रयाग, सभी स्थानीय और ऑनलाइन सिस्टम पूरी तरह सक्रिय और तैयार हैं। "
    "मैं आपके प्रोजेक्ट, कंप्यूटर नियंत्रण और दैनिक कार्यों में आपकी सहायता के लिए तैयार हूँ।"
)


def _run_stage(label: str, mode: str, text: str) -> None:
    print(f"\n=== {label} ({mode}) ===")
    policy = VoiceRoutingPolicy(
        mode=mode,
        allow_cloud_fallback=(mode != VoiceRoutingMode.OFFLINE_ONLY),
        tts_priority=tuple(
            p.strip() for p in (settings.VOICE_TTS_PRIORITY or "").split(",") if p.strip()
        ),
        preferred_tts_provider=settings.VOICE_PREFERRED_TTS_PROVIDER or None,
    )
    registry = build_default_tts_registry(policy=policy)
    tts = TextToSpeech(tts_registry=registry)
    started = time.perf_counter()
    try:
        tts.speak(text)
    finally:
        decision = registry.last_decision
        tts.close()
    elapsed = time.perf_counter() - started
    print(f"Elapsed: {elapsed:.2f}s | Decision: {decision.to_dict() if decision else None}")


def main() -> int:
    parser = argparse.ArgumentParser(description="VESPER Hybrid TTS Comparison")
    parser.add_argument("--mode", choices=("all", "online", "offline"), default="all")
    parser.add_argument("--lang", choices=("all", "en", "hi"), default="all")
    args = parser.parse_args()

    print("=== VESPER Hybrid TTS ~5s Speech Comparison ===")
    print(f"ONLINE_TTS_ENGLISH_VOICE = {settings.ONLINE_TTS_ENGLISH_VOICE!r} (rate={settings.ONLINE_TTS_RATE!r}, pitch={settings.ONLINE_TTS_PITCH!r})")
    print(f"ONLINE_TTS_HINDI_VOICE   = {settings.ONLINE_TTS_HINDI_VOICE!r}")
    print(f"PIPER_TTS_LENGTH_SCALE   = {settings.PIPER_TTS_LENGTH_SCALE!r}")

    if args.mode in ("all", "online"):
        if args.lang in ("all", "en"):
            _run_stage("1. Online English", VoiceRoutingMode.CLOUD_ALLOWED, ENGLISH_SAMPLE)
        if args.lang in ("all", "hi"):
            _run_stage("2. Online Hindi", VoiceRoutingMode.CLOUD_ALLOWED, HINDI_SAMPLE)

    if args.mode in ("all", "offline"):
        if args.lang in ("all", "en"):
            _run_stage("3. Offline English", VoiceRoutingMode.OFFLINE_ONLY, ENGLISH_SAMPLE)
        if args.lang in ("all", "hi"):
            _run_stage("4. Offline Hindi", VoiceRoutingMode.OFFLINE_ONLY, HINDI_SAMPLE)

    print("\n=== Comparison Complete ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
