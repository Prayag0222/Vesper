#!/usr/bin/env python3
"""
Production STT benchmark for VESPER Phase 2 (Workstream 3 §F).

Measures cold + warm inference latency through the ACTUAL production STT
engine (Indic-Transcribe-Flex OpenVINO INT8 on CPU) on the three consented
reference WAV samples: English, Hindi (Devanagari), Hinglish.

Read-only: does not open the microphone, does not import EDITH voice runtime,
does not modify models or settings. Results written to a UTF-8 JSON report.

Usage:
    python docs/architecture/production-readiness/phases/phase-2/benchmark_production_stt.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[5]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf

from app.voice_v2.recognition.stt_engine import SpeechToTextEngine
from app.voice_v2.recognition.config import STTConfig


def load_audio(path: Path):
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        import torch
        import torchaudio

        waveform = torch.from_numpy(audio)
        audio = torchaudio.functional.resample(waveform, rate, 16000).numpy()
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    i = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return round(ordered[i], 4)


def summarize(values):
    if not values:
        return {"runs": 0}
    return {
        "runs": len(values),
        "mean_s": round(statistics.mean(values), 4),
        "median_s": round(statistics.median(values), 4),
        "min_s": round(min(values), 4),
        "p90_s": percentile(values, 0.90),
        "max_s": round(max(values), 4),
    }


def main():
    engine = SpeechToTextEngine(STTConfig())
    report = {
        "benchmark": "Production STT (Indic-Transcribe-Flex OpenVINO INT8, CPU)",
        "engine": "app.voice_v2.recognition.stt_engine.SpeechToTextEngine",
        "model": "indic-transcribe-flex-openvino-int8",
        "device": "cpu",
        "samples": [],
    }
    audio_dir = PROJECT_ROOT / "tests"
    samples = [
        ("english.wav", "en"),
        ("hindi.wav", "hi"),
        ("hinglish.wav", "hi"),
    ]
    for name, lang in samples:
        path = audio_dir / name
        if not path.is_file():
            report["samples"].append({"file": name, "error": "file not found"})
            continue
        audio = load_audio(path)
        duration = len(audio) / 16000
        timings = []
        recognized = None
        detected_language = None
        errors = []
        # Cold run first, then warm runs (directive §F: separate cold/warm).
        for iteration in range(4):
            try:
                started = time.perf_counter()
                result = engine.transcribe(audio, language=lang)
                elapsed = time.perf_counter() - started
                if result is None:
                    errors.append("no speech recognized")
                    continue
                timings.append(elapsed)
                if iteration == 0:
                    report_sample = {
                        "file": name,
                        "language_hint": lang,
                        "duration_s": round(duration, 4),
                        "cold_run_s": round(elapsed, 4),
                        "recognized_text": result.text,
                        "detected_language": result.language,
                    }
                    recognized = result.text
                    detected_language = result.language
                else:
                    timings.append(elapsed)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        # Rebuild timings cleanly: cold = timings[0], warm = timings[1:].
        cold = timings[0] if timings else None
        warm = timings[1:]
        report["samples"].append({
            "file": name,
            "language_hint": lang,
            "duration_s": round(duration, 4),
            "cold_run_s": round(cold, 4) if cold is not None else None,
            "warm_summary": summarize(warm),
            "warm_rtf_median": (
                round(summarize(warm)["median_s"] / duration, 4)
                if warm and duration
                else None
            ),
            "recognized_text": recognized,
            "detected_language": detected_language,
            "errors": errors,
        })
    engine.close()
    out_dir = PROJECT_ROOT / "docs" / "architecture" / "production-readiness" / "benchmarks" / "phase-2"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"production_stt_benchmark_{stamp}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nFull report: {out_path}")


if __name__ == "__main__":
    main()
