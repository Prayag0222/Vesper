#!/usr/bin/env python3
"""TTS latency benchmark for VESPER Phase 2 (Workstream 3 §F)."""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from piper import PiperVoice

PROJECT_ROOT = Path(r"d:/Edith")

results = []
for name, path, text in [
    ("english", PROJECT_ROOT / "en_US-lessac-medium.onnx",
     "Hello. VESPER is ready. How can I help you today?"),
    ("hindi", PROJECT_ROOT / "models" / "tts" / "hindi" / "hi_IN-priyamvada-medium.onnx",
     "नमस्ते। एडिथ तैयार है। आज मैं आपकी क्या मदद कर सकती हूँ?"),
]:
    if not path.is_file():
        results.append({"language": name, "error": "model not found"})
        continue
    t0 = time.perf_counter()
    voice = PiperVoice.load(model_path=str(path), use_cuda=False)
    load_s = time.perf_counter() - t0
    sr = voice.config.sample_rate
    t0 = time.perf_counter()
    first = None
    total = 0
    for chunk in voice.synthesize(text):
        if first is None:
            first = time.perf_counter() - t0
        total += len(chunk.audio_int16_array)
    total_s = time.perf_counter() - t0
    results.append({
        "language": name,
        "model_load_s": round(load_s, 4),
        "sample_rate": sr,
        "first_audio_s": round(first, 4),
        "total_s": round(total_s, 4),
        "generated_audio_duration_s": round(total / sr, 4),
    })

out_dir = PROJECT_ROOT / "docs" / "architecture" / "production-readiness" / "benchmarks" / "phase-2"
out_dir.mkdir(parents=True, exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
out_path = out_dir / f"piper_tts_benchmark_{stamp}.json"
out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(results, indent=2, ensure_ascii=False))
print(f"\nFull report: {out_path}")
