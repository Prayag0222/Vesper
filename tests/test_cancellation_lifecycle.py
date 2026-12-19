from pathlib import Path
import queue
import sys
import threading
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.voice.providers.tts_contracts import TTSCapabilities
from app.voice.providers.tts_registry import TTSProviderRegistry
from app.voice.tts import SpeechChunk, TextToSpeech


class _FakeStream:
    def __init__(self, on_write=None):
        self.writes = []
        self.aborted = False
        self.active = True
        self.started_count = 0
        self.closed = False
        self._on_write = on_write

    def start(self):
        self.active = True
        self.started_count += 1

    def write(self, data):
        self.writes.append(data.copy())
        if self._on_write is not None:
            self._on_write(len(self.writes), data)

    def abort(self):
        self.aborted = True
        self.active = False

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


def _make_tts(registry: TTSProviderRegistry, stream: _FakeStream) -> TextToSpeech:
    tts = object.__new__(TextToSpeech)
    tts._closed = False
    tts._speech_lock = threading.Lock()
    tts.AUDIO_QUEUE_SIZE = 4
    tts.QUEUE_TIMEOUT = 0.05
    tts.sample_rate = 22050
    tts.output_stream = stream
    tts._tts_registry = registry
    tts._cancel_event = None
    tts.english_voice = None
    tts.hindi_voice = None
    tts.voice = None
    return tts


class CancellationLifecycleTests(unittest.TestCase):
    def test_cancellation_during_llm_generation_and_pending_queue_unblocks_join(self):
        class _SlowTTS:
            name = "slow-tts"
            capabilities = TTSCapabilities(
                languages=("en",), streaming=True, offline=True, sample_rate=22050, voice_name="slow"
            )

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                yield (np.ones(16, dtype=np.float32), 22050)

            def close(self):
                pass

        reg = TTSProviderRegistry()
        reg.register(_SlowTTS())
        first_written = threading.Event()
        stream = _FakeStream(on_write=lambda c, _: first_written.set() if c == 1 else None)
        tts = _make_tts(reg, stream)

        speech_queue = queue.Queue()
        for i in range(6):
            speech_queue.put(SpeechChunk(f"Chunk {i}.", 0, 8))
        speech_queue.put(None)

        worker = threading.Thread(target=tts.speak_stream, args=(speech_queue,))
        worker.start()
        self.assertTrue(first_written.wait(timeout=2.0))

        tts.cancel()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertTrue(stream.aborted)
        # speech_queue.join() must not deadlock when cancelled with pending chunks.
        speech_queue.join()

    def test_cancellation_during_multi_chunk_tts_synthesis(self):
        synth_started = threading.Event()
        allow_next = threading.Event()

        class _MultiChunkTTS:
            name = "multi"
            capabilities = TTSCapabilities(
                languages=("en",), streaming=True, offline=True, sample_rate=22050, voice_name="multi"
            )
            chunks_yielded = 0

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                synth_started.set()
                for _ in range(5):
                    self.chunks_yielded += 1
                    yield (np.ones(16, dtype=np.float32), 22050)
                    allow_next.wait(timeout=0.5)

            def close(self):
                pass

        provider = _MultiChunkTTS()
        reg = TTSProviderRegistry()
        reg.register(provider)
        tts = _make_tts(reg, _FakeStream())

        q = queue.Queue()
        q.put("Long sentence.")
        q.put(None)

        worker = threading.Thread(target=tts.speak_stream, args=(q,))
        worker.start()
        self.assertTrue(synth_started.wait(timeout=2.0))

        tts.cancel()
        allow_next.set()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertLess(provider.chunks_yielded, 5)

    def test_cancellation_followed_by_fresh_voice_turn(self):
        class _TagTTS:
            name = "tag"
            capabilities = TTSCapabilities(
                languages=("en",), streaming=True, offline=True, sample_rate=22050, voice_name="tag"
            )

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                val = 2.0 if "second" in text else 1.0
                yield (np.full(16, val, dtype=np.float32), 22050)

            def close(self):
                pass

        reg = TTSProviderRegistry()
        reg.register(_TagTTS())
        first_written = threading.Event()
        stream = _FakeStream(on_write=lambda c, _: first_written.set() if c == 1 else None)
        tts = _make_tts(reg, stream)

        q1 = queue.Queue()
        q1.put("first turn a.")
        q1.put("first turn b.")
        q1.put(None)
        w1 = threading.Thread(target=tts.speak_stream, args=(q1,))
        w1.start()
        self.assertTrue(first_written.wait(timeout=2.0))
        tts.cancel()
        w1.join(timeout=2.0)
        self.assertFalse(w1.is_alive())
        self.assertIsNone(tts._cancel_event)

        # Fresh turn must restart inactive stream and play cleanly.
        stream.writes.clear()
        q2 = queue.Queue()
        q2.put("second turn.")
        q2.put(None)
        tts.speak_stream(q2)
        self.assertTrue(stream.active)
        self.assertGreaterEqual(stream.started_count, 1)
        self.assertEqual(len(stream.writes), 1)
        self.assertEqual(float(stream.writes[0][0, 0]), 2.0)

    def test_provider_failure_during_cancellation_and_repeated_cancel(self):
        class _FailAfterFirstChunk:
            name = "fail-tts"
            capabilities = TTSCapabilities(
                languages=("en",), streaming=True, offline=True, sample_rate=22050, voice_name="fail"
            )

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                yield (np.ones(16, dtype=np.float32), 22050)
                raise RuntimeError("late provider error")

            def close(self):
                pass

        reg = TTSProviderRegistry()
        reg.register(_FailAfterFirstChunk())
        first_written = threading.Event()
        stream = _FakeStream(on_write=lambda c, _: first_written.set() if c == 1 else None)
        tts = _make_tts(reg, stream)

        q = queue.Queue()
        q.put("Hello.")
        q.put(None)
        worker = threading.Thread(target=tts.speak_stream, args=(q,))
        worker.start()
        self.assertTrue(first_written.wait(timeout=2.0))

        # Repeated cancel() calls must be idempotent and safe.
        tts.cancel()
        tts.cancel()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())

    def test_shutdown_during_active_speech_does_not_deadlock(self):
        class _SteadyTTS:
            name = "steady"
            capabilities = TTSCapabilities(
                languages=("en",), streaming=True, offline=True, sample_rate=22050, voice_name="steady"
            )

            def is_available(self):
                return True

            def health_check(self):
                return {"provider": self.name, "available": True}

            def synthesize(self, text: str):
                yield (np.ones(16, dtype=np.float32), 22050)

            def close(self):
                pass

        reg = TTSProviderRegistry()
        reg.register(_SteadyTTS())
        first_written = threading.Event()
        stream = _FakeStream(on_write=lambda c, _: first_written.set() if c == 1 else None)
        tts = _make_tts(reg, stream)

        q = queue.Queue()
        for i in range(10):
            q.put(f"Sentence {i}.")
        q.put(None)

        worker = threading.Thread(target=tts.speak_stream, args=(q,))
        worker.start()
        self.assertTrue(first_written.wait(timeout=2.0))

        tts.close()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertTrue(tts._closed)
        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
