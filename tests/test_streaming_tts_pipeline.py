from pathlib import Path
import queue
import sys
import threading
import time
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.voice.providers.contracts import TTSCapabilities
from app.voice.providers.registry import TTSProviderRegistry
from app.voice.tts import SpeechChunk, TextToSpeech


class _OrderedFakeTTS:
    def __init__(self, name: str = "ordered-tts"):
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
        # Encode call index in sample amplitude so playback order is verifiable.
        idx = float(len(self.calls))
        yield (np.full(16, idx, dtype=np.float32), 22050)

    def close(self):
        pass


class _FakeOutputStream:
    def __init__(self, on_write=None):
        self.writes = []
        self._on_write = on_write

    def start(self):
        pass

    def write(self, data):
        self.writes.append(data.copy())
        if self._on_write is not None:
            self._on_write(len(self.writes), data)

    def stop(self):
        pass

    def close(self):
        pass


def _make_tts(registry: TTSProviderRegistry, stream: _FakeOutputStream) -> TextToSpeech:
    tts = object.__new__(TextToSpeech)
    tts._closed = False
    tts._speech_lock = threading.Lock()
    tts.AUDIO_QUEUE_SIZE = 4
    tts.QUEUE_TIMEOUT = 0.05
    tts.sample_rate = 22050
    tts.output_stream = stream
    tts._tts_registry = registry
    tts._cancel_event = None
    return tts


class StreamingTTSPipelineTests(unittest.TestCase):
    def test_first_sentence_plays_before_remaining_sentences_arrive(self):
        reg = TTSProviderRegistry()
        reg.register(_OrderedFakeTTS())
        first_played = threading.Event()

        def on_write(count, _data):
            if count == 1:
                first_played.set()

        tts = _make_tts(reg, _FakeOutputStream(on_write=on_write))
        speech_queue = queue.Queue()
        speech_queue.put(SpeechChunk("First sentence.", 0, 15))

        worker = threading.Thread(target=tts.speak_stream, args=(speech_queue,))
        worker.start()

        self.assertTrue(
            first_played.wait(timeout=2.0),
            "First sentence should play before the rest of the response finishes",
        )
        speech_queue.put(SpeechChunk("Second sentence.", 16, 32))
        speech_queue.put(None)
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(tts.output_stream.writes), 2)

    def test_chunks_play_in_strict_fifo_order(self):
        reg = TTSProviderRegistry()
        reg.register(_OrderedFakeTTS())
        tts = _make_tts(reg, _FakeOutputStream())

        speech_queue = queue.Queue()
        for i in range(1, 5):
            speech_queue.put(SpeechChunk(f"Sentence {i}.", 0, 10))
        speech_queue.put(None)

        tts.speak_stream(speech_queue)
        self.assertEqual(len(tts.output_stream.writes), 4)
        values = [float(w[0, 0]) for w in tts.output_stream.writes]
        self.assertEqual(values, [1.0, 2.0, 3.0, 4.0])

    def test_cancel_stops_active_playback_and_unblocks_cleanly(self):
        reg = TTSProviderRegistry()
        reg.register(_OrderedFakeTTS())
        first_written = threading.Event()

        def on_write(count, _data):
            if count == 1:
                first_written.set()

        tts = _make_tts(reg, _FakeOutputStream(on_write=on_write))
        speech_queue = queue.Queue()
        speech_queue.put(SpeechChunk("First.", 0, 6))
        for i in range(2, 10):
            speech_queue.put(SpeechChunk(f"More {i}.", 0, 7))
        speech_queue.put(None)

        worker = threading.Thread(target=tts.speak_stream, args=(speech_queue,))
        worker.start()

        self.assertTrue(first_written.wait(timeout=2.0))
        tts.cancel()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive())
        self.assertLess(len(tts.output_stream.writes), 9)

    def test_provider_failure_mid_stream_does_not_duplicate_speech(self):
        class _MidFailTTS(_OrderedFakeTTS):
            def synthesize(self, text: str):
                yield (np.ones(16, dtype=np.float32), 22050)
                raise RuntimeError("mid-stream error")

        reg = TTSProviderRegistry()
        backup = _OrderedFakeTTS("backup")
        reg.register(_MidFailTTS("primary"))
        reg.register(backup)
        reg.select("primary")

        tts = _make_tts(reg, _FakeOutputStream())
        speech_queue = queue.Queue()
        speech_queue.put("Hello.")
        speech_queue.put(None)

        with self.assertRaises(RuntimeError):
            tts.speak_stream(speech_queue)
        self.assertEqual(backup.calls, [])


if __name__ == "__main__":
    unittest.main()


def test_speak_stream_reports_chunk_when_its_audio_starts():
    from types import SimpleNamespace
    import numpy as np
    from app.voice.tts import SpeechChunk, TextToSpeech

    class _FakeVoice:
        def synthesize(self, text):
            yield SimpleNamespace(audio_float_array=np.ones(32, dtype=np.float32))

    class _FakeOutputStream:
        def __init__(self, progress):
            self.progress = progress
            self.progress_at_write = []
            self.audio = []

        def write(self, audio):
            self.progress_at_write.append(list(self.progress))
            self.audio.append(audio.copy())

    progress = []
    tts = object.__new__(TextToSpeech)
    tts._closed = False
    tts._speech_lock = threading.Lock()
    tts.AUDIO_QUEUE_SIZE = 4
    tts.QUEUE_TIMEOUT = 0.1
    tts.sample_rate = 16000
    tts.output_stream = _FakeOutputStream(progress)
    tts._select_voice = lambda text: (_FakeVoice(), 16000, "English")

    speech_queue = queue.Queue()
    speech_queue.put(SpeechChunk("Hello there.", 13, 25))
    speech_queue.put(None)

    tts.speak_stream(
        speech_queue,
        on_speech_progress=lambda start, end: progress.append((start, end)),
    )

    assert progress == [(13, 25)]
    assert tts.output_stream.progress_at_write == [[(13, 25)]]
    assert len(tts.output_stream.audio) == 1
