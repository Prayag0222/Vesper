import numpy as np
import pytest

from app.voice_v2.recognition.config import STTConfig
from app.voice_v2.recognition.stt_engine import SpeechToTextEngine


class FakeModel:
    def __init__(self, text="Open Chrome"):
        self.text = text
        self.call = None

    def transcribe(self, audio, **kwargs):
        self.call = kwargs
        return {
            "text": self.text,
            "language": kwargs["lang"],
            "chunks": [{"start": 0, "end": 1.0, "text": self.text}],
        }


class FakeManager:
    def __init__(self, model):
        self.model = model

    def get_model(self):
        return self.model

    def close(self):
        pass


def _speech():
    return np.full(16000, 0.05, dtype=np.float32)


def test_numpy_transcription_uses_configured_default_language():
    model = FakeModel()
    engine = SpeechToTextEngine(STTConfig(), FakeManager(model))
    result = engine.transcribe(_speech())

    assert result.text == "Open Chrome"
    assert result.language == "hi"
    assert result.audio_duration_seconds == 1.0
    assert len(result.segments) == 1
    assert model.call == {"lang": "hi", "mode": "mixed"}


@pytest.mark.parametrize(
    ("language", "expected"),
    [("en", ("en", "native")), ("hi", ("hi", "mixed")),
     ("hinglish", ("hinglish", "mixed"))],
)
def test_language_routes_to_indic_model(language, expected):
    model = FakeModel()
    engine = SpeechToTextEngine(STTConfig(), FakeManager(model))
    result = engine.transcribe(_speech(), language=language)

    assert result.text == "Open Chrome"
    assert (model.call["lang"], model.call["mode"]) == expected


def test_empty_transcript():
    engine = SpeechToTextEngine(STTConfig(), FakeManager(FakeModel("")))
    assert engine.transcribe(_speech()) is None


def test_rejects_nan():
    audio = _speech()
    audio[3] = np.nan
    engine = SpeechToTextEngine(STTConfig(), FakeManager(FakeModel()))
    with pytest.raises(ValueError, match="NaN"):
        engine.transcribe(audio)


def test_missing_file(tmp_path):
    engine = SpeechToTextEngine(STTConfig(), FakeManager(FakeModel()))
    with pytest.raises(FileNotFoundError):
        engine.transcribe_file(tmp_path / "missing.wav")
